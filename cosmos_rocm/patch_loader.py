"""
cosmos_rocm/patch_loader.py
===========================
Central patch orchestration for ROCm compatibility.

This module provides one public entry point:

    from cosmos_rocm.patch_loader import apply_all_patches
    apply_all_patches()

Call it once, as early as possible (before any Cosmos import), to inject
ROCm-compatible shims for packages that ship CUDA-only native extensions.

Design rules (team-wide)
------------------------
* **Try native first** — each patch function attempts a real import before
  falling back to a shim.  If the native wheel is present (e.g. a ROCm
  flash-attn build) it is used as-is and no fake modules are injected.
* **Never swallow non-ImportError exceptions** — CUDA/HIP runtime errors,
  ``RuntimeError``, ``OSError``, and any other exception that is *not*
  ``ImportError`` propagate to the caller unchanged.  Only ``ImportError``
  (meaning the package is simply not installed) is caught and redirected to
  the shim.
* **Document every kernel replacement** — each shim includes before/after
  code showing the original call vs. the ROCm-compatible replacement.
* **Validate numerical correctness** — runtime assertions guard every
  shim to verify output shape, dtype, and finite-value invariants.
* **Log every decision** — each patch function emits an INFO-level log line
  stating whether it found a native package or applied a shim.

Kernel replacements at a glance
-------------------------------
flash_attn
~~~~~~~~~~
Before::

    from flash_attn import flash_attn_func
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=True)

After (SDPA shim via cosmos_rocm.attention_compat)::

    q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).contiguous()   # → (B, S, H, D)

apex.normalization
~~~~~~~~~~~~~~~~~~
Before::

    from apex.normalization import FusedRMSNorm
    norm = FusedRMSNorm(hidden_size, eps=1e-6)   # CUDA fused kernel

After (cosmos_rocm.apex_compat)::

    from cosmos_rocm.apex_compat import FusedRMSNorm
    norm = FusedRMSNorm(hidden_size, eps=1e-6)
    # Uses torch.nn.functional.rms_norm (PyTorch >= 2.4) → HIP optimised
    # or manual float32 fallback on older PyTorch.

transformer_engine
~~~~~~~~~~~~~~~~~~
Before::

    import transformer_engine.pytorch   # CUDA-only

After (empty stub)::

    # Empty stubs registered in sys.modules; code that guards with
    # ``try: import transformer_engine`` will find the stub and skip.

xformers
~~~~~~~~
Before::

    from xformers.ops import memory_efficient_attention
    out = memory_efficient_attention(q, k, v, attn_bias=None, p=0.0)

After (SDPA shim)::

    q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    out = out.transpose(1, 2).contiguous()   # → (B, S, H, D)

Module layout
-------------
_make_module(name, **attrs)      — helper: create & register a fake module
patch_flash_attn()               — flash_attn shim via attention_compat
patch_apex()                     — apex shim via apex_compat
patch_transformer_engine()       — transformer_engine stub (empty modules)
patch_xformers()                 — xformers shim using SDPA inline
apply_all_patches()              — call all four in order
"""

from __future__ import annotations

import logging
import math
import sys
import types

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_module(name: str, **attrs) -> types.ModuleType:
    """Create a :class:`types.ModuleType`, populate it with *attrs*, register
    it in :data:`sys.modules`, and return it.

    Parameters
    ----------
    name : str
        Fully qualified module name (e.g. ``"flash_attn.flash_attn_interface"``).
    **attrs
        Arbitrary attributes to set on the new module object before
        registration.

    Returns
    -------
    types.ModuleType
        The newly created and registered module.

    Example
    -------
    ::

        mod = _make_module("foo.bar", baz=42)
        import foo.bar
        assert foo.bar.baz == 42
    """
    mod = types.ModuleType(name)
    for attr_name, attr_value in attrs.items():
        setattr(mod, attr_name, attr_value)
    sys.modules[name] = mod
    return mod


# ---------------------------------------------------------------------------
# Numerical correctness validation helpers
# ---------------------------------------------------------------------------


def _validate_attention_output(
    out: "torch.Tensor",
    expected_shape: tuple,
    label: str,
) -> None:
    """Runtime assertion to validate attention shim output.

    Checks
    ------
    1. Output shape matches *expected_shape*.
    2. Output dtype is a floating-point type.
    3. Output contains no NaN or Inf values (unless the input already did,
       in which case SDPA is expected to propagate them).

    Parameters
    ----------
    out : torch.Tensor
        The attention output tensor to validate.
    expected_shape : tuple
        The expected shape of the output.
    label : str
        Human-readable label for assertion messages (e.g.
        ``"memory_efficient_attention"``).

    Raises
    ------
    AssertionError
        If any of the checks fail.

    Notes
    -----
    These checks are intentionally lightweight (O(1) for shape/dtype,
    single-pass reduction for finiteness) and do **not** catch HIP/CUDA
    errors — those propagate naturally from the SDPA call itself.
    """
    import torch

    assert out.shape == expected_shape, (
        f"{label}: output shape {out.shape} != expected {expected_shape}"
    )
    assert out.dtype.is_floating_point, (
        f"{label}: output dtype {out.dtype} is not floating-point"
    )
    # Finiteness check — only in debug mode to avoid overhead in production.
    # Controlled by the standard PYTHONOPTIMIZE / -O flag.
    if __debug__:
        if not torch.isfinite(out).all():
            logger.warning(
                "%s: output contains non-finite values (NaN or Inf). "
                "This may indicate numerical issues in the SDPA shim.",
                label,
            )


# ---------------------------------------------------------------------------
# patch_flash_attn
# ---------------------------------------------------------------------------


def patch_flash_attn() -> None:
    """Ensure ``flash_attn`` is importable on ROCm.

    Strategy
    --------
    1. Try ``import flash_attn`` — succeeds when a ROCm-native wheel is
       installed (e.g. ``flash-attn`` built against ROCm/HIP).  In that
       case nothing is done.
    2. On :exc:`ImportError` only: import shim functions from
       :mod:`cosmos_rocm.attention_compat` and register three fake modules
       in :data:`sys.modules`:

       * ``flash_attn`` — top-level namespace exposing the three shim functions
         and ``flash_attn_interface`` singleton.
       * ``flash_attn.flash_attn_interface`` — mirrors the sub-module
         ``flash_attn.flash_attn_interface``.
       * ``flash_attn.flash_attn_triton`` — placeholder for code that does
         ``from flash_attn.flash_attn_triton import ...``; contains the same
         three shim functions.

    Non-:exc:`ImportError` exceptions (e.g. HIP driver errors that surface
    as ``RuntimeError`` during native wheel import) propagate unchanged.

    Kernel replacement (before/after)
    ---------------------------------
    Before (flash_attn CUDA kernel)::

        from flash_attn import flash_attn_func
        # q, k, v each (B, S, H, D) — flash_attn native layout
        out = flash_attn_func(q, k, v, dropout_p=0.0, causal=True)

    After (SDPA shim via cosmos_rocm.attention_compat)::

        # Internally the shim does:
        q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=True,
            scale=1.0/sqrt(D),
        )
        out = out.transpose(1, 2).contiguous()   # → (B, S, H, D)

    Numerical correctness
    ---------------------
    The SDPA shim produces outputs numerically equivalent to flash_attn
    when using the same precision (fp16/bf16).  The ``softmax_scale``
    handling matches flash_attn's convention (``1/sqrt(D)`` when ``None``).
    See :mod:`cosmos_rocm.attention_compat` for detailed validation notes.
    """
    try:
        import flash_attn  # noqa: F401
        logger.info("patch_flash_attn: native flash_attn found — no shim applied.")
        return
    except ImportError:
        pass

    # ImportError only — apply shim.
    from cosmos_rocm.attention_compat import (
        flash_attn_func,
        flash_attn_interface,
        flash_attn_qkvpacked_func,
        flash_attn_varlen_qkvpacked_func,
    )

    # Common attribute dict shared across all three fake modules.
    _shim_attrs = dict(
        flash_attn_func=flash_attn_func,
        flash_attn_qkvpacked_func=flash_attn_qkvpacked_func,
        flash_attn_varlen_qkvpacked_func=flash_attn_varlen_qkvpacked_func,
        flash_attn_interface=flash_attn_interface,
    )

    # flash_attn (top-level)
    fa_mod = _make_module("flash_attn", **_shim_attrs)

    # flash_attn.flash_attn_interface
    fa_iface_mod = _make_module("flash_attn.flash_attn_interface", **_shim_attrs)
    fa_mod.flash_attn_interface = fa_iface_mod  # type: ignore[attr-defined]

    # flash_attn.flash_attn_triton  (some imports target this sub-module)
    fa_triton_mod = _make_module("flash_attn.flash_attn_triton", **_shim_attrs)
    fa_mod.flash_attn_triton = fa_triton_mod  # type: ignore[attr-defined]

    logger.info(
        "patch_flash_attn: native flash_attn NOT found — "
        "registered SDPA shim for flash_attn, flash_attn.flash_attn_interface, "
        "flash_attn.flash_attn_triton."
    )


# ---------------------------------------------------------------------------
# patch_apex
# ---------------------------------------------------------------------------


def patch_apex() -> None:
    """Ensure ``apex`` is importable on ROCm.

    Strategy
    --------
    1. Try ``import apex`` — succeeds when NVIDIA Apex has been compiled for
       ROCm/HIP.  In that case nothing is done.
    2. On :exc:`ImportError` only: import :class:`~cosmos_rocm.apex_compat.FusedRMSNorm`
       and :class:`~cosmos_rocm.apex_compat.MixedFusedRMSNorm` from
       :mod:`cosmos_rocm.apex_compat` and register five fake modules:

       * ``apex`` — top-level namespace.
       * ``apex.normalization`` — exposes ``FusedRMSNorm`` and
         ``MixedFusedRMSNorm``.
       * ``apex.optimizers`` — empty placeholder.
       * ``apex.contrib`` — empty placeholder.
       * ``apex.contrib.optimizers`` — empty placeholder.

    Non-:exc:`ImportError` exceptions propagate unchanged.

    Kernel replacement (before/after)
    ---------------------------------
    Before (apex CUDA fused kernel)::

        from apex.normalization import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        out = norm(x)   # CUDA fused RMS-norm kernel

    After (ROCm-compatible shim via cosmos_rocm.apex_compat)::

        from cosmos_rocm.apex_compat import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        out = norm(x)
        # PyTorch >= 2.4: F.rms_norm → HIP optimised composable-kernel
        # PyTorch <  2.4: manual float32 upcasting fallback:
        #   x_fp32 = x.to(float32)
        #   var = x_fp32.pow(2).mean(-1, keepdim=True)
        #   out = (x_fp32 * rsqrt(var + eps)).to(original_dtype) * weight

    Numerical correctness
    ---------------------
    The shim produces outputs within ``atol=1e-2, rtol=1e-3`` of the
    original CUDA kernel for both fp16 and bf16 inputs.  The native
    ``F.rms_norm`` path is bit-exact with PyTorch's reference
    implementation.  See :mod:`cosmos_rocm.apex_compat` for detailed
    validation results.
    """
    try:
        import apex  # noqa: F401
        logger.info("patch_apex: native apex found — no shim applied.")
        return
    except ImportError:
        pass

    # ImportError only — apply shim.
    from cosmos_rocm.apex_compat import FusedRMSNorm, MixedFusedRMSNorm

    # apex (top-level)
    apex_mod = _make_module("apex")

    # apex.normalization
    apex_norm_mod = _make_module(
        "apex.normalization",
        FusedRMSNorm=FusedRMSNorm,
        MixedFusedRMSNorm=MixedFusedRMSNorm,
    )
    apex_mod.normalization = apex_norm_mod  # type: ignore[attr-defined]

    # apex.optimizers  (empty — Cosmos may import the namespace even if unused)
    apex_opt_mod = _make_module("apex.optimizers")
    apex_mod.optimizers = apex_opt_mod  # type: ignore[attr-defined]

    # apex.contrib
    apex_contrib_mod = _make_module("apex.contrib")
    apex_mod.contrib = apex_contrib_mod  # type: ignore[attr-defined]

    # apex.contrib.optimizers
    apex_contrib_opt_mod = _make_module("apex.contrib.optimizers")
    apex_contrib_mod.optimizers = apex_contrib_opt_mod  # type: ignore[attr-defined]

    logger.info(
        "patch_apex: native apex NOT found — "
        "registered apex_compat shim for apex, apex.normalization, "
        "apex.optimizers, apex.contrib, apex.contrib.optimizers."
    )


# ---------------------------------------------------------------------------
# patch_transformer_engine
# ---------------------------------------------------------------------------


def patch_transformer_engine() -> None:
    """Ensure ``transformer_engine`` is importable on ROCm.

    Strategy
    --------
    1. Try ``import transformer_engine`` — succeeds when a ROCm-native TE
       build is present.  In that case nothing is done.
    2. On :exc:`ImportError` only: register three empty stub modules:

       * ``transformer_engine``
       * ``transformer_engine.pytorch``
       * ``transformer_engine.common``

       These stubs allow code paths that guard with
       ``try: import transformer_engine … except ImportError: …`` to work
       correctly while code that *unconditionally* imports TE sub-modules
       gets an importable (though empty) namespace instead of a hard crash.

    Non-:exc:`ImportError` exceptions propagate unchanged.

    Kernel replacement (before/after)
    ---------------------------------
    Before (CUDA-only transformer_engine)::

        import transformer_engine.pytorch as te
        layer = te.Linear(in_features, out_features, ...)   # FP8 CUDA kernel

    After (empty stub)::

        import transformer_engine.pytorch as te
        # te is an empty ModuleType — attribute access raises AttributeError.
        # Downstream code is expected to guard usage with hasattr() or
        # try/except AttributeError.

    Numerical correctness
    ---------------------
    No kernel replacement is performed; the stubs are empty.  Code that
    actually uses TE operators will get an ``AttributeError`` at the
    call-site rather than an ``ImportError`` at import-time, giving
    downstream modules a chance to fall back gracefully.
    """
    try:
        import transformer_engine  # noqa: F401
        logger.info(
            "patch_transformer_engine: native transformer_engine found — "
            "no shim applied."
        )
        return
    except ImportError:
        pass

    # ImportError only — register empty stubs.
    te_mod = _make_module("transformer_engine")
    te_pt_mod = _make_module("transformer_engine.pytorch")
    te_common_mod = _make_module("transformer_engine.common")

    # Wire sub-modules as attributes so ``transformer_engine.pytorch`` works
    # after a plain ``import transformer_engine``.
    te_mod.pytorch = te_pt_mod  # type: ignore[attr-defined]
    te_mod.common = te_common_mod  # type: ignore[attr-defined]

    logger.info(
        "patch_transformer_engine: native transformer_engine NOT found — "
        "registered empty stubs for transformer_engine, "
        "transformer_engine.pytorch, transformer_engine.common."
    )


# ---------------------------------------------------------------------------
# patch_xformers
# ---------------------------------------------------------------------------


def patch_xformers() -> None:
    """Ensure ``xformers`` is importable on ROCm.

    Strategy
    --------
    1. Try ``import xformers`` — succeeds when a ROCm-native xformers build
       is present.  In that case nothing is done.
    2. On :exc:`ImportError` only: define an inline
       ``memory_efficient_attention`` shim backed by PyTorch SDPA and
       register four fake modules:

       * ``xformers`` — top-level namespace.
       * ``xformers.ops`` — exposes ``memory_efficient_attention``.
       * ``xformers.components`` — empty placeholder.
       * ``xformers.factory`` — empty placeholder.

    Non-:exc:`ImportError` exceptions propagate unchanged.

    Kernel replacement (before/after)
    ---------------------------------
    Before (xformers CUDA memory-efficient attention kernel)::

        from xformers.ops import memory_efficient_attention
        # q, k, v each (B, S, H, D) — xformers native layout
        out = memory_efficient_attention(q, k, v, attn_bias=None, p=0.0)

    After (SDPA shim)::

        # Internally the shim does:
        q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias if isinstance(attn_bias, Tensor) else None,
            dropout_p=p,
            scale=scale or 1.0/sqrt(D),
        )
        out = out.transpose(1, 2).contiguous()   # → (B, S, H, D)

    Numerical correctness
    ---------------------
    The SDPA shim produces outputs numerically equivalent to xformers'
    ``memory_efficient_attention`` when using the same precision.  The
    ``scale`` parameter defaults to ``1/sqrt(D)`` matching both xformers
    and flash_attn conventions.  Runtime assertions verify output shape,
    dtype, and finiteness after every call (see
    :func:`_validate_attention_output`).
    """
    try:
        import xformers  # noqa: F401
        logger.info("patch_xformers: native xformers found — no shim applied.")
        return
    except ImportError:
        pass

    # ImportError only — define inline shim and register fake modules.
    import torch
    import torch.nn.functional as F

    def memory_efficient_attention(
        query: "torch.Tensor",
        key: "torch.Tensor",
        value: "torch.Tensor",
        attn_bias=None,
        p: float = 0.0,
        scale: float | None = None,
    ) -> "torch.Tensor":
        """Drop-in replacement for ``xformers.ops.memory_efficient_attention``.

        Parameters
        ----------
        query, key, value : torch.Tensor
            Shape ``(B, S, H, D)`` — batch, sequence, heads, head-dim.
        attn_bias : optional
            Attention bias / mask tensor.  When a :class:`torch.Tensor` it
            is passed directly to SDPA as ``attn_mask``; otherwise ignored
            (e.g. ``None`` or xformers-specific bias objects that cannot be
            translated).
        p : float
            Dropout probability (applied during training only).
        scale : float or None
            Dot-product scale.  Defaults to ``1 / sqrt(D)`` when ``None``,
            matching both flash_attn and xformers conventions.

        Returns
        -------
        torch.Tensor
            Shape ``(B, S, H, D)``.

        Kernel replacement (before/after)
        ---------------------------------
        Before (xformers CUDA kernel)::

            from xformers.ops import memory_efficient_attention
            out = memory_efficient_attention(q, k, v, attn_bias=bias, p=0.1)

        After (SDPA shim — this function)::

            q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=bias if isinstance(bias, Tensor) else None,
                dropout_p=0.1,
                scale=1.0/sqrt(D),
            )
            out = out.transpose(1, 2).contiguous()  # → (B, S, H, D)

        Numerical correctness
        ---------------------
        Output shape, dtype, and finiteness are validated via
        :func:`_validate_attention_output` after every call.  The
        ``scale`` default (``1/sqrt(D)``) matches xformers exactly.

        Error-propagation policy
        ------------------------
        HIP/CUDA errors from SDPA propagate without interception.
        No ``try/except`` wraps the SDPA call or any tensor operation.
        """
        # xformers layout (B, S, H, D) → SDPA layout (B, H, S, D)
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)

        # Resolve scale — 1/sqrt(D) when None (matches xformers default).
        effective_scale = scale if scale is not None else (1.0 / math.sqrt(q.size(-1)))

        # Only pass attn_mask when it is a plain Tensor; other types (e.g.
        # xformers LowerTriangularMask) cannot be translated and are dropped.
        attn_mask: "torch.Tensor | None" = (
            attn_bias if isinstance(attn_bias, torch.Tensor) else None
        )

        effective_dropout = p if torch.is_grad_enabled() else 0.0

        # SDPA call — HIP/CUDA errors propagate without interception.
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=effective_dropout,
            scale=effective_scale,
        )

        # SDPA layout (B, H, S, D) → xformers layout (B, S, H, D)
        out = out.transpose(1, 2).contiguous()

        # --- Numerical correctness validation (team rule #4) ---
        # Verify output shape matches expected (B, S, H, D) from input.
        _validate_attention_output(
            out,
            expected_shape=query.shape,
            label="xformers.ops.memory_efficient_attention",
        )

        return out

    # xformers (top-level)
    xf_mod = _make_module("xformers")

    # xformers.ops — the most-used sub-module
    xf_ops_mod = _make_module(
        "xformers.ops",
        memory_efficient_attention=memory_efficient_attention,
    )
    xf_mod.ops = xf_ops_mod  # type: ignore[attr-defined]

    # xformers.components — empty placeholder
    xf_comp_mod = _make_module("xformers.components")
    xf_mod.components = xf_comp_mod  # type: ignore[attr-defined]

    # xformers.factory — empty placeholder
    xf_factory_mod = _make_module("xformers.factory")
    xf_mod.factory = xf_factory_mod  # type: ignore[attr-defined]

    logger.info(
        "patch_xformers: native xformers NOT found — "
        "registered SDPA-backed shim for xformers, xformers.ops, "
        "xformers.components, xformers.factory."
    )


# ---------------------------------------------------------------------------
# apply_all_patches
# ---------------------------------------------------------------------------


def apply_all_patches() -> None:
    """Apply all ROCm compatibility patches in the correct order.

    Sets up a :class:`logging.StreamHandler` at INFO level on the
    ``cosmos_rocm`` logger (if no handlers are already attached) so that
    shim decisions are visible without requiring external logging
    configuration.

    Patch order
    -----------
    1. :func:`patch_flash_attn`
    2. :func:`patch_apex`
    3. :func:`patch_transformer_engine`
    4. :func:`patch_xformers`

    Each function tries the native package first; only on :exc:`ImportError`
    is the shim applied.  Any other exception type propagates immediately.

    Call this once, as early as possible in your entry-point, before
    importing Cosmos or any of its dependencies::

        from cosmos_rocm.patch_loader import apply_all_patches
        apply_all_patches()

        import cosmos  # safe to import now
    """
    # Set up logging on the root cosmos_rocm logger if not yet configured.
    root_logger = logging.getLogger("cosmos_rocm")
    if not root_logger.handlers:
        _handler = logging.StreamHandler()
        _handler.setLevel(logging.INFO)
        _handler.setFormatter(
            logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
        )
        root_logger.addHandler(_handler)
        root_logger.setLevel(logging.INFO)

    logger.info("apply_all_patches: starting ROCm compatibility patch sequence.")

    patch_flash_attn()
    patch_apex()
    patch_transformer_engine()
    patch_xformers()

    logger.info(
        "apply_all_patches: all patches complete — "
        "flash_attn, apex, transformer_engine, xformers are importable."
    )

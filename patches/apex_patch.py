"""Apex FusedAdam shim for environments where NVIDIA apex is unavailable.

Scope
-----
This module contains **only** the apex optimizer shim (one shim per concern).
Kernel-level patches (e.g. flash attention, fused layer-norm CUDA kernels)
must live in their own separate patch files.
"""

import sys
import types


# -- Guard: torch.optim.AdamW must exist before we can alias anything. -------

def _require_adamw():
    """Return ``torch.optim.AdamW`` or raise ``RuntimeError``."""
    try:
        import torch  # noqa: PLC0415  (import not at top — intentional lazy)
        adamw = getattr(torch.optim, "AdamW", None)
    except ImportError:
        adamw = None

    if adamw is None:
        raise RuntimeError(
            "torch.optim.AdamW is unavailable in this PyTorch installation. "
            "The apex.optimizers.FusedAdam shim cannot be created without a "
            "base AdamW implementation to delegate to. "
            "Ensure PyTorch >=1.8 is installed before applying apex patches."
        )
    return adamw


# -- Shim class — built lazily inside patch_apex_fused_adam() ----------------

def _make_fused_adam_class(adamw_cls):
    """Dynamically construct the FusedAdam shim class.

    The class is built at call-time so that ``adamw_cls`` is captured cleanly
    without relying on a module-level forward reference.
    """

    class FusedAdam(adamw_cls):
        """Inference-only no-op guard replacement for apex.optimizers.FusedAdam.

        This class is a **shim** installed by ``patches/apex_patch.py`` when
        the NVIDIA apex package is not present in the current environment
        (e.g. ROCm/HIP builds, CPU-only CI, or stock PyTorch wheels).

        Behaviour
        ---------
        * Inherits all functionality from ``torch.optim.AdamW``.
        * Accepts (and silently ignores) apex-specific constructor keyword
          arguments such as ``eps_inside_sqrt``, ``use_mt``, and
          ``set_grad_none`` so that existing model configs load without
          modification.
        * Is **not** fused — no CUDA fusion kernels are applied.  This is
          intentional: the shim targets inference pipelines where optimizer
          step performance is not on the critical path.

        Upgrade path
        ------------
        Install NVIDIA apex (https://github.com/NVIDIA/apex) and re-run the
        patching bootstrap; ``patch_apex_fused_adam()`` will detect the real
        package and return an empty patch list, leaving apex untouched.
        """

        # Apex-specific kwargs that have no AdamW equivalent — absorb them.
        _APEX_ONLY_KWARGS = frozenset({
            "eps_inside_sqrt",
            "use_mt",
            "set_grad_none",
            "bias_correction",
            "adam_w_mode",
        })

        def __init__(self, params, lr=1e-3, **kwargs):
            # Strip apex-only kwargs before forwarding to AdamW.
            for key in self._APEX_ONLY_KWARGS:
                kwargs.pop(key, None)
            super().__init__(params, lr=lr, **kwargs)

    FusedAdam.__name__ = "FusedAdam"
    FusedAdam.__qualname__ = "FusedAdam"
    return FusedAdam


# -- Public entry point -------------------------------------------------------

def patch_apex_fused_adam():
    """Shim ``apex.optimizers.FusedAdam`` with ``torch.optim.AdamW``.

    Steps
    -----
    1. Try to import ``apex.optimizers.FusedAdam``.  If it succeeds the real
       apex package is present — return an empty list immediately (no-op).
    2. Verify ``torch.optim.AdamW`` is available; raise ``RuntimeError`` if
       not.
    3. Build lightweight shim modules for ``apex`` and ``apex.optimizers``
       and attach the ``FusedAdam`` alias.
    4. Register both shim modules in ``sys.modules`` so that any subsequent
       ``from apex.optimizers import FusedAdam`` resolves transparently.
    5. Return a list of strings naming every symbol that was patched.

    Returns
    -------
    list[str]
        Empty when apex is already available; otherwise a list containing
        ``"apex.optimizers.FusedAdam"``.

    Raises
    ------
    RuntimeError
        If ``torch.optim.AdamW`` is unavailable.
    """
    # Step 1 — real apex present? Nothing to do.
    try:
        from apex.optimizers import FusedAdam  # noqa: F401
        return []
    except ImportError:
        pass

    # Step 2 — AdamW must exist for the alias to be useful.
    adamw_cls = _require_adamw()

    # Step 3 — build the shim class and module hierarchy.
    FusedAdam = _make_fused_adam_class(adamw_cls)

    apex_mod = sys.modules.get("apex") or types.ModuleType("apex")
    apex_mod.__package__ = "apex"
    apex_mod.__path__ = []  # mark as package

    apex_optim_mod = (
        sys.modules.get("apex.optimizers")
        or types.ModuleType("apex.optimizers")
    )
    apex_optim_mod.__package__ = "apex"
    apex_optim_mod.FusedAdam = FusedAdam

    # Cross-link so attribute access on the parent works too.
    apex_mod.optimizers = apex_optim_mod

    # Step 4 — register in sys.modules.
    sys.modules.setdefault("apex", apex_mod)
    sys.modules["apex.optimizers"] = apex_optim_mod

    # Step 5 — report what was patched.
    return ["apex.optimizers.FusedAdam"]

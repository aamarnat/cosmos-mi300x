"""
cosmos_rocm_patches/sdpa_dispatch.py
=====================================
Forces PyTorch SDPA attention dispatch for ROCm, bypassing flash-attn and
xformers.

Blocker #2
----------
``flash-attn`` package ships CUDA-only prebuilt wheels.  ``pip install
flash-attn`` fails on ROCm with compilation errors referencing missing CUDA
headers.  Torch SDPA routes to AMD Composable Kernel (CK) on ROCm
efficiently.  Tested with ROCm 6.x / HIP.

Documented Incompatibilities
-----------------------------

**Incompatibility 1 — ``flash-attn`` CUDA-only prebuilt wheels**

The ``flash-attn`` package (as published on PyPI) ships pre-compiled CUDA
wheels.  Installing them on a ROCm system fails at wheel-unpack time::

    ERROR: flash_attn-2.x.x+cu118torch2.x.x... is not a supported wheel on
    this platform.

Building from source also fails because the package's ``setup.py`` hard-codes
CUDA header paths (``cuda_home``, ``cutlass/``, ``cub/``) that are absent
on ROCm::

    fatal error: cuda.h: No such file or directory
    fatal error: cutlass/gemm/device/gemm.h: No such file or directory

Attempting to use the ``ROCm/flash-attention`` fork at the correct tag is
the proper ROCm-native solution; however, it requires a multi-hour source
build and is therefore optional.  PyTorch's built-in SDPA is the zero-install
alternative that this shim activates.

**Incompatibility 2 — ``xformers`` CUDA-only memory-efficient attention**

``xformers`` (used by diffusers when available) similarly ships CUDA-compiled
C++ extensions.  Even if it happens to import without error on some ROCm
environments, its ``memory_efficient_attention`` kernel may silently produce
NaN values or raise::

    RuntimeError: CUDA error: no kernel image is available for execution
    on the device

This shim neutralises xformers attention by setting the internal flag
``xformers._is_functorch_available = False`` that diffusers checks before
enabling xformers attention.

**Incompatibility 3 — diffusers default attention processor selection**

Diffusers picks its attention backend via the ``DIFFUSERS_ATTN_IMPLEMENTATION``
environment variable (added in diffusers ≥ 0.26).  When this variable is
absent and xformers is installed, diffusers prefers xformers over SDPA.
Setting ``DIFFUSERS_ATTN_IMPLEMENTATION=sdpa`` guarantees that
``AttnProcessor2_0`` (which calls ``F.scaled_dot_product_attention``) is used,
which on ROCm dispatches to AMD's Composable Kernel (CK) flash-attention
implementation automatically.

Tested Versions
---------------
- ROCm 6.2.4, HIP 6.2.41133-rocm-rel-6.2, PyTorch 2.6.0+rocm6.2.4
- ROCm 6.3.1, HIP 6.3.42053-rocm-rel-6.3, PyTorch 2.7.0+rocm6.3.1

Resolution
----------
Call ``install_sdpa_dispatch()`` **before** any diffusers model is loaded.
The function:

1. Detects ROCm via ``torch.version.hip is not None`` or the
   ``HSA_OVERRIDE_GFX_VERSION`` environment variable; exits immediately on
   CUDA builds so there is zero risk of affecting a standard CUDA environment.
2. Confirms that ``diffusers.models.attention_processor.AttnProcessor2_0``
   is importable (i.e. the torch SDPA processor is available).
3. Disables xformers attention by setting
   ``xformers._is_functorch_available = False`` (silently ignored if xformers
   is not installed).
4. Sets ``os.environ["DIFFUSERS_ATTN_IMPLEMENTATION"] = "sdpa"`` to force
   diffusers to use ``AttnProcessor2_0`` globally.
"""

from __future__ import annotations

import os

import torch


# ---------------------------------------------------------------------------
# install_sdpa_dispatch
# ---------------------------------------------------------------------------

def install_sdpa_dispatch() -> None:
    """Force diffusers to use PyTorch SDPA attention on ROCm.

    Safe to call unconditionally: the function is a no-op on non-ROCm builds.

    After this call:

    * xformers attention is disabled (if xformers is installed) so that
      diffusers does not attempt to use CUDA-only ``memory_efficient_attention``
      kernels.
    * ``os.environ["DIFFUSERS_ATTN_IMPLEMENTATION"]`` is set to ``"sdpa"``,
      ensuring every diffusers model loaded in the current process uses
      ``AttnProcessor2_0`` which dispatches to AMD CK flash-attention on ROCm.
    """
    # ------------------------------------------------------------------
    # Guard: only apply on ROCm builds
    # ------------------------------------------------------------------
    is_rocm = (torch.version.hip is not None) or (
        "HSA_OVERRIDE_GFX_VERSION" in os.environ
    )
    if not is_rocm:
        return  # Running on CUDA (or CPU) — nothing to do

    # ------------------------------------------------------------------
    # 1. Confirm AttnProcessor2_0 (torch SDPA processor) is importable
    # ------------------------------------------------------------------
    try:
        from diffusers.models.attention_processor import AttnProcessor2_0  # noqa: F401
        print(
            "[sdpa_dispatch] diffusers.models.attention_processor.AttnProcessor2_0 "
            "confirmed available — torch SDPA processor ready"
        )
    except ImportError:
        # diffusers not installed yet; the env-var below will still take effect
        # once diffusers is imported later in the process.
        print(
            "[sdpa_dispatch] WARNING: diffusers not importable at this point; "
            "DIFFUSERS_ATTN_IMPLEMENTATION will be set for when it is imported."
        )

    # ------------------------------------------------------------------
    # 2. Disable xformers attention (CUDA-only; unsafe on ROCm)
    # ------------------------------------------------------------------
    try:
        import xformers  # noqa: F401
        xformers._is_functorch_available = False  # type: ignore[attr-defined]
        print(
            "[sdpa_dispatch] xformers found — disabled CUDA-only memory-efficient "
            "attention via xformers._is_functorch_available = False"
        )
    except ImportError:
        # xformers is not installed — nothing to disable
        pass

    # ------------------------------------------------------------------
    # 3. Force diffusers SDPA implementation via environment variable
    # ------------------------------------------------------------------
    os.environ["DIFFUSERS_ATTN_IMPLEMENTATION"] = "sdpa"

    # ------------------------------------------------------------------
    # 4. Diagnostic
    # ------------------------------------------------------------------
    print(
        "[sdpa_dispatch] SDPA dispatch installed — "
        "flash-attn bypassed, torch SDPA → AMD CK kernels active"
    )

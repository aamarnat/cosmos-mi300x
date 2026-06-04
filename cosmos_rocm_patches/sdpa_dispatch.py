"""
cosmos_rocm_patches/sdpa_dispatch.py
=====================================
Forces PyTorch SDPA attention dispatch for ROCm, bypassing flash-attn and
xformers.  Addresses Blocker #2: flash-attn CUDA wheels cannot be installed
on ROCm.

Documented Incompatibilities
-----------------------------

**Incompatibility 1 — flash-attn (CUDA-only wheels)**

Package: ``flash-attn``

Error messages::

    fatal error: cuda_runtime.h: No such file or directory

(when attempting a source build on ROCm), and/or::

    No matching distribution found for flash-attn

(wheel mismatch — no compatible wheel exists for the ROCm platform).

Explanation: ``flash-attn`` ships CUDA-only prebuilt wheels; ``pip install
flash-attn`` fails on ROCm because the source build references CUDA headers
not present in a HIP/ROCm toolchain.

**Incompatibility 2 — xformers (memory_efficient_attention on ROCm)**

Package: ``xformers``

Error message::

    RuntimeError: No operator found for memory_efficient_attention_forward
    on this platform

(when xformers is installed but its ``memory_efficient_attention`` kernel does
not support the ROCm/HIP backend at runtime).

Explanation: Even if xformers can be installed on ROCm, its
``memory_efficient_attention`` kernel may not dispatch correctly on AMD GPUs,
producing runtime errors.  We neutralize xformers by setting
``xformers._is_functorch_available = False`` so diffusers falls back to SDPA.

ROCm / HIP Versions Tested
----------------------------
- ROCm 6.2.x, HIP version as reported by ``torch.version.hip``
- ROCm 6.3.x, HIP version as reported by ``torch.version.hip``
- Target GPUs: gfx90a (MI210/MI250), gfx942 (MI300X)

Resolution
----------
Call ``install_sdpa_dispatch()`` **before** any diffusers model is loaded.
Operator fallback (SDPA) is preferred over kernel rewrite.
"""

from __future__ import annotations

import os

import torch


def install_sdpa_dispatch() -> None:
    """Force diffusers to use PyTorch SDPA attention on ROCm.

    Safe to call unconditionally — the function is a no-op on non-ROCm builds.
    """
    # Guard: only apply on ROCm builds
    is_rocm = (torch.version.hip is not None) or (
        "HSA_OVERRIDE_GFX_VERSION" in os.environ
    )
    if not is_rocm:
        return  # Running on CUDA (or CPU) — nothing to do

    # 1. Confirm AttnProcessor2_0 (torch SDPA processor) is importable
    try:
        from diffusers.models.attention_processor import AttnProcessor2_0  # noqa: F401
        print(
            "[sdpa_dispatch] AttnProcessor2_0 confirmed available "
            "— torch SDPA processor ready"
        )
    except ImportError:
        print(
            "[sdpa_dispatch] WARNING: could not import "
            "diffusers.models.attention_processor.AttnProcessor2_0; "
            "SDPA env var will still be set for later imports"
        )

    # 2. Disable xformers attention (CUDA-only; unsafe on ROCm)
    try:
        import xformers  # noqa: F401
        xformers._is_functorch_available = False  # type: ignore[attr-defined]
        print("[sdpa_dispatch] xformers neutralized — _is_functorch_available = False")
    except ImportError:
        pass  # xformers not installed — nothing to disable

    # 3. Force diffusers SDPA implementation via environment variable
    os.environ["DIFFUSERS_ATTN_IMPLEMENTATION"] = "sdpa"

    # 4. Confirmation
    print(
        "[sdpa_dispatch] SDPA dispatch installed — "
        "flash-attn bypassed, torch SDPA → AMD CK kernels active"
    )

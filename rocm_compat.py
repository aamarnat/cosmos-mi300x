"""rocm_compat — top-level bootstrap for Cosmos 2.5 ROCm/HIP compatibility.

Cosmos 2.5 assumes an NVIDIA CUDA environment and contains several
CUDA-specific calls that break on AMD GPUs running ROCm/HIP:

  • flash_attn native CUDA kernels
  • NVIDIA apex FusedAdam optimizer
  • torch.cuda.amp.autocast device_type handling
  • Triton JIT kernels

This module monkey-patches those call-sites *without* modifying any upstream
source files.  All patches are collected under the ``patches`` package and
applied in a single call to :func:`apply_rocm_patches`.  Import and call
``apply_rocm_patches()`` as early as possible — before any Cosmos modules are
imported — so that the shims are in place when those modules resolve their
own imports.
"""

from patches import (
    patch_flash_attn,
    patch_apex_fused_adam,
    patch_autocast_device_type,
    patch_triton_kernels,
)

# Ordered sequence of (display_label, callable) pairs.
# The label appears in the summary output next to the ✓ / ✗ marker.
_PATCH_STEPS = [
    ("flash_attn",            patch_flash_attn),
    ("apex FusedAdam",        patch_apex_fused_adam),
    ("autocast device_type",  patch_autocast_device_type),
    ("triton kernels",        patch_triton_kernels),
]


def apply_rocm_patches() -> list[str]:
    """Apply all ROCm/HIP compatibility patches in order.

    Calls each patch function in :data:`_PATCH_STEPS`, collects the
    description strings they return, and prints a formatted summary.

    Returns
    -------
    list[str]
        Flat list of every patch description string returned across all
        patch functions.  Callers can inspect this to verify which
        symbols were shimmed.

    Raises
    ------
    Exception
        Re-raises any exception thrown by an individual patch function
        after printing a ✗ marker with the error message.  No patch
        failure is swallowed silently.
    """
    summary: list[str] = []

    for label, patch_fn in _PATCH_STEPS:
        try:
            descriptions = patch_fn()
            summary.extend(descriptions)
            print(f"  ✓ {label}")
        except Exception as exc:
            print(f"  ✗ {label}: {exc}")
            raise

    print()
    print(f"ROCm patches applied: {len(summary)} symbol(s) patched")
    for desc in summary:
        print(f"  • {desc}")

    return summary

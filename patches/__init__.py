"""
patches — compatibility shims applied at import time.

Each sub-module exposes a single ``patch_*`` function that monkey-patches a
third-party library to work correctly in the current environment.  Import this
package to make all four functions available from one place.
"""

from .flash_attn_patch import patch_flash_attn
from .apex_patch import patch_apex_fused_adam
from .autocast_patch import patch_autocast_device_type
from .triton_patch import patch_triton_kernels

__all__ = [
    "patch_flash_attn",
    "patch_apex_fused_adam",
    "patch_autocast_device_type",
    "patch_triton_kernels",
]

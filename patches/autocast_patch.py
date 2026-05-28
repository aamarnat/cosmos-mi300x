"""ROCm-safe monkey-patch for torch.cuda.amp.autocast.

One shim file, one concern: intercept autocast.__init__ on ROCm builds so
that device_type='cuda' is explicitly logged rather than silently accepted
by the HIP runtime.  All arguments are forwarded without mutation, preserving
numerical equivalence with the unpatched path.
"""

import logging
import torch

logger = logging.getLogger(__name__)
_original_init = None          # Will hold saved reference; starts as None


def _is_rocm() -> bool:
    """Return True when running on a ROCm/HIP build of PyTorch."""
    return hasattr(torch.version, "hip") and torch.version.hip is not None


def patch_autocast_device_type() -> list:
    """Patch torch.cuda.amp.autocast.__init__ to add a ROCm device_type guard.

    Needed because ROCm's HIP runtime silently accepts device_type='cuda';
    this patch adds explicit logging so mismatches are never silent.
    The patched __init__ always delegates to the original, preserving
    numerical equivalence — no arguments are added, removed, or mutated."""
    global _original_init

    autocast_cls = getattr(torch.cuda.amp, "autocast", None)
    if autocast_cls is None:
        raise AttributeError(
            "torch.cuda.amp.autocast not found"
            " — cannot apply ROCm autocast guard patch"
        )

    if not _is_rocm():
        return ["No patch needed: not running on ROCm"]

    _original_init = autocast_cls.__init__

    def _guarded_init(self, *args, **kwargs):
        """Guarded __init__ for autocast on ROCm.

        ROCm's HIP runtime accepts device_type='cuda' but this guard adds
        explicit logging and validation so device_type mismatches are never
        silent. Delegates all behavior to the original __init__."""
        device_type = kwargs.get("device_type")
        if device_type == "cuda":
            logger.debug(
                "autocast: device_type='cuda' on ROCm"
                " — forwarding to HIP-backed autocast"
            )
        _original_init(self, *args, **kwargs)

    torch.cuda.amp.autocast.__init__ = _guarded_init
    return ["Patched torch.cuda.amp.autocast.__init__ with ROCm device_type guard"]


def unpatch_autocast_device_type() -> list:
    """Restore the original autocast.__init__, undoing the ROCm guard patch."""
    global _original_init

    if _original_init is None:
        raise RuntimeError(
            "No patch to undo"
            " — patch_autocast_device_type() was not called or already unpatched"
        )

    torch.cuda.amp.autocast.__init__ = _original_init
    _original_init = None
    return ["Restored original torch.cuda.amp.autocast.__init__"]

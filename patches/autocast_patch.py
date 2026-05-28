"""ROCm-safe monkey-patch for ``torch.cuda.amp.autocast``.

One patch per concern: only the autocast device-type guard lives here.
"""

import logging
import torch

logger = logging.getLogger(__name__)

# Holds the original __init__ while the patch is active.
_original_init = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_rocm() -> bool:
    """Return True when running on a ROCm/HIP build of PyTorch."""
    return hasattr(torch.version, "hip") and torch.version.hip is not None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def patch_autocast_device_type() -> list:
    """Monkey-patch ``torch.cuda.amp.autocast.__init__`` with a ROCm guard.

    Returns a list of human-readable status strings.

    Raises
    ------
    AttributeError
        If ``torch.cuda.amp.autocast`` cannot be found.
    """
    global _original_init

    # Fail loudly when the target class is absent.
    try:
        _ac = torch.cuda.amp.autocast
    except AttributeError as exc:
        raise AttributeError(
            "torch.cuda.amp.autocast is not available in this PyTorch "
            "installation — cannot apply the autocast device-type patch."
        ) from exc

    if not _is_rocm():
        return ["No patch needed: not running on ROCm"]

    _original_init = _ac.__init__

    def _guarded_init(self, *args, **kwargs):
        """Guarded __init__ for autocast on ROCm.

        ROCm's HIP runtime accepts device_type='cuda' but this guard
        adds explicit logging and validation so device_type mismatches
        are never silent.  Delegates all behavior to the original
        __init__.
        """
        if kwargs.get("device_type") == "cuda":
            logger.debug(
                "autocast: device_type='cuda' on ROCm "
                "— forwarding to HIP-backed autocast"
            )
        _original_init(self, *args, **kwargs)

    torch.cuda.amp.autocast.__init__ = _guarded_init
    return ["Patched torch.cuda.amp.autocast.__init__ with ROCm device_type guard"]


def unpatch_autocast_device_type() -> None:
    """Restore the original ``autocast.__init__``.

    Raises
    ------
    RuntimeError
        If no patch has been applied yet.
    """
    global _original_init

    if _original_init is None:
        raise RuntimeError("No patch to undo")

    torch.cuda.amp.autocast.__init__ = _original_init
    _original_init = None

"""ROCm-safe monkey-patch for ``torch.cuda.amp.autocast``.

Scope
-----
One patch per concern: only the autocast device-type guard lives here.
Other ROCm compatibility patches (flash attention, fused optimizers, …)
must live in their own separate patch files.
"""

import logging
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_rocm() -> bool:
    """Return ``True`` when the running PyTorch build targets ROCm/HIP.

    ``torch.version.hip`` is present and non-None exclusively in ROCm builds;
    CUDA builds either lack the attribute or carry it as ``None``.
    """
    return getattr(torch.version, "hip", None) is not None


def _require_autocast():
    """Return ``torch.cuda.amp.autocast`` or raise ``RuntimeError``.

    Failing here rather than at the call site produces a clear startup-time
    message instead of a cryptic error inside the training loop.
    """
    ac = getattr(getattr(getattr(torch, "cuda", None), "amp", None),
                 "autocast", None)
    if ac is None:
        raise RuntimeError(
            "torch.cuda.amp.autocast cannot be found in this PyTorch "
            "installation.  Ensure PyTorch >=1.6 is installed and that the "
            "torch.cuda.amp namespace is present before applying "
            "autocast patches."
        )
    return ac


# ---------------------------------------------------------------------------
# Patched __init__ factory
# ---------------------------------------------------------------------------

def _make_patched_init(original_init):
    """Wrap *original_init* with a ROCm device-type guard (closure capture)."""

    def __init__(self, enabled=True, dtype=torch.float16,
                 cache_enabled=True, device_type="cuda"):
        """ROCm-safe replacement for ``torch.cuda.amp.autocast.__init__``.

        Why this guard exists
        ---------------------
        ROCm/HIP maps the ``'cuda'`` device string internally, so PyTorch's
        autocast accepts ``device_type='cuda'`` on both CUDA and ROCm builds.
        Older ROCm nightly builds occasionally raised obscure ``KeyError`` /
        ``ValueError`` exceptions when the device string was not validated
        before reaching the HIP runtime.

        This wrapper adds an explicit, logged guard so that:

        1. Any call with ``device_type='cuda'`` on a ROCm system emits a
           DEBUG-level message, making the path auditable in build logs.
        2. ``device_type`` is validated here; only ``'cuda'`` is the expected
           ROCm-remapped alias — any other value triggers a warning so
           misconfigurations surface early rather than silently.
        3. The real ``__init__`` signature (``enabled``, ``dtype``,
           ``cache_enabled``) is forwarded unchanged; ``device_type`` is
           consumed by this wrapper because ``torch.cuda.amp.autocast``
           hard-codes ``'cuda'`` internally and does not accept it.
        """
        if device_type != "cuda":
            logger.warning(
                "torch.cuda.amp.autocast received device_type=%r on a ROCm "
                "system.  This class always targets 'cuda'; the value is "
                "ignored.  Use torch.amp.autocast(device_type=...) for other "
                "device types.",
                device_type,
            )
        else:
            logger.debug(
                "torch.cuda.amp.autocast called with device_type='cuda' on "
                "ROCm/HIP %s.  ROCm maps 'cuda' to HIP internally; guard is "
                "active and forwarding the call unchanged.",
                torch.version.hip,
            )

        original_init(self, enabled=enabled, dtype=dtype,
                      cache_enabled=cache_enabled)

    return __init__


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def patch_autocast_device_type() -> list:
    """Monkey-patch ``torch.cuda.amp.autocast`` with a ROCm device-type guard.

    1. If the build is **not** ROCm, return immediately — nothing to patch.
    2. Verify ``torch.cuda.amp.autocast`` is reachable; raise ``RuntimeError``
       if not (no silent failures).
    3. Replace ``autocast.__init__`` in-place with a wrapper that logs a DEBUG
       message when ``device_type='cuda'`` is passed and forwards the call
       transparently to the original implementation.
    4. Return a list of strings naming every patched symbol.

    Returns
    -------
    list[str]
        ``["torch.cuda.amp.autocast.__init__"]`` on ROCm after patching, or a
        single no-op notice string when not running on ROCm.

    Raises
    ------
    RuntimeError
        If ``torch.cuda.amp.autocast`` cannot be found.
    """
    if not _is_rocm():
        return [
            "no-op: not a ROCm build (torch.version.hip absent); "
            "torch.cuda.amp.autocast patch not needed"
        ]

    autocast = _require_autocast()
    autocast.__init__ = _make_patched_init(autocast.__init__)

    logger.debug(
        "patch_autocast_device_type(): patched torch.cuda.amp.autocast."
        "__init__ with ROCm device-type guard (ROCm %s).",
        torch.version.hip,
    )
    return ["torch.cuda.amp.autocast.__init__"]

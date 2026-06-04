"""
cosmos_rocm/apex_shim.py
------------------------
Drop-in replacement for the ``apex`` package using only PyTorch-native ops.

Registers itself (and its four sub-namespaces) into ``sys.modules`` so that
any code doing::

    from apex.normalization import FusedRMSNorm
    from apex.optimizers import FusedAdam
    import apex.amp as amp
    from apex.parallel import DistributedDataParallel

silently picks up this shim instead.

Design constraints
------------------
* **No CUDA-only or ROCm-only extensions required** — every implementation is
  built from standard ``torch`` and ``torch.nn`` primitives.
* **8-bit float precision is disabled entirely** — BF16 / FP16 are the only
  supported low-precision dtypes.
* Does **not** import from the transformer-engine shim or the flash-attention
  shim; fully self-contained.
* Fully self-contained; max 500 lines.

Idempotency
-----------
If ``apex`` is already present in ``sys.modules`` (e.g. the real apex package
is installed and has already been imported), this shim skips re-registration
entirely.  The ``PATCHED_MODULES`` list will be empty in that case.

``PATCHED_MODULES``
-------------------
A module-level list of the ``sys.modules`` keys that *this shim* registered.
``patch_imports.py`` uses this list to report which namespaces are shimmed.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from typing import Any, Generator, List

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Public contract — filled in at module-level after registration
# ---------------------------------------------------------------------------

#: List of ``sys.modules`` keys registered by this shim on import.
#: Empty when the real ``apex`` package was already present.
PATCHED_MODULES: List[str] = []

# ---------------------------------------------------------------------------
# 0.  Idempotency guard
#     Check before building anything.  Avoids stomping over a real apex
#     installation that the user may have intentionally installed.
# ---------------------------------------------------------------------------

_APEX_ALREADY_PRESENT: bool = "apex" in sys.modules

# ---------------------------------------------------------------------------
# 1.  RMSNorm — prefer the native PyTorch implementation when available
# ---------------------------------------------------------------------------

try:
    # torch.nn.RMSNorm was added in PyTorch 2.4
    _RMSNorm = torch.nn.RMSNorm  # type: ignore[attr-defined]
except AttributeError:
    class _RMSNormFallback(nn.Module):
        """Pure-PyTorch RMSNorm for PyTorch versions < 2.4.

        Accepts (and silently ignores) extra keyword arguments that apex's
        ``FusedRMSNorm`` may receive (e.g. ``sequence_parallel``).
        """

        def __init__(
            self,
            normalized_shape: Any,
            eps: float = 1e-6,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            self.normalized_shape = tuple(normalized_shape)
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x / rms(x) * weight  — pure-PyTorch ops only
            rms_inv = torch.rsqrt(
                x.pow(2).mean(-1, keepdim=True) + self.eps
            )
            return x * rms_inv * self.weight

        def extra_repr(self) -> str:
            return (
                f"normalized_shape={self.normalized_shape}, "
                f"eps={self.eps}"
            )

    _RMSNorm = _RMSNormFallback  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 2.  apex.normalization  sub-module
# ---------------------------------------------------------------------------

_normalization_mod = types.ModuleType(
    "apex.normalization",
    "apex.normalization shim — FusedRMSNorm and FusedLayerNorm via PyTorch.",
)

# FusedRMSNorm  → torch.nn.RMSNorm (or pure-PyTorch fallback)
_normalization_mod.FusedRMSNorm = _RMSNorm          # type: ignore[attr-defined]

# FusedLayerNorm → torch.nn.LayerNorm (identical API for our purposes)
_normalization_mod.FusedLayerNorm = torch.nn.LayerNorm  # type: ignore[attr-defined]

# Convenience re-exports so ``from apex.normalization import *`` works
_normalization_mod.__all__ = ["FusedRMSNorm", "FusedLayerNorm"]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 3.  apex.optimizers  sub-module
# ---------------------------------------------------------------------------

_optimizers_mod = types.ModuleType(
    "apex.optimizers",
    "apex.optimizers shim — FusedAdam via torch.optim.AdamW.",
)

# FusedAdam → torch.optim.AdamW
# AdamW is a superset of Adam with decoupled weight-decay; it covers all
# common apex.optimizers.FusedAdam use-cases with no API changes needed.
_optimizers_mod.FusedAdam = torch.optim.AdamW       # type: ignore[attr-defined]

_optimizers_mod.__all__ = ["FusedAdam"]             # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 4.  apex.amp  sub-module
# ---------------------------------------------------------------------------

def _amp_initialize(
    model: Any,
    optimizer: Any = None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """No-op replacement for ``apex.amp.initialize``.

    Returns ``(model, optimizer)`` unchanged — automatic mixed precision is
    delegated to ``torch.cuda.amp`` / ``torch.amp`` at the call site.

    Parameters
    ----------
    model:
        The model passed to ``apex.amp.initialize``.  Returned unmodified.
    optimizer:
        The optimizer passed to ``apex.amp.initialize``.  Returned unmodified.
    *args, **kwargs:
        All apex-specific arguments are accepted and silently ignored.

    Returns
    -------
    (model, optimizer)
        The original objects, unchanged.
    """
    return (model, optimizer)


@contextmanager
def _amp_scale_loss(
    loss: torch.Tensor,
    optimizer: Any,
    *args: Any,
    **kwargs: Any,
) -> Generator[torch.Tensor, None, None]:
    """No-op context manager replacing ``apex.amp.scale_loss``.

    Yields *loss* unchanged.  The caller is responsible for calling
    ``loss.backward()`` inside the ``with`` block, exactly as with the real
    apex API::

        with amp.scale_loss(loss, optimizer) as scaled_loss:
            scaled_loss.backward()

    Parameters
    ----------
    loss:
        The loss tensor to yield.
    optimizer:
        Accepted for API compatibility; not used.
    *args, **kwargs:
        All apex-specific arguments are accepted and silently ignored.

    Yields
    ------
    torch.Tensor
        The original ``loss`` tensor, unmodified.
    """
    yield loss


_amp_mod = types.ModuleType(
    "apex.amp",
    "apex.amp shim — initialize is a no-op; scale_loss yields the loss unchanged.",
)

_amp_mod.initialize  = _amp_initialize   # type: ignore[attr-defined]
_amp_mod.scale_loss  = _amp_scale_loss   # type: ignore[attr-defined]

_amp_mod.__all__ = ["initialize", "scale_loss"]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 5.  apex.parallel  sub-module
# ---------------------------------------------------------------------------

_parallel_mod = types.ModuleType(
    "apex.parallel",
    "apex.parallel shim — DistributedDataParallel via torch.nn.parallel.",
)

# apex.parallel.DistributedDataParallel → torch.nn.parallel.DistributedDataParallel
_parallel_mod.DistributedDataParallel = (  # type: ignore[attr-defined]
    torch.nn.parallel.DistributedDataParallel
)

_parallel_mod.__all__ = ["DistributedDataParallel"]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 6.  apex  top-level module
#     Built *after* sub-modules so that attribute access works:
#         import apex; apex.normalization.FusedRMSNorm
# ---------------------------------------------------------------------------

_apex_mod = types.ModuleType(
    "apex",
    "apex shim (cosmos_rocm) — BF16/FP16 only; no CUDA-only extensions.",
)

# Attach sub-modules as attributes so dotted access works without a separate
# import statement at the call site.
_apex_mod.normalization = _normalization_mod  # type: ignore[attr-defined]
_apex_mod.optimizers    = _optimizers_mod     # type: ignore[attr-defined]
_apex_mod.amp           = _amp_mod            # type: ignore[attr-defined]
_apex_mod.parallel      = _parallel_mod       # type: ignore[attr-defined]

# Surface the most commonly used symbols directly on the top-level namespace
# so that ``from apex import FusedRMSNorm`` (without the sub-module) also works.
_apex_mod.FusedRMSNorm             = _RMSNorm                              # type: ignore[attr-defined]
_apex_mod.FusedLayerNorm           = torch.nn.LayerNorm                    # type: ignore[attr-defined]
_apex_mod.FusedAdam                = torch.optim.AdamW                     # type: ignore[attr-defined]
_apex_mod.DistributedDataParallel  = torch.nn.parallel.DistributedDataParallel  # type: ignore[attr-defined]

_apex_mod.__all__ = [  # type: ignore[attr-defined]
    "normalization",
    "optimizers",
    "amp",
    "parallel",
    "FusedRMSNorm",
    "FusedLayerNorm",
    "FusedAdam",
    "DistributedDataParallel",
]

# ---------------------------------------------------------------------------
# 7.  sys.modules registration  (idempotent)
# ---------------------------------------------------------------------------

#: Ordered list of (sys.modules key, module object) pairs to register.
_REGISTRATIONS: List[tuple] = [
    ("apex",              _apex_mod),
    ("apex.normalization", _normalization_mod),
    ("apex.optimizers",    _optimizers_mod),
    ("apex.amp",           _amp_mod),
    ("apex.parallel",      _parallel_mod),
]

if not _APEX_ALREADY_PRESENT:
    for _key, _mod in _REGISTRATIONS:
        sys.modules[_key] = _mod
        PATCHED_MODULES.append(_key)
    # Clean up loop variables from the module namespace so they are not
    # accidentally exported.  Only safe to delete when the loop actually ran
    # (i.e. when we were not skipping because apex was already present).
    del _key, _mod

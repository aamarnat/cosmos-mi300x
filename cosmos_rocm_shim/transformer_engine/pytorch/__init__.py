"""
cosmos_rocm_shim.transformer_engine.pytorch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Shim for ``transformer_engine.pytorch``.

Re-exports the ROCm-compatible module implementations from
``.module`` and provides no-op context managers for the FP8 helpers
(``fp8_autocast`` and ``fp8_model_init``) that are called by Cosmos
training code but have no meaningful effect on ROCm hardware.

Usage (drop-in replacement)::

    from transformer_engine.pytorch import (
        Linear,
        LayerNorm,
        RMSNorm,
        TransformerLayer,
        fp8_autocast,
        fp8_model_init,
    )
"""

import contextlib

from cosmos_rocm_shim.transformer_engine.pytorch.module import (  # noqa: F401
    LayerNorm,
    Linear,
    RMSNorm,
    TransformerLayer,
)


@contextlib.contextmanager
def fp8_autocast(**kwargs: object):
    """No-op context manager shim for ``transformer_engine.pytorch.fp8_autocast``.

    On ROCm systems the real FP8 autocast path is unavailable.  This shim
    allows Cosmos code that wraps forward passes in ``fp8_autocast()`` to run
    unmodified; operations simply execute in the default (BF16/FP16) precision.

    All keyword arguments are accepted and silently ignored so that existing
    call-sites (e.g. ``fp8_autocast(enabled=True, fp8_recipe=...)``) work
    without modification.
    """
    yield


@contextlib.contextmanager
def fp8_model_init(**kwargs: object):
    """No-op context manager shim for ``transformer_engine.pytorch.fp8_model_init``.

    Allows Cosmos model-initialisation code that wraps module construction in
    ``fp8_model_init()`` to run on ROCm without modification.  Parameters are
    initialised in the standard PyTorch way (no FP8 meta-tensors).

    All keyword arguments are accepted and silently ignored.
    """
    yield


__all__ = [
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "TransformerLayer",
    "fp8_autocast",
    "fp8_model_init",
]

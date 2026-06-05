"""
cosmos_rocm_shim.transformer_engine.common
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Shim for ``transformer_engine.common``.

Some Cosmos / TE user-code does::

    from transformer_engine.common.recipe import DelayedScaling

This module provides a no-op ``recipe`` sub-module so those imports succeed
without a GPU or the real TransformerEngine library.
"""

from cosmos_rocm_shim.transformer_engine.common import recipe  # noqa: F401

__all__ = ["recipe"]

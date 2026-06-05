"""
cosmos_rocm_shim.transformer_engine.common.recipe
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
No-op shim for ``transformer_engine.common.recipe``.

Provides ``DelayedScaling`` as a plain Python object so that code such as::

    from transformer_engine.common.recipe import DelayedScaling
    recipe = DelayedScaling(margin=0, fp8_format=Format.E4M3)

imports and instantiates without error on ROCm systems where the real
TransformerEngine is absent.
"""


class DelayedScaling:
    """No-op stand-in for ``transformer_engine.common.recipe.DelayedScaling``.

    Accepts (and silently ignores) any keyword arguments so that existing
    call-sites do not need to be modified.
    """

    def __init__(self, **kwargs: object) -> None:
        # Store kwargs for introspection / debugging, but do nothing with them.
        self._kwargs = kwargs

    def __repr__(self) -> str:  # pragma: no cover
        kw = ", ".join(f"{k}={v!r}" for k, v in self._kwargs.items())
        return f"DelayedScaling({kw})"


__all__ = ["DelayedScaling"]

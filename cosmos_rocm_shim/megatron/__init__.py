"""
cosmos_rocm_shim/megatron/__init__.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Top-level package init for the Megatron shim.

Sub-packages (e.g. ``megatron.core``) are **not** eagerly imported here so
that importing this namespace alone carries zero overhead and no hidden
side-effects.  Callers that need ``megatron.core`` must import it explicitly:

    from cosmos_rocm_shim.megatron import core   # explicit
    import cosmos_rocm_shim.megatron.core        # or by full path

No real Megatron package is imported at any point.
"""

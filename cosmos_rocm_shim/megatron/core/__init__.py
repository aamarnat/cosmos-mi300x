"""
cosmos_rocm_shim/megatron/core/__init__.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Package init for the ``megatron.core`` shim.

Exposes the two most-frequently-used sub-modules as direct attributes of
this package so that the common access patterns all work out of the box:

    import megatron.core                             # → this module
    megatron.core.parallel_state.get_data_parallel_rank()
    megatron.core.tensor_parallel.copy_to_tensor_model_parallel_region(x)

    from megatron.core import parallel_state         # explicit attribute
    from megatron.core import tensor_parallel

No real Megatron package is imported at any point.  Both sub-modules are
safe to import without a GPU.
"""

from . import parallel_state  # noqa: F401  — megatron.core.parallel_state
from . import tensor_parallel  # noqa: F401  — megatron.core.tensor_parallel

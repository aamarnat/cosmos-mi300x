"""
cosmos_rocm_shim/megatron/core/parallel_state.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Mock single-GPU parallel state that satisfies every import of
``megatron.core.parallel_state`` without touching the real Megatron
package.

All world-sizes are 1, all ranks are 0, all process-groups are None,
and the state is always considered "initialized".  Functions that
accept configuration arguments silently ignore them (no-op).
"""

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def initialize_model_parallel(*args, **kwargs):
    """No-op initializer — single-GPU, nothing to set up."""
    pass


# ---------------------------------------------------------------------------
# Tensor model parallel
# ---------------------------------------------------------------------------


def get_tensor_model_parallel_rank(*args, **kwargs):
    """Return tensor-model-parallel rank (always 0 for single GPU)."""
    return 0


def get_tensor_model_parallel_world_size(*args, **kwargs):
    """Return tensor-model-parallel world size (always 1 for single GPU)."""
    return 1


def get_tensor_model_parallel_group(*args, **kwargs):
    """Return tensor-model-parallel process group (None for single GPU)."""
    return None


# ---------------------------------------------------------------------------
# Data parallel
# ---------------------------------------------------------------------------


def get_data_parallel_rank(*args, **kwargs):
    """Return data-parallel rank (always 0 for single GPU)."""
    return 0


def get_data_parallel_world_size(*args, **kwargs):
    """Return data-parallel world size (always 1 for single GPU)."""
    return 1


def get_data_parallel_group(*args, **kwargs):
    """Return data-parallel process group (None for single GPU)."""
    return None


# ---------------------------------------------------------------------------
# Pipeline model parallel
# ---------------------------------------------------------------------------


def get_pipeline_model_parallel_rank(*args, **kwargs):
    """Return pipeline-model-parallel rank (always 0 for single GPU)."""
    return 0


def get_pipeline_model_parallel_world_size(*args, **kwargs):
    """Return pipeline-model-parallel world size (always 1 for single GPU)."""
    return 1


def get_pipeline_model_parallel_group(*args, **kwargs):
    """Return pipeline-model-parallel process group (None for single GPU)."""
    return None


# ---------------------------------------------------------------------------
# Initialization status
# ---------------------------------------------------------------------------


def model_parallel_is_initialized(*args, **kwargs):
    """Report that model parallelism is initialized (always True)."""
    return True


def is_initialized(*args, **kwargs):
    """Report that the parallel state is initialized (always True)."""
    return True


def is_unitialized(*args, **kwargs):  # intentional typo matches Megatron API
    """Report that the parallel state is *not* uninitialized (always False)."""
    return False


# ---------------------------------------------------------------------------
# Memory buffer
# ---------------------------------------------------------------------------


def get_global_memory_buffer(*args, **kwargs):
    """Return the global memory buffer (None for single GPU)."""
    return None

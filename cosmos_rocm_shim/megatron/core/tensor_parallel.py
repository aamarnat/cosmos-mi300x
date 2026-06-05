"""
cosmos_rocm_shim/megatron/core/tensor_parallel.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Minimal stub for ``megatron.core.tensor_parallel``.

Provides enough of the public surface to satisfy import-time attribute
lookups without requiring a GPU, CUDA, or the real Megatron package.
Every callable is a no-op or returns a sensible single-GPU default.
"""


# ---------------------------------------------------------------------------
# Column / Row parallel linear helpers
# ---------------------------------------------------------------------------


def copy_to_tensor_model_parallel_region(input_):
    """Identity — no tensor-parallel copy needed on a single GPU."""
    return input_


def reduce_from_tensor_model_parallel_region(input_):
    """Identity — no all-reduce needed on a single GPU."""
    return input_


def scatter_to_tensor_model_parallel_region(input_):
    """Identity — no scatter needed on a single GPU."""
    return input_


def gather_from_tensor_model_parallel_region(input_):
    """Identity — no gather needed on a single GPU."""
    return input_


# ---------------------------------------------------------------------------
# Random / dropout utilities
# ---------------------------------------------------------------------------


def get_cuda_rng_tracker():
    """Return None — RNG tracker is not required for single-GPU inference."""
    return None


def model_parallel_cuda_manual_seed(seed):
    """No-op — single GPU uses the global CUDA seed directly."""
    pass


# ---------------------------------------------------------------------------
# Vocabulary parallel cross-entropy
# ---------------------------------------------------------------------------


def vocab_parallel_cross_entropy(vocab_parallel_logits, target):
    """
    Passthrough cross-entropy stub.

    On a real multi-GPU setup this would perform an all-reduce across the
    tensor-parallel group.  With a single GPU the logits span the full
    vocabulary, so we delegate straight to PyTorch.
    """
    import torch  # deferred — not required at import time

    return torch.nn.functional.cross_entropy(vocab_parallel_logits, target)

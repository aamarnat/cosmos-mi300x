"""
cosmos_rocm_shim.transformer_engine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Shim package that shadows ``transformer_engine`` for ROCm environments where
the real TransformerEngine is not available.  All public sub-packages are
importable without a GPU or CUDA/HIP device present.
"""

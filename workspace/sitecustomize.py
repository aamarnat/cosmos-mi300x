"""sitecustomize.py — Auto-injected ROCm shim modules for Cosmos."""

# PATCHED-ROCM: This file ensures cosmos_rocm_shim modules shadow real
# TE/Apex/Megatron before any Cosmos code imports them transitively.
# Purpose: CUDA→HIP/ROCm compatibility layer.  Python loads sitecustomize.py
# automatically at interpreter startup (before any user code), so placing this
# file on sys.path (or in site-packages) guarantees the shims win the import
# race against the real transformer_engine / apex / megatron packages.

import sys
import importlib

_SHIM_MAP = {
    # transformer_engine shims
    'transformer_engine': 'cosmos_rocm_shim.transformer_engine',
    'transformer_engine.pytorch': 'cosmos_rocm_shim.transformer_engine.pytorch',
    'transformer_engine.pytorch.attention': 'cosmos_rocm_shim.transformer_engine.pytorch.attention',
    'transformer_engine.pytorch.transformer': 'cosmos_rocm_shim.transformer_engine.pytorch.transformer',
    'transformer_engine.pytorch.module': 'cosmos_rocm_shim.transformer_engine.pytorch.module',
    'transformer_engine.pytorch.fp8': 'cosmos_rocm_shim.transformer_engine.pytorch.fp8',
    # apex shims
    'apex': 'cosmos_rocm_shim.apex',
    'apex.normalization': 'cosmos_rocm_shim.apex.normalization',
    'apex.optimizers': 'cosmos_rocm_shim.apex.optimizers',
    'apex.normalization.fused_layer_norm': 'cosmos_rocm_shim.apex.normalization',
    # megatron shims
    'megatron': 'cosmos_rocm_shim.megatron',
    'megatron.core': 'cosmos_rocm_shim.megatron.core',
    'megatron.core.transformer': 'cosmos_rocm_shim.megatron.core.transformer',
}

_injected = False
for target_mod, shim_mod in _SHIM_MAP.items():
    if target_mod not in sys.modules:
        try:
            sys.modules[target_mod] = importlib.import_module(shim_mod)
            _injected = True
        except ImportError:
            print(
                f'[sitecustomize] WARNING: ROCm shim {shim_mod!r} not found, '
                f'{target_mod!r} will use real package (may fail on ROCm)',
                file=sys.stderr,
            )

if _injected:
    print('[sitecustomize] ROCm shims injected', file=sys.stderr)

import sys
import cosmos_rocm.te_shim  # must not raise

# 1. Check all required names are present on the module
required = ['Linear', 'LayerNorm', 'RMSNorm', 'DotProductAttention',
            'make_graphed_callables', 'fp8_autocast', 'fp8_model_init', 'Float8Tensor']
for name in required:
    assert hasattr(cosmos_rocm.te_shim, name), f'Missing: {name}'

# 2. Check sys.modules entries
for key in ['transformer_engine', 'transformer_engine.pytorch',
            'transformer_engine.pytorch.attention', 'transformer_engine.common']:
    assert key in sys.modules, f'sys.modules missing: {key}'
    assert sys.modules[key] is cosmos_rocm.te_shim, f'sys.modules[{key}] is wrong module'

# 3. Check that 'from transformer_engine.pytorch import Linear' works
from transformer_engine.pytorch import Linear, LayerNorm, RMSNorm
import torch
assert Linear is torch.nn.Linear
assert LayerNorm is torch.nn.LayerNorm

# 4. Check FP8 context managers are usable no-ops
with cosmos_rocm.te_shim.fp8_autocast(enabled=True):
    pass  # must not raise
with cosmos_rocm.te_shim.fp8_model_init():
    pass  # must not raise

# 5. Check make_graphed_callables is identity
f = lambda x: x
assert cosmos_rocm.te_shim.make_graphed_callables(f) is f

# 6. Quick DotProductAttention smoke test
import torch
dpa = cosmos_rocm.te_shim.DotProductAttention(num_attention_heads=8, kv_channels=64)
q = torch.randn(4, 8, 16, 64)  # B, H, S, D
k = torch.randn(4, 8, 16, 64)
v = torch.randn(4, 8, 16, 64)
out = dpa(q, k, v)
assert out.shape == (4, 8, 16, 64), f'Bad shape: {out.shape}'

# 7. RMSNorm smoke test
rms = cosmos_rocm.te_shim.RMSNorm(64)
x = torch.randn(2, 16, 64)
y = rms(x)
assert y.shape == x.shape

# 8. cosmos_rocm/__init__.py exists
import importlib
assert importlib.util.find_spec('cosmos_rocm') is not None

print('ALL CHECKS PASSED')

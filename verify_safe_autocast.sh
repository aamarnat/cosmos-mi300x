#!/usr/bin/env bash
# Inline verification script for safe_autocast (T027).
# Not a permanent test — run once to confirm both fp16 and bf16 work.
# Expected output: "safe_autocast: PASS"
set -euo pipefail

python3 - <<'PYEOF'
import torch
from cosmos_hip_compat import apply_all_patches, safe_autocast

apply_all_patches()

errors = []

# Test 1: float16 — should not raise
try:
    with safe_autocast(dtype=torch.float16):
        x = torch.randn(2, 2, device='cpu')
        y = x @ x
except Exception as e:
    errors.append(f'float16 raised: {type(e).__name__}: {e}')

# Test 2: bfloat16 — should not raise
try:
    with safe_autocast(dtype=torch.bfloat16):
        x = torch.randn(2, 2, device='cpu')
        y = x @ x
except Exception as e:
    errors.append(f'bfloat16 raised: {type(e).__name__}: {e}')

if errors:
    for err in errors:
        print(f'FAIL: {err}')
    raise SystemExit(1)
else:
    print('safe_autocast: PASS')
PYEOF

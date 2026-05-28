# Verification Report — `preprocess_input.py` (synthetic-image mode)

**Date**: 2026-05-28
**Branch**: T023
**Command**: `python preprocess_input.py --output input_tensor.pt --precision fp32`

---

## Results Summary

| # | Criterion | Result | Details |
|---|-----------|--------|---------|
| 1 | Script runs without errors | ✅ PASS | Completed in ~0.12 s |
| 2 | Exit code 0 | ✅ PASS | `EXIT_CODE=0` |
| 3 | `input_tensor.pt` exists & loadable | ✅ PASS | `torch.load()` returns a `Tensor` |
| 4 | Shape `(1, 3, 576, 1024)`, dtype `torch.float32` | ✅ PASS | Exact match |
| 5 | Tensor min ≥ −1.0 and max ≤ 1.0 | ✅ PASS | min=−1.000000, max=1.000000 |
| 6 | `synthetic_ball.png` exists & is valid image | ✅ PASS | PIL `verify()` succeeds; size (640, 480) |
| 7 | stdout contains `shape`, `dtype`, `min`, `max`, time | ✅ PASS | All keywords present; time `0.1206s` |

## Raw stdout

```
shape   : (1, 3, 576, 1024)
dtype   : torch.float32
min     : -1.000000
max     : 1.000000
elapsed : 0.1206s
```

## Failures

**None.** All 7 criteria passed.

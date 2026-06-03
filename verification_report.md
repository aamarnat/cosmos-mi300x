# system_info.py Verification Report

**Timestamp:** 2026-06-03T04:27:43.838318+00:00

**Python:** `/home/aamarnat/projects/parallelization_sarathi/sarathi/.venv/bin/python`


## Commands Used

The following shell commands were executed during verification:

```bash
/home/aamarnat/projects/parallelization_sarathi/sarathi/.venv/bin/python -c "from system_info import collect_system_info; info = collect_system_info(); print(type(info))"
/home/aamarnat/projects/parallelization_sarathi/sarathi/.venv/bin/python system_info.py
```

## Results

| # | Check | Result | Details |
|---|-------|--------|---------|
| 1 | File exists | PASS ✅ | `system_info.py` found at `/home/aamarnat/projects/sarathi-work/e2e-vera/.sarathi/worktrees/T023/system_info.py`. |
| 2 | Importability | PASS ✅ | Exit code 0; stdout contains `<class 'dict'>`. |
| 3 | Schema completeness | PASS ✅ | All sections and keys match expected schema. |
| 4 | No None values | PASS ✅ | No None values found. |
| 5 | Type checks | PASS ✅ | All type assertions passed. |
| 6 | Subprocess safety — static analysis | PASS ✅ | All 10 `subprocess.run(` calls pass static analysis. |
| 7 | Standalone execution | PASS ✅ | Exit code 0, valid JSON, correct top-level schema. |
| 8 | Docstring / commands documentation | PASS ✅ | Module docstring present with 6 documented commands. |

## Failures and Fallbacks

No failures or fallbacks occurred.

## Timing

| # | Check | Duration (seconds) |
|---|-------|--------------------|
| 1 | File exists | 0.00 s |
| 2 | Importability | 11.32 s |
| 3 | Schema completeness | 10.45 s |
| 4 | No None values | 0.86 s |
| 5 | Type checks | 0.77 s |
| 6 | Subprocess safety — static analysis | 0.02 s |
| 7 | Standalone execution | 10.83 s |
| 8 | Docstring / commands documentation | 0.01 s |

## Summary

**8/8 checks passed.**

# Verification Report: `scripts/collect_system_info.py`

**Date:** 2026-06-04
**Reviewer:** Sarathi Agent
**Script under test:** `scripts/collect_system_info.py` (branch `T036`)

---

## Check 1 — Syntax compilation

**Command:**
```bash
python -m py_compile scripts/collect_system_info.py
echo $?
```

**Raw output:**
```
EXIT_CODE=0
```

**Verdict: ✅ PASS** — Exit code is 0. The script compiles without syntax errors.

---

## Check 2 — `run()` helper with `try/except` returning `default`

**Command:**
```bash
grep -n 'def run' scripts/collect_system_info.py
grep -n 'except' scripts/collect_system_info.py
grep -n 'return.*default' scripts/collect_system_info.py
```

**Raw output:**
```
=== grep -n 'def run' ===
11:def run(cmd, default="N/A"):
EXIT_CODE=0

=== grep -n 'except' ===
19:    except Exception:
56:        except Exception:
90:        except importlib.metadata.PackageNotFoundError:
92:        except Exception:
103:    except Exception:
114:    except Exception:
EXIT_CODE=0

=== grep -n 'return.*default' ===
12:    """Run a shell command; return stripped stdout or *default* on any error."""
20:        return default
EXIT_CODE=0
```

**Verdict: ✅ PASS** — `run()` is defined at line 11 with a `default="N/A"` parameter. It contains a `try/except Exception` at line 19, and `return default` at line 20 inside the `except` block. All criteria satisfied.

---

## Check 3 — `main()` function with all 6 info categories

**Command:**
```bash
grep -n 'def main' scripts/collect_system_info.py
grep -n "'gpu'\|\"gpu\"\|'rocm'\|\"rocm\"\|'pytorch'\|\"pytorch\"\|'packages'\|\"packages\"\|'hardware'\|\"hardware\"\|'cosmos'\|\"cosmos\"" scripts/collect_system_info.py
```

**Raw output:**
```
=== grep -n 'def main' ===
23:def main():
EXIT_CODE=0

=== grep keys ===
197:        "gpu": {
202:        "rocm": {
208:        "pytorch": {
213:        "packages": packages,
214:        "hardware": {
220:        "cosmos": {
EXIT_CODE=0
```

**Verdict: ✅ PASS** — `main()` is defined at line 23. All 6 keys are present in the assembled `info` dict: `gpu` (line 197), `rocm` (line 202), `pytorch` (line 208), `packages` (line 213), `hardware` (line 214), `cosmos` (line 220). Match count = 6, one per category.

---

## Check 4 — `gpu` section guarded by `torch.cuda.is_available()`

**Command:**
```bash
grep -n 'torch.cuda.is_available' scripts/collect_system_info.py
```

**Raw output:**
```
36:    gpu_available = torch.cuda.is_available()
182:            "torch.cuda.is_available() is True but device_count() is 0. "
EXIT_CODE=0
```

**Verdict: ✅ PASS** — `torch.cuda.is_available()` is called at line 36 and used as the guard (`gpu_available`) before accessing GPU properties (lines 37–46). The second match at line 182 is an anomaly message string, not executable logic.

---

## Check 5 — `packages` section uses `importlib.metadata.version()`

**Command:**
```bash
grep -n 'importlib.metadata' scripts/collect_system_info.py
grep -n 'version(' scripts/collect_system_info.py
```

**Raw output:**
```
=== grep -n 'importlib.metadata' ===
24:    import importlib.metadata
89:            packages[p] = importlib.metadata.version(p)
90:        except importlib.metadata.PackageNotFoundError:
EXIT_CODE=0

=== grep -n 'version(' ===
89:            packages[p] = importlib.metadata.version(p)
EXIT_CODE=0
```

**Verdict: ✅ PASS** — `importlib.metadata` is imported at line 24. `importlib.metadata.version(p)` is called at line 89 inside a loop over `pkg_names`, with proper `PackageNotFoundError` handling at line 90. No hardcoded version strings found; all versions are gathered programmatically.

---

## Check 6 — `hardware` section reads `/proc/cpuinfo`, `/proc/meminfo`, `platform.platform()`, `uname -r`

**Command:**
```bash
grep -n '/proc/cpuinfo\|/proc/meminfo\|platform\.platform\|uname.*-r' scripts/collect_system_info.py
```

**Raw output:**
```
98:        with open("/proc/cpuinfo") as f:
108:        with open("/proc/meminfo") as f:
217:            "os": platform.platform(),
218:            "kernel": run("uname -r"),
EXIT_CODE=0
```

**Verdict: ✅ PASS** — All 4 data sources are present: `/proc/cpuinfo` (line 98), `/proc/meminfo` (line 108), `platform.platform()` (line 217), `uname -r` (line 218). Match count = 4.

---

## Check 7 — `cosmos` section has required keys

**Command:**
```bash
grep -n 'model_id\|params_billions\|attention_implementation\|precision_modes_tested' scripts/collect_system_info.py
```

**Raw output:**
```
221:            "model_id": "nvidia/Cosmos-Predict2.5-14B",
222:            "params_billions": 14.4,
223:            "attention_implementation": "sdpa (torch SDPA → AMD CK kernels)",
224:            "precision_modes_tested": ["bf16", "fp16"],
EXIT_CODE=0
```

**Verdict: ✅ PASS** — All 4 required cosmos keys are present: `model_id` (line 221), `params_billions` (line 222), `attention_implementation` (line 223), `precision_modes_tested` (line 224). Match count = 4.

---

## Check 8 — Output written to `outputs/system_info.json`

**Command:**
```bash
grep -n 'system_info.json' scripts/collect_system_info.py
```

**Raw output:**
```
2:"""Collect system / environment info and write outputs/system_info.json."""
230:    out = Path("outputs/system_info.json")
233:    print(f"System info saved to outputs/system_info.json")
EXIT_CODE=0
```

**Verdict: ✅ PASS** — The output path `outputs/system_info.json` is defined at line 230 using `Path("outputs/system_info.json")`. The directory is created at line 229 (`Path("outputs").mkdir(exist_ok=True)`). Match count = 3.

---

## Check 9 — No hardcoded system values

**Command:**
```bash
grep -n 'AMD\|EPYC\|NVIDIA\|A100\|H100\|MI300\|RTX' scripts/collect_system_info.py
```

**Raw output:**
```
124:            f"The cosmos section references 'sdpa (torch SDPA → AMD CK kernels)' "
150:            "This may indicate a non-ROCm PyTorch build on an AMD system."
223:            "attention_implementation": "sdpa (torch SDPA → AMD CK kernels)",
EXIT_CODE=0
```

**Verdict: ⚠️ PASS (with anomaly flag)** — There are 3 matches, but **none are hardcoded system-detection values**:

| Line | Context | Assessment |
|------|---------|------------|
| 124  | Anomaly message string referencing the attention implementation label | Descriptive text, not a system-detection value |
| 150  | Anomaly message: "non-ROCm PyTorch build on an AMD system" | Diagnostic explanation, not hardcoded HW info |
| 223  | `attention_implementation` cosmos config key value | Static **configuration label** describing the inference mode, not detected hardware |

While lines 124, 150, and 223 contain `AMD`, these are **semantic labels/descriptions** in anomaly messages and the cosmos configuration section — they describe the *intended workload target*, not hardcoded system detection values (like a GPU model name or CPU identifier). No instances of `EPYC`, `NVIDIA` (as hardware), `A100`, `H100`, `MI300`, or `RTX` were found as hardcoded system values.

**Anomaly flagged:** Line 223 contains `"sdpa (torch SDPA → AMD CK kernels)"` as a static string in the `cosmos` section. This is a design choice (the attention implementation label is part of the benchmark specification) rather than a dynamically-detected value. See the Anomalies section below.

---

## Check 10 — `rocm-smi` failure handled gracefully

**Command:**
```bash
grep -n 'rocm-smi' scripts/collect_system_info.py
```

**Raw output:**
```
64:        "rocm-smi --showdriverversion "
EXIT_CODE=0
```

**Cross-reference with Check 2 (`run()` helper):**

Lines 63–66 of the script show:
```python
    driver_version = run(
        "rocm-smi --showdriverversion "
        "| grep -oP 'Driver version:\\s*\\K\\S+'"
    )
```

The `rocm-smi` command is invoked via the `run()` helper (defined at line 11), which wraps every shell call in `try/except Exception` and returns `"N/A"` on failure (line 20).

**Verdict: ✅ PASS** — `rocm-smi` is invoked exclusively through the `run()` helper, which catches all exceptions and returns the default `"N/A"` value. Match count = 1.

---

## Summary Table

| Check # | Description | Command | Exit Code / Match Count | Verdict |
|---------|-------------|---------|------------------------|---------|
| 1 | Syntax compilation | `python -m py_compile scripts/collect_system_info.py` | Exit code: **0** | ✅ PASS |
| 2 | `run()` helper with `try/except` returning `default` | `grep -n 'def run' ...` / `grep -n 'except' ...` / `grep -n 'return.*default' ...` | Matches: **1** / **6** / **2** | ✅ PASS |
| 3 | `main()` function with all 6 info categories | `grep -n 'def main' ...` / `grep -n` (6 keys) | Matches: **1** / **6** | ✅ PASS |
| 4 | `gpu` section guarded by `torch.cuda.is_available()` | `grep -n 'torch.cuda.is_available' ...` | Matches: **2** | ✅ PASS |
| 5 | `packages` uses `importlib.metadata.version()` | `grep -n 'importlib.metadata' ...` / `grep -n 'version(' ...` | Matches: **3** / **1** | ✅ PASS |
| 6 | `hardware` reads all 4 sources | `grep -n '/proc/cpuinfo\|...\|uname.*-r' ...` | Matches: **4** | ✅ PASS |
| 7 | `cosmos` section has required keys | `grep -n 'model_id\|params_billions\|...' ...` | Matches: **4** | ✅ PASS |
| 8 | Output written to `outputs/system_info.json` | `grep -n 'system_info.json' ...` | Matches: **3** | ✅ PASS |
| 9 | No hardcoded system values | `grep -n 'AMD\|EPYC\|NVIDIA\|...' ...` | Matches: **3** (see anomaly) | ⚠️ PASS |
| 10 | `rocm-smi` failure handled gracefully | `grep -n 'rocm-smi' ...` | Matches: **1** | ✅ PASS |

**Overall: 10/10 PASS**

---

## Anomalies

1. **Check 9 — `AMD` appears in static strings (lines 124, 150, 223):**
   - **Line 124:** Anomaly message text referencing `"sdpa (torch SDPA → AMD CK kernels)"` — this is a diagnostic message, not a hardcoded detection value.
   - **Line 150:** Anomaly message `"non-ROCm PyTorch build on an AMD system"` — descriptive text in an error diagnostic.
   - **Line 223:** `"attention_implementation": "sdpa (torch SDPA → AMD CK kernels)"` — this is a **static configuration label** in the `cosmos` section describing the intended inference backend. It is part of the benchmark specification rather than dynamically detected hardware info. This is a deliberate design choice: the `cosmos` section documents the *target workload configuration*, not the runtime environment. However, if the intent is for `attention_implementation` to reflect what was actually used at runtime, this should be detected programmatically rather than hardcoded.

   **Impact:** Low. These strings do not affect the correctness of system detection. All actual hardware/software values (`gpu`, `rocm`, `pytorch`, `packages`, `hardware`) are gathered programmatically.

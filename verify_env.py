#!/usr/bin/env python3
"""
verify_env.py – Sanity-check the ROCm / PyTorch environment for MI300X.

Checks performed
----------------
1. torch.cuda.is_available() returns True
2. GPU count >= 1
3. MI300X detected (device name contains 'MI300X' or 'gfx942')
4. VRAM >= 128 GB
5. BF16 matmul on GPU works
6. FP16 matmul on GPU works
7. torch.nn.functional.scaled_dot_product_attention is available (SDPA)

Additionally prints version info for Python, PyTorch, Diffusers, Transformers,
and Accelerate, and attempts to run `rocminfo` for the GPU marketing name.
"""

import subprocess
import sys

# ---------------------------------------------------------------------------
# Version info
# ---------------------------------------------------------------------------
print("=" * 60)
print("Environment version info")
print("=" * 60)

print(f"Python      : {sys.version}")

try:
    import torch
    print(f"PyTorch     : {torch.__version__}")
except ImportError:
    print("PyTorch     : NOT INSTALLED")
    torch = None  # type: ignore[assignment]

try:
    import diffusers
    print(f"Diffusers   : {diffusers.__version__}")
except ImportError:
    print("Diffusers   : NOT INSTALLED")

try:
    import transformers
    print(f"Transformers: {transformers.__version__}")
except ImportError:
    print("Transformers: NOT INSTALLED")

try:
    import accelerate
    print(f"Accelerate  : {accelerate.__version__}")
except ImportError:
    print("Accelerate  : NOT INSTALLED")

# ---------------------------------------------------------------------------
# rocminfo – GPU marketing name
# ---------------------------------------------------------------------------
print()
print("rocminfo GPU marketing name:")
try:
    result = subprocess.run(
        ["rocminfo"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    found = False
    for line in result.stdout.splitlines():
        if "Marketing Name" in line:
            print(f"  {line.strip()}")
            found = True
    if not found:
        print("  (no 'Marketing Name' line found in rocminfo output)")
except FileNotFoundError:
    print("  rocminfo not found – skipping")
except subprocess.TimeoutExpired:
    print("  rocminfo timed out – skipping")

print()
print("=" * 60)
print("Running checks")
print("=" * 60)

# ---------------------------------------------------------------------------
# check() helper
# ---------------------------------------------------------------------------
_results: list[tuple[str, bool, str]] = []


def check(label: str, cond: bool, detail: str = "") -> bool:
    status = "[PASS]" if cond else "[FAIL]"
    suffix = f"  ({detail})" if detail else ""
    print(f"{status} {label}{suffix}")
    _results.append((label, cond, detail))
    return cond


# ---------------------------------------------------------------------------
# Guard: if torch could not be imported every GPU check will fail
# ---------------------------------------------------------------------------
if torch is None:
    check("torch importable", False, "PyTorch is not installed")
    print()
    print(f"0/{len(_results)} checks passed")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Check 1 – CUDA (ROCm) available
# ---------------------------------------------------------------------------
cuda_available = torch.cuda.is_available()
check("torch.cuda.is_available()", cuda_available)

# ---------------------------------------------------------------------------
# Check 2 – GPU count >= 1
# ---------------------------------------------------------------------------
gpu_count = torch.cuda.device_count() if cuda_available else 0
check("GPU count >= 1", gpu_count >= 1, f"detected {gpu_count} device(s)")

# ---------------------------------------------------------------------------
# Check 3 – MI300X detected
# ---------------------------------------------------------------------------
if gpu_count >= 1:
    device_name = torch.cuda.get_device_name(0)
    mi300x_detected = "MI300X" in device_name or "gfx942" in device_name
    check(
        "MI300X detected",
        mi300x_detected,
        f"device name: '{device_name}'",
    )
else:
    device_name = ""
    check("MI300X detected", False, "no GPU available to query")

# ---------------------------------------------------------------------------
# Check 4 – VRAM >= 128 GB
# ---------------------------------------------------------------------------
VRAM_THRESHOLD_BYTES = 128 * 1024 ** 3  # 128 GiB
if gpu_count >= 1:
    total_vram = torch.cuda.get_device_properties(0).total_memory
    vram_gb = total_vram / 1024 ** 3
    check(
        "VRAM >= 128 GB",
        total_vram >= VRAM_THRESHOLD_BYTES,
        f"{vram_gb:.1f} GiB detected",
    )
else:
    check("VRAM >= 128 GB", False, "no GPU available to query")

# ---------------------------------------------------------------------------
# Check 5 – BF16 matmul on GPU
# ---------------------------------------------------------------------------
if cuda_available:
    try:
        a = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda")
        c = torch.matmul(a, b)
        assert c.shape == (64, 64)
        check("BF16 matmul on GPU", True)
    except Exception as exc:
        check("BF16 matmul on GPU", False, str(exc))
else:
    check("BF16 matmul on GPU", False, "CUDA not available")

# ---------------------------------------------------------------------------
# Check 6 – FP16 matmul on GPU
# ---------------------------------------------------------------------------
if cuda_available:
    try:
        a = torch.randn(64, 64, dtype=torch.float16, device="cuda")
        b = torch.randn(64, 64, dtype=torch.float16, device="cuda")
        c = torch.matmul(a, b)
        assert c.shape == (64, 64)
        check("FP16 matmul on GPU", True)
    except Exception as exc:
        check("FP16 matmul on GPU", False, str(exc))
else:
    check("FP16 matmul on GPU", False, "CUDA not available")

# ---------------------------------------------------------------------------
# Check 7 – SDPA available
# ---------------------------------------------------------------------------
sdpa_available = callable(
    getattr(torch.nn.functional, "scaled_dot_product_attention", None)
)
check(
    "torch.nn.functional.scaled_dot_product_attention available (SDPA)",
    sdpa_available,
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
passed = sum(1 for _, ok, _ in _results if ok)
total = len(_results)
print(f"{passed}/{total} checks passed")

if passed < total:
    sys.exit(1)

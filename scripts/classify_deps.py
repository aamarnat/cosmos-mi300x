#!/usr/bin/env python3
"""Classify Cosmos dependencies for CUDA-to-ROCm porting.

Reads deps/cosmos_original_deps.txt, classifies each package, and writes
deps/classification.json.  Uses DEPS_DIR env var or falls back to
deps/ relative to the repo root.
"""
import json
import os
import re
import sys
from pathlib import Path

# -- Paths (no hardcoded absolutes) ----------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEPS_DIR = Path(os.environ.get("DEPS_DIR", _REPO_ROOT / "deps"))
INPUT_FILE = _DEPS_DIR / "cosmos_original_deps.txt"
OUTPUT_FILE = _DEPS_DIR / "classification.json"

# -- Lookup tables ---------------------------------------------------------
CUDA_ONLY_PREFIXES = ("nvidia-", "cuda-", "cudnn")
CUDA_ONLY_NAMES = frozenset({
    "cuda-python", "pycuda", "cupy", "pynvml", "py3nvml", "tensorrt",
    "nvidia-ml-py", "nvidia-ml-py3", "apex", "torch-tensorrt",
})

ROCM_REPLACE = {
    "torch":       "torch (ROCm index wheel)",
    "torchvision": "torchvision (ROCm index wheel)",
    "torchaudio":  "torchaudio (ROCm index wheel)",
    "triton":      "triton-rocm",
}

SOURCE_BUILD = {
    "flash-attn":      "ROCm flash-attention fork (source build)",
    "flash-attention": "ROCm flash-attention fork (source build)",
    "bitsandbytes":    "bitsandbytes-rocm (source build)",
    "xformers":        "ROCm xformers fork (source build)",
    "deepspeed":       "DeepSpeed ROCm (source build)",
}

# -- Helpers ---------------------------------------------------------------
_REQ_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?P<spec>\s*[><=!~][^\s#;]*)?",
)

def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()

def _parse_line(line: str):
    """Return (name, version_spec) or None for skip lines."""
    s = line.split("#")[0].strip() if "#" in line else line.strip()
    # handle "dep  # from file" format too
    if "  # from " in line:
        s = line.split("  # from ")[0].strip()
    if not s or s.startswith("#"):
        return None
    m = _REQ_RE.match(s)
    if not m:
        return None
    name = m.group("name")
    spec = (m.group("spec") or "").strip()
    return name, spec if spec else None

def _classify(name: str):
    canon = _normalise(name)
    for pfx in CUDA_ONLY_PREFIXES:
        if canon.startswith(pfx):
            return "CUDA_ONLY", "CUDA-specific package", None
    if canon in CUDA_ONLY_NAMES:
        return "CUDA_ONLY", "CUDA-specific package", None
    if canon in ROCM_REPLACE:
        r = ROCM_REPLACE[canon]
        return "ROCM_REPLACE", f"Replace with ROCm equivalent: {r}", r
    if canon in SOURCE_BUILD:
        r = SOURCE_BUILD[canon]
        return "SOURCE_BUILD", f"Requires source build: {r}", r
    return "SAFE", "No known CUDA dependency; assumed architecture-agnostic", None

# -- Main ------------------------------------------------------------------
def main():
    if not INPUT_FILE.is_file():
        print(f"ERROR: {INPUT_FILE} not found", file=sys.stderr)
        sys.exit(1)
    try:
        lines = INPUT_FILE.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"ERROR reading {INPUT_FILE}: {exc}", file=sys.stderr)
        sys.exit(1)

    results, counts = [], {"CUDA_ONLY": 0, "ROCM_REPLACE": 0, "SOURCE_BUILD": 0, "SAFE": 0}
    for line in lines:
        parsed = _parse_line(line)
        if parsed is None:
            continue
        name, spec = parsed
        cat, reason, repl = _classify(name)
        counts[cat] += 1
        results.append({
            "package": name, "version_spec": spec,
            "category": cat, "reason": reason, "rocm_replacement": repl,
        })

    results.sort(key=lambda r: (
        {"CUDA_ONLY": 0, "ROCM_REPLACE": 1, "SOURCE_BUILD": 2, "SAFE": 3}[r["category"]],
        r["package"].lower(),
    ))

    try:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"ERROR writing {OUTPUT_FILE}: {exc}", file=sys.stderr)
        sys.exit(1)

    # -- Summary -----------------------------------------------------------
    total = len(results)
    print("=" * 55)
    print("  Cosmos Dependency Classification")
    print("=" * 55)
    print(f"  Input : {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Total : {total}")
    print("-" * 55)
    for cat in ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD", "SAFE"):
        c = counts[cat]
        pct = f"{c / total * 100:.1f}" if total else "0.0"
        print(f"  {cat:<15} {c:>3}  ({pct:>5}%)")
        for r in results:
            if r["category"] == cat:
                ver = r["version_spec"] or ""
                line_str = f"    - {r['package']}{ver}"
                if r["rocm_replacement"]:
                    line_str += f"  -> {r['rocm_replacement']}"
                print(line_str)
    print("=" * 55)

if __name__ == "__main__":
    main()

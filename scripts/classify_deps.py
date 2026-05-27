#!/usr/bin/env python3
"""classify_deps.py

Reads ``deps/cosmos_original_deps.txt`` (produced by extract_cosmos_deps.py),
classifies each dependency into one of four categories, and writes the result
to ``deps/classification.json``.

Categories
----------
CUDA_ONLY
    Packages that are specific to NVIDIA/CUDA and have no ROCm equivalent.
    Examples: ``nvidia-*``, ``cuda-*``, CUDA-flavoured ``triton`` wheels,
    ``cuda-python``.

ROCM_REPLACE
    Packages that have a well-known ROCm wheel or fork that should be
    substituted directly.
    Examples: ``torch`` → ROCm PyPI wheel,
              ``torchvision`` / ``torchaudio`` → ROCm builds,
              ``triton`` → ROCm triton fork,
              ``flash-attn`` → ROCm flash-attention fork.

SOURCE_BUILD
    Packages that require building from source against the ROCm stack.
    Examples: ``bitsandbytes``, ``xformers``, ``deepspeed``.

SAFE
    Pure-Python or architecture-agnostic packages that install unchanged on
    ROCm systems.

Exit codes
----------
0 – success
1 – input file not found or unreadable
"""

import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path helpers (no hardcoded paths)
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SCRIPT_DIR.parent

INPUT_FILE = PROJECT_ROOT / "deps" / "cosmos_original_deps.txt"
OUTPUT_FILE = PROJECT_ROOT / "deps" / "classification.json"

# ---------------------------------------------------------------------------
# Classification tables
# ---------------------------------------------------------------------------

# Packages (canonical, normalised names) that are CUDA-only and have no ROCm
# equivalent.  Matched exactly (after normalisation).
_CUDA_ONLY_EXACT: frozenset[str] = frozenset(
    {
        "cuda-python",
        "cupy",
        "cupy-cuda11x",
        "cupy-cuda12x",
        "pynvml",
        "py3nvml",
        "nvidia-ml-py",
        "nvidia-ml-py3",
        "tensorrt",
        "tensorrt-cu11",
        "tensorrt-cu12",
        "tensorrt-bindings",
        "tensorrt-libs",
        "onnxruntime-gpu",          # CUDA build; ROCm has a separate package
        "torch-tensorrt",
        "apex",                      # NVIDIA Apex
    }
)

# Packages whose *normalised* name starts with one of these prefixes are
# automatically CUDA_ONLY.
_CUDA_ONLY_PREFIXES: tuple[str, ...] = (
    "nvidia-",
    "cuda-",
)

# Packages (exact normalised name) that should be replaced with a ROCm wheel.
# Value is the human-readable replacement description.
_ROCM_REPLACE: dict[str, str] = {
    "torch":          "ROCm PyPI wheel: torch (rocm extra / AMD ROCm index)",
    "torchvision":    "ROCm PyPI wheel: torchvision (AMD ROCm index)",
    "torchaudio":     "ROCm PyPI wheel: torchaudio (AMD ROCm index)",
    "triton":         "ROCm triton fork: https://github.com/ROCm/triton",
    "flash-attn":     "ROCm flash-attention fork: https://github.com/ROCm/flash-attention",
    "flash-attention": "ROCm flash-attention fork: https://github.com/ROCm/flash-attention",
    "xformers":       "ROCm xformers wheel or source build against ROCm torch",
    "transformer-engine": "ROCm Transformer Engine fork: https://github.com/ROCm/TransformerEngine",
    "pytorch-triton": "ROCm triton fork: https://github.com/ROCm/triton",
    "pytorch-triton-rocm": "Already the ROCm triton wheel",
}

# Packages (exact normalised name) that must be built from source for ROCm.
_SOURCE_BUILD: dict[str, str] = {
    "bitsandbytes":   "Build bitsandbytes-rocm from source: https://github.com/ROCm/bitsandbytes",
    "deepspeed":      "Build DeepSpeed with ROCm support from source",
    "vllm":           "Build vLLM with ROCm support from source",
    "llama-cpp-python": "Rebuild with ROCm/HIP backend flags",
    "auto-gptq":      "Build AutoGPTQ with ROCm support from source",
    "autoawq":        "Build AutoAWQ with ROCm support from source",
    "awq":            "Build AWQ with ROCm support from source",
    "exllamav2":      "Build ExLlamaV2 with ROCm support from source",
    "optimum":        "May need ROCm-specific patches; verify compatibility",
}

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*"  # name
    r"(\s*(?:[><=!~^][^\s#;,]*)(?:\s*,\s*[><=!~^][^\s#;,]*)*)?"  # version spec(s)
)


def _normalise(name: str) -> str:
    """Canonical lower-case, hyphen-normalised package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _split_dep(dep_str: str) -> tuple[str, str]:
    """Return (package_name, version_spec) from a raw dependency string."""
    dep_str = dep_str.strip()
    m = _NAME_RE.match(dep_str)
    if not m:
        return dep_str, ""
    name = m.group(1)
    rest = dep_str[len(name):].strip()
    # rest is everything after the name (specifiers, markers, etc.)
    # Strip environment markers for the stored version_spec
    spec = rest.split(";")[0].strip()
    return name, spec


# ---------------------------------------------------------------------------
# Parser for the deps txt file
# ---------------------------------------------------------------------------

def _parse_deps_file(path: Path) -> list[tuple[str, str]]:
    """
    Return list of (raw_dep_string, source_file) pairs from the consolidated
    deps file.  Comment lines and blank lines are skipped.
    """
    entries: list[tuple[str, str]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Lines look like:  <dep>  # from <source>
        if "  # from " in line:
            dep_part, source_part = line.split("  # from ", 1)
            dep_str = dep_part.strip()
            source = source_part.strip()
        else:
            # Unexpected format; treat whole line as dep, no source
            dep_str = stripped
            source = "unknown"
        entries.append((dep_str, source))
    return entries


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def _classify(name: str, version_spec: str) -> tuple[str, str, str | None]:
    """
    Return (category, reason, rocm_replacement | None).
    """
    canon = _normalise(name)

    # 1. Prefix-based CUDA_ONLY check
    for prefix in _CUDA_ONLY_PREFIXES:
        if canon.startswith(prefix):
            return (
                "CUDA_ONLY",
                f"Package name starts with CUDA/NVIDIA-specific prefix '{prefix}'",
                None,
            )

    # 2. Exact-match CUDA_ONLY
    if canon in _CUDA_ONLY_EXACT:
        return (
            "CUDA_ONLY",
            "Known CUDA-only package with no ROCm equivalent",
            None,
        )

    # 3. ROCM_REPLACE
    if canon in _ROCM_REPLACE:
        replacement = _ROCM_REPLACE[canon]
        return (
            "ROCM_REPLACE",
            f"Known package with a ROCm wheel or fork: {replacement}",
            replacement,
        )

    # 4. SOURCE_BUILD
    if canon in _SOURCE_BUILD:
        reason_detail = _SOURCE_BUILD[canon]
        return (
            "SOURCE_BUILD",
            f"Requires source compilation for ROCm: {reason_detail}",
            reason_detail,
        )

    # 5. Default: SAFE
    return (
        "SAFE",
        "Pure-Python or architecture-agnostic package; no ROCm changes required",
        None,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not INPUT_FILE.exists():
        print(
            f"ERROR: Input file not found: {INPUT_FILE}\n"
            "       Run scripts/extract_cosmos_deps.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    entries = _parse_deps_file(INPUT_FILE)

    if not entries:
        print(
            f"WARNING: No dependency entries found in {INPUT_FILE}.",
            file=sys.stderr,
        )

    results: list[dict] = []
    category_counts: dict[str, int] = {
        "CUDA_ONLY": 0,
        "ROCM_REPLACE": 0,
        "SOURCE_BUILD": 0,
        "SAFE": 0,
    }

    for dep_str, _source in entries:
        name, version_spec = _split_dep(dep_str)
        category, reason, rocm_replacement = _classify(name, version_spec)
        category_counts[category] = category_counts.get(category, 0) + 1
        results.append(
            {
                "package": name,
                "version_spec": version_spec,
                "category": category,
                "reason": reason,
                "rocm_replacement": rocm_replacement,
            }
        )

    # Sort output: by category order, then alphabetically within category
    _CATEGORY_ORDER = {"CUDA_ONLY": 0, "ROCM_REPLACE": 1, "SOURCE_BUILD": 2, "SAFE": 3}
    results.sort(
        key=lambda r: (_CATEGORY_ORDER.get(r["category"], 99), r["package"].lower())
    )

    # Write JSON
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Structured summary to stdout
    # ------------------------------------------------------------------
    total = len(results)
    print("=" * 60)
    print("Cosmos Dependency Classification Summary")
    print("=" * 60)
    print(f"Input  : {INPUT_FILE}")
    print(f"Output : {OUTPUT_FILE}")
    print(f"Total dependencies classified: {total}")
    print()

    for cat in ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD", "SAFE"):
        count = category_counts.get(cat, 0)
        pct = (count / total * 100) if total else 0.0
        print(f"  {cat:<15} {count:>3} ({pct:5.1f}%)")

    print()

    for cat in ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD"):
        pkgs = [r for r in results if r["category"] == cat]
        if not pkgs:
            continue
        print(f"── {cat} ({'drop' if cat == 'CUDA_ONLY' else 'replace/build'}) ──")
        for r in pkgs:
            ver = r["version_spec"] or "(any)"
            repl = r["rocm_replacement"]
            if repl:
                print(f"   {r['package']}{ver}")
                print(f"     → {repl}")
            else:
                print(f"   {r['package']}{ver}  [drop / skip]")
        print()

    print(f"Classification written to: {OUTPUT_FILE}")
    sys.exit(0)


if __name__ == "__main__":
    main()

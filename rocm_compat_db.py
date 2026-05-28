"""ROCm compatibility database for CUDA-only Python packages.

This module provides a structured mapping from known CUDA-only packages to
their ROCm-compatible replacements, skip directives, or informational
comments.  It is intentionally data-only (no hardcoded filesystem paths) so
that higher-level tooling (requirement rewriters, CI checks, etc.) can import
and query it without side-effects.

Typical usage
-------------
    from rocm_compat_db import lookup

    info = lookup("torch")
    # {'rocm_replacement': 'torch', 'action': 'replace',
    #  'comment': '...', 'install_extra': '...'}

    info = lookup("some-unknown-pkg")
    # {'rocm_replacement': None, 'action': 'keep', 'comment': 'No ROCm-specific action required.'}

Public API
----------
lookup(package_name)  -- return the compatibility record for *package_name*.
ROCM_COMPAT_DB        -- the raw dict (keyed by canonical lower-case name or prefix).

Running directly
----------------
    python rocm_compat_db.py [package_name ...]

Prints the module version, a summary table of all entries, then — if package
names are supplied on the command line — the resolved record for each one.
Exits non-zero on any error.
"""

import sys
import re

__version__ = "1.0.0"
__all__ = ["ROCM_COMPAT_DB", "lookup"]

# ---------------------------------------------------------------------------
# ROCm PyPI wheel index (public, no filesystem path baked in)
# ---------------------------------------------------------------------------
_ROCM_PYTORCH_INDEX = "https://download.pytorch.org/whl/rocm"

# ---------------------------------------------------------------------------
# Compatibility database
# ---------------------------------------------------------------------------
# Each entry is a dict with the following mandatory keys:
#
#   rocm_replacement : str | None
#       The package name to install instead (None means "nothing to install").
#
#   action : 'keep' | 'replace' | 'skip'
#       keep    -- use the package as-is; no substitution needed.
#       replace -- swap the original package for `rocm_replacement`, usually
#                  from a different index URL.
#       skip    -- drop the package entirely (no ROCm-compatible wheel exists,
#                  or the package is GPU-vendor-specific and has no equivalent).
#
#   comment : str
#       Human-readable explanation shown in reports and logs.
#
# Optional keys (present only when relevant):
#
#   install_extra : str
#       Additional pip flags required (e.g. --index-url / --extra-index-url).
#
#   is_prefix_match : bool
#       When True, `lookup()` treats the key as a *name prefix* rather than an
#       exact match.  Used for namespace-style entries such as "nvidia-".

ROCM_COMPAT_DB: dict[str, dict] = {
    # ------------------------------------------------------------------
    # PyTorch family — official ROCm wheels are published by PyTorch on
    # their own wheel index; the package *name* stays the same but the
    # index URL must change so that pip pulls the ROCm-enabled build.
    # ------------------------------------------------------------------
    "torch": {
        "rocm_replacement": "torch",
        "action": "replace",
        "install_extra": f"--index-url {_ROCM_PYTORCH_INDEX}",
        "comment": (
            "CUDA-flavoured torch wheels are the default on PyPI. "
            "Install the ROCm wheel from the official PyTorch ROCm index "
            f"({_ROCM_PYTORCH_INDEX}) to get HIP/ROCm support."
        ),
    },
    "torchvision": {
        "rocm_replacement": "torchvision",
        "action": "replace",
        "install_extra": f"--index-url {_ROCM_PYTORCH_INDEX}",
        "comment": (
            "torchvision must be installed from the PyTorch ROCm wheel index "
            f"({_ROCM_PYTORCH_INDEX}) to match the ROCm-enabled torch build "
            "and avoid CUDA/HIP ABI mismatches."
        ),
    },
    "torchaudio": {
        "rocm_replacement": "torchaudio",
        "action": "replace",
        "install_extra": f"--index-url {_ROCM_PYTORCH_INDEX}",
        "comment": (
            "torchaudio must be installed from the PyTorch ROCm wheel index "
            f"({_ROCM_PYTORCH_INDEX}) to match the ROCm-enabled torch build "
            "and avoid CUDA/HIP ABI mismatches."
        ),
    },
    # ------------------------------------------------------------------
    # flash-attn — the original Dao-AI-Lab implementation targets CUDA.
    # The ROCm community maintains a fork; however, if the fork wheel is
    # unavailable for a given ROCm version, PyTorch's scaled_dot_product_
    # attention (SDPA) provides a functionally equivalent fallback.
    # ------------------------------------------------------------------
    "flash-attn": {
        "rocm_replacement": "flash-attn",
        "action": "replace",
        "install_extra": (
            "--index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-latest/"
        ),
        "comment": (
            "The upstream flash-attn wheel is CUDA-only. "
            "Use the ROCm fork published at repo.radeon.com; "
            "if unavailable for your ROCm version, fall back to "
            "torch.nn.functional.scaled_dot_product_attention (SDPA) which "
            "dispatches to a fused kernel on MI-series GPUs."
        ),
    },
    # ------------------------------------------------------------------
    # apex — NVIDIA Apex is CUDA-only but AMD ships a ROCm-compatible
    # fork.  It must be built from source; there is no prebuilt wheel.
    # ------------------------------------------------------------------
    "apex": {
        "rocm_replacement": "apex",
        "action": "replace",
        "install_extra": (
            "# Build from source: "
            "git clone https://github.com/ROCmSoftwarePlatform/apex && "
            "cd apex && "
            "pip install -v --no-build-isolation "
            "--config-settings=\"--build-option=--cpp_ext\" "
            "--config-settings=\"--build-option=--cuda_ext\" ."
        ),
        "comment": (
            "NVIDIA Apex has no ROCm PyPI wheel. "
            "AMD maintains a ROCm-compatible fork at "
            "https://github.com/ROCmSoftwarePlatform/apex — build from "
            "source with the cpp_ext and cuda_ext (HIP-compiled) flags."
        ),
    },
    # ------------------------------------------------------------------
    # xformers — no official ROCm wheel; the CUDA extension does not
    # compile cleanly with HIP in typical setups.  Remove from requirements
    # and replace call sites with torch SDPA or equivalent.
    # ------------------------------------------------------------------
    "xformers": {
        "rocm_replacement": None,
        "action": "skip",
        "comment": (
            "xformers has no official ROCm wheel and its CUDA kernels do not "
            "compile cleanly under HIP without significant patching. "
            "Remove from requirements; replace xformers attention calls with "
            "torch.nn.functional.scaled_dot_product_attention (SDPA)."
        ),
    },
    # ------------------------------------------------------------------
    # triton — openai/triton targets CUDA PTX.  AMD publishes triton-rocm
    # (formerly ROCm/triton) which compiles Triton IR to AMDGPU ISA.
    # ------------------------------------------------------------------
    "triton": {
        "rocm_replacement": "triton-rocm",
        "action": "replace",
        "install_extra": "# pip install triton-rocm  (check PyPI for latest version)",
        "comment": (
            "openai/triton targets CUDA PTX and is not directly usable on ROCm. "
            "Replace with 'triton-rocm' (AMD's fork, published on PyPI) which "
            "compiles Triton IR to AMDGPU GCN/CDNA ISA. "
            "If the installed torch already bundles a compatible triton, "
            "a separate install may not be required."
        ),
    },
    # ------------------------------------------------------------------
    # cupy — tightly coupled to CUDA runtime; no ROCm support.
    # ------------------------------------------------------------------
    "cupy": {
        "rocm_replacement": None,
        "action": "skip",
        "comment": (
            "cupy is a CUDA-only library with no ROCm backend. "
            "Remove from requirements and replace usage with "
            "torch tensors on the CUDA/ROCm device or with NumPy for "
            "CPU-side operations."
        ),
    },
    # ------------------------------------------------------------------
    # nvidia-* namespace packages — GPU-vendor SDKs (cuDNN, cuBLAS,
    # NCCL wheels, etc.).  They are meaningless on AMD hardware.
    # ------------------------------------------------------------------
    "nvidia-": {
        "rocm_replacement": None,
        "action": "skip",
        "is_prefix_match": True,
        "comment": (
            "Packages in the 'nvidia-' namespace (cuDNN, cuBLAS, NCCL wheels, "
            "etc.) are NVIDIA-proprietary and have no AMD/ROCm equivalents. "
            "Remove entirely; the ROCm stack ships its own MIOpen, rocBLAS, "
            "and RCCL libraries that are used automatically by ROCm-enabled "
            "PyTorch builds."
        ),
    },
    # ------------------------------------------------------------------
    # transformer-engine — NVIDIA's FP8 training library built on cuDNN.
    # No ROCm support as of 2026; AMD equivalent is in active development.
    # ------------------------------------------------------------------
    "transformer-engine": {
        "rocm_replacement": None,
        "action": "skip",
        "comment": (
            "transformer-engine is an NVIDIA library leveraging cuDNN FP8 "
            "primitives; it has no ROCm-compatible release as of 2026-05. "
            "Remove from requirements. FP8 mixed-precision training on MI300X "
            "can be approached via torch.float8_e4m3fnuz dtypes directly, "
            "pending an official AMD equivalent."
        ),
    },
}


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

_DEFAULT_ENTRY: dict = {
    "rocm_replacement": None,
    "action": "keep",
    "comment": "No ROCm-specific action required.",
}


def lookup(package_name: str) -> dict:
    """Return the ROCm compatibility record for *package_name*.

    Matching rules (applied in order):
    1. Exact match against canonical (lower-cased, whitespace-stripped) key.
    2. Prefix match for entries where ``is_prefix_match`` is True.
    3. Default 'keep' entry when no rule matches.

    Parameters
    ----------
    package_name:
        The package name to look up (case-insensitive, hyphens/underscores
        are *not* normalised — callers should pass the name exactly as it
        appears in requirements files).

    Returns
    -------
    dict
        A copy of the compatibility record so callers cannot mutate the DB.
        Always contains at least ``rocm_replacement``, ``action``, and
        ``comment`` keys.

    Raises
    ------
    TypeError
        If *package_name* is not a str.
    """
    if not isinstance(package_name, str):
        raise TypeError(
            f"package_name must be a str, got {type(package_name).__name__!r}"
        )

    canonical = package_name.strip().lower()

    # 1. Exact match
    if canonical in ROCM_COMPAT_DB:
        return dict(ROCM_COMPAT_DB[canonical])

    # 2. Prefix match
    for key, entry in ROCM_COMPAT_DB.items():
        if entry.get("is_prefix_match") and canonical.startswith(key):
            return dict(entry)

    # 3. Default
    return dict(_DEFAULT_ENTRY)


# ---------------------------------------------------------------------------
# __main__ — print version/module info and optional per-package lookup
# ---------------------------------------------------------------------------

def _print_summary_table() -> None:
    """Print a formatted table of all database entries to stdout."""
    col_pkg    = 30
    col_action = 9
    col_repl   = 30

    header = (
        f"{'Package / Prefix':<{col_pkg}}  "
        f"{'Action':<{col_action}}  "
        f"{'ROCm Replacement':<{col_repl}}  "
        f"Comment (truncated)"
    )
    separator = "-" * len(header)

    print(header)
    print(separator)

    for key, entry in ROCM_COMPAT_DB.items():
        prefix_flag = "*" if entry.get("is_prefix_match") else " "
        pkg_col     = f"{key}{prefix_flag}"
        action_col  = entry["action"]
        repl_col    = entry.get("rocm_replacement") or "(none)"
        comment     = entry["comment"]
        # Truncate long comments for table display
        max_comment = 60
        short_comment = (
            comment[:max_comment] + "…" if len(comment) > max_comment else comment
        )
        print(
            f"{pkg_col:<{col_pkg}}  "
            f"{action_col:<{col_action}}  "
            f"{repl_col:<{col_repl}}  "
            f"{short_comment}"
        )

    print()
    print("  * = prefix match entry (matches any package beginning with this string)")


def _print_lookup(package_name: str) -> None:
    """Pretty-print the lookup result for a single package name."""
    print(f"\n  lookup({package_name!r})")
    print("  " + "-" * 56)
    try:
        result = lookup(package_name)
    except TypeError as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        raise

    for field, value in result.items():
        label = f"  {field}"
        # Wrap long values for readability
        value_str = str(value) if value is not None else "None"
        if len(value_str) > 72:
            print(f"{label:<26}: {value_str[:72]}")
            print(f"{'':26}  {value_str[72:]}")
        else:
            print(f"{label:<26}: {value_str}")


def main(argv: list[str] | None = None) -> int:
    """Entry point when run as a script.

    Returns 0 on success, 1 on any error.
    """
    if argv is None:
        argv = sys.argv[1:]

    try:
        print("=" * 70)
        print(f"  rocm_compat_db  v{__version__}")
        print(f"  Python {sys.version}")
        print(f"  Module: {__file__}")
        print("=" * 70)
        print()

        print(f"  Database contains {len(ROCM_COMPAT_DB)} entries "
              f"({sum(1 for e in ROCM_COMPAT_DB.values() if e.get('is_prefix_match'))} "
              f"are prefix-match rules).\n")

        _print_summary_table()

        if argv:
            print()
            print("=" * 70)
            print("  Per-package lookup results")
            print("=" * 70)
            for pkg in argv:
                _print_lookup(pkg)

        print()
        print("Done.")
        return 0

    except Exception as exc:  # pylint: disable=broad-except
        print(f"\nFATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

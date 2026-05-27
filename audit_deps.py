#!/usr/bin/env python3
"""audit_deps.py — Verify ROCm/MI300X Python dependencies for Cosmos.

Checks every package from requirements_rocm.txt (hardcoded), reports
per-package status, and exits 0 only when all packages pass.
"""

import importlib
import sys

# (import_name, pip_name, expected_version_prefix)
# Version prefix matched with startswith so "2.4.0" matches "2.4.0+rocm6.1".
PACKAGES = [
    # Section 1 — PyTorch stack
    ("torch",            "torch",              "2.4.0"),
    ("torchvision",      "torchvision",        "0.19.0"),
    ("torchaudio",       "torchaudio",         "2.4.0"),
    # Section 2 — Attention / kernels
    ("flash_attn",       "flash-attn",         "2.6.3"),
    ("apex",             "apex",               "0.1"),
    # Section 3 — Megatron / NeMo
    ("megatron.core",    "megatron-core",      "0.8.0"),
    ("nemo_run",         "NeMo-Run",           "0.1.0"),
    ("megatron.energon", "megatron-energon",   "4.0.0"),
    # Section 4 — Core Cosmos deps
    ("einops",           "einops",             "0.7.0"),
    ("einx",             "einx",               "0.1.3"),
    ("huggingface_hub",  "huggingface-hub",    "0.26.2"),
    ("transformers",     "transformers",       "4.48.0"),
    ("peft",             "peft",               "0.14.0"),
    ("sentencepiece",    "sentencepiece",      "0.2.0"),
    ("safetensors",      "safetensors",        "0.4.5"),
    # Section 5 — Media / IO
    ("av",               "av",                 "13.1.0"),
    ("imageio",          "imageio",            "2.36.1"),
    ("mediapy",          "mediapy",            "1.2.3"),
    ("moviepy",          "moviepy",            "1.0.3"),
    # Section 6 — Utilities
    ("hydra",            "hydra-core",         "1.3.2"),
    ("iopath",           "iopath",             "0.1.10"),
    ("loguru",           "loguru",             "0.7.2"),
    ("nltk",             "nltk",               "3.9.1"),
    ("PIL",              "pillow",             "11.1.0"),
    ("termcolor",        "termcolor",          "2.5.0"),
    ("better_profanity", "better-profanity",   "0.7.0"),
    ("retinaface",       "pytorch-retinaface", "0.0.1"),
]


def _get_version(mod, pip_name):
    """Return the installed version string, or None."""
    for attr in ("__version__", "VERSION", "version"):
        v = getattr(mod, attr, None)
        if isinstance(v, str):
            return v
    # Fall back to importlib.metadata
    try:
        from importlib.metadata import version as meta_version
        return meta_version(pip_name)
    except Exception:
        return None


def _check_torch_rocm(mod):
    """Return (ok, reason) for the torch ROCm-vs-CUDA check."""
    hip = getattr(mod, "version", None) and getattr(mod.version, "hip", None)
    cuda = getattr(mod, "version", None) and getattr(mod.version, "cuda", None)
    if hip:
        return True, None
    if cuda:
        return False, "CUDA build detected, ROCm required"
    return False, "neither torch.version.hip nor torch.version.cuda is set"


def _check_flash_attn_rocm(mod):
    """Return (ok, reason) for flash-attn ROCm variant check."""
    try:
        import torch
        hip = getattr(torch, "version", None) and getattr(torch.version, "hip", None)
        if not hip:
            return False, "torch is not a ROCm build; flash-attn ROCm variant unlikely"
    except ImportError:
        return False, "torch not installed; cannot verify flash-attn backend"
    try:  # if the interface submodule loads, the build matches the runtime
        importlib.import_module("flash_attn.flash_attn_interface")
        return True, None
    except Exception as exc:
        return False, f"flash_attn_interface import failed: {exc}"


def main():
    ok_count = 0
    missing_count = 0
    incompat_count = 0
    total = len(PACKAGES)

    for import_name, pip_name, expected_ver in PACKAGES:
        try:
            mod = importlib.import_module(import_name)
        except ImportError:
            print(f"[MISSING]       {pip_name}")
            missing_count += 1
            continue

        version = _get_version(mod, pip_name)

        # ── Special compatibility checks ────────────────────────────────
        if pip_name == "torch":
            rocm_ok, reason = _check_torch_rocm(mod)
            if not rocm_ok:
                print(f"[INCOMPATIBLE]  {pip_name} — {reason}")
                incompat_count += 1
                continue

        if pip_name == "flash-attn":
            rocm_ok, reason = _check_flash_attn_rocm(mod)
            if not rocm_ok:
                print(f"[INCOMPATIBLE]  {pip_name} — {reason}")
                incompat_count += 1
                continue

        # ── Version prefix check ────────────────────────────────────────
        if expected_ver and version and not version.startswith(expected_ver):
            print(
                f"[INCOMPATIBLE]  {pip_name} — "
                f"expected {expected_ver}.*, got {version}"
            )
            incompat_count += 1
            continue

        ver_str = f" ({version})" if version else ""
        print(f"[OK]            {pip_name}{ver_str}")
        ok_count += 1

    # ── Summary ─────────────────────────────────────────────────────────
    print()
    print(
        f"{ok_count}/{total} packages OK, "
        f"{missing_count} missing, "
        f"{incompat_count} incompatible"
    )

    return 0 if ok_count == total else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""audit_deps.py — ROCm/MI300X dependency auditor for Cosmos.
Self-contained: list hardcoded to match requirements_rocm.txt.
Usage : python audit_deps.py
Exit  : 0 = all OK, 1 = any missing or incompatible.
"""
import importlib
import sys

# (import_name, display_name, extra_check_key | None)
PACKAGES = [
    # Section 1 — PyTorch stack
    ("torch",            "torch",             "torch_rocm"),
    ("torchvision",      "torchvision",       None),
    ("torchaudio",       "torchaudio",        None),
    # Section 2 — Attention / kernel acceleration
    ("flash_attn",       "flash-attn",        "flash_attn_rocm"),
    ("apex",             "apex",              None),
    # Section 3 — Megatron / NeMo stack
    ("megatron",         "megatron-core",     None),
    ("nemo_run",         "NeMo-Run",          None),
    ("megatron.energon", "megatron-energon",  None),
    # Section 4 — Core Cosmos Python deps
    ("einops",           "einops",            None),
    ("einx",             "einx",              None),
    ("huggingface_hub",  "huggingface-hub",   None),
    ("transformers",     "transformers",      None),
    ("peft",             "peft",              None),
    ("sentencepiece",    "sentencepiece",     None),
    ("safetensors",      "safetensors",       None),
    # Section 5 — Media / I-O deps
    ("av",               "av",                None),
    ("imageio",          "imageio",           None),
    ("mediapy",          "mediapy",           None),
    ("moviepy",          "moviepy",           None),
    # Section 6 — Utility / infrastructure deps
    ("hydra",            "hydra-core",        None),
    ("iopath",           "iopath",            None),
    ("loguru",           "loguru",            None),
    ("nltk",             "nltk",              None),
    ("PIL",              "pillow",            None),
    ("termcolor",        "termcolor",         None),
    ("better_profanity", "better-profanity",  None),
    ("retinaface",       "pytorch-retinaface",None),
]


def _check_torch_rocm(mod):
    """Confirm this torch wheel is a ROCm build, not a CUDA build."""
    hip_ver  = getattr(mod.version, "hip",  None)
    cuda_ver = getattr(mod.version, "cuda", None)
    if hip_ver:
        return True, f"ROCm/HIP {hip_ver}"
    if cuda_ver:
        return False, f"CUDA build detected (cuda={cuda_ver}), ROCm required"
    return False, "neither torch.version.hip nor torch.version.cuda is set"


def _check_flash_attn_rocm(mod):
    """Confirm flash-attn is the ROCm fork, not the upstream CUDA wheel."""
    # ROCm fork may expose flash_attn.is_rocm = True
    if getattr(mod, "is_rocm", None) is True:
        return True, "ROCm variant confirmed via flash_attn.is_rocm"
    # ROCm fork wheels carry a '+rocm' suffix in __version__
    ver = getattr(mod, "__version__", "")
    if "rocm" in ver.lower():
        return True, f"ROCm variant inferred from version tag ({ver})"
    # Check compiled extension path for 'hip'/'rocm' markers
    try:
        import flash_attn._C as _C  # existence + path check
        src = getattr(_C, "__file__", "") or ""
        if "rocm" in src.lower() or "hip" in src.lower():
            return True, "ROCm variant confirmed via extension path"
    except ImportError:
        pass
    return False, (
        f"ROCm variant not confirmed (version={ver!r}); "
        "install the ROCm/flash-attention fork"
    )


EXTRA_CHECKS = {
    "torch_rocm":      _check_torch_rocm,
    "flash_attn_rocm": _check_flash_attn_rocm,
}


def _version(mod):
    for attr in ("__version__", "version"):
        val = getattr(mod, attr, None)
        if isinstance(val, str):
            return val
    return "unknown"


def audit():
    ok = missing = bad = 0

    for import_name, display_name, check_key in PACKAGES:
        try:
            mod = importlib.import_module(import_name)
        except ImportError:
            print(f"[MISSING]       {display_name}")
            missing += 1
            continue
        except Exception as exc:
            print(f"[INCOMPATIBLE]  {display_name} ({exc})")
            bad += 1
            continue

        ver = _version(mod)

        if check_key:
            compatible, reason = EXTRA_CHECKS[check_key](mod)
            if compatible:
                print(f"[OK]            {display_name} ({ver}, {reason})")
                ok += 1
            else:
                print(f"[INCOMPATIBLE]  {display_name} — {reason}")
                bad += 1
        else:
            print(f"[OK]            {display_name} ({ver})")
            ok += 1

    total = ok + missing + bad
    print()
    print(f"Summary: {ok}/{total} packages OK, {missing} missing, {bad} incompatible.")
    return missing == 0 and bad == 0


if __name__ == "__main__":
    sys.exit(0 if audit() else 1)

#!/usr/bin/env python3
"""Verify that the environment is correctly set up for Cosmos inference."""

import sys
import os


def check(label, fn):
    """Run fn(), print [OK] or [FAIL], return True/False."""
    try:
        result = fn()
        print(f"[OK] {label}: {result}")
        return True
    except Exception as e:
        print(f"[FAIL] {label}: {e}", file=sys.stderr)
        return False


def _require_file(path):
    """Return path if it exists, otherwise raise FileNotFoundError."""
    if os.path.exists(path):
        return path
    raise FileNotFoundError(f"Not found: {path}")


def main():
    results = []

    # --- GPU / ROCm checks ---
    import importlib
    import importlib.util

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is not None:
        import torch

        results.append(check("PyTorch version", lambda: torch.__version__))
        results.append(check("CUDA/ROCm available", lambda: torch.cuda.is_available()))
        results.append(check("GPU name", lambda: torch.cuda.get_device_name(0)))
        results.append(
            check(
                "GPU memory (GB)",
                lambda: round(
                    torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2
                ),
            )
        )
        results.append(
            check("ROCm version (torch.version.hip)", lambda: torch.version.hip)
        )
    else:
        print("[FAIL] torch: module not found", file=sys.stderr)
        results.append(False)

    # --- Package import checks ---
    packages = [
        "diffusers",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "imageio",
        "PIL",
    ]
    for pkg in packages:
        def _import_check(p=pkg):
            mod = importlib.import_module(p)
            return mod.__version__

        results.append(check(f"import {pkg}", _import_check))

    # --- File existence checks ---
    cosmos_model_dir = os.environ.get(
        "COSMOS_MODEL_DIR", "/workspace/models/cosmos-predict2.5-14b"
    )
    model_index_path = os.path.join(cosmos_model_dir, "model_index.json")
    results.append(
        check(
            "model_index.json exists",
            lambda p=model_index_path: _require_file(p),
        )
    )

    input_image_path = "/workspace/inputs/ball_on_table.png"
    results.append(
        check(
            "input image exists",
            lambda p=input_image_path: _require_file(p),
        )
    )

    # --- Summary ---
    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

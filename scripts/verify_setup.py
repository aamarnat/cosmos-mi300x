#!/usr/bin/env python3
"""Verify that the environment is correctly set up for Cosmos inference."""

import sys
import os
import time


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

    import importlib
    import importlib.util
    import importlib.metadata

    # --- GPU / ROCm checks ---
    t0 = time.time()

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
                    torch.cuda.get_device_properties(0).total_mem / 1024 ** 3, 2
                )
                if hasattr(torch.cuda.get_device_properties(0), "total_mem")
                else round(
                    torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2
                ),
            )
        )
        results.append(
            check("ROCm version (torch.version.hip)", lambda: torch.version.hip)
        )

        # FP16 support check
        def _check_fp16():
            t = torch.tensor([1.0], dtype=torch.float16, device="cuda")
            del t
            return True

        results.append(check("FP16 support", _check_fp16))

        # BF16 support check
        def _check_bf16():
            supported = torch.cuda.is_bf16_supported()
            if not supported:
                raise RuntimeError("BF16 not supported on this GPU")
            return True

        results.append(check("BF16 support", _check_bf16))
    else:
        print("[FAIL] torch: module not found", file=sys.stderr)
        results.append(False)

    elapsed_gpu = time.time() - t0
    print(f"  [TIME] GPU/ROCm checks: {elapsed_gpu:.2f}s")

    # --- Package import checks ---
    t0 = time.time()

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
            if p == "PIL":
                # PIL doesn't reliably expose __version__; use Pillow metadata.
                return importlib.metadata.version("Pillow")
            return mod.__version__

        results.append(check(f"import {pkg}", _import_check))

    elapsed_pkg = time.time() - t0
    print(f"  [TIME] Package import checks: {elapsed_pkg:.2f}s")

    # --- File existence checks ---
    t0 = time.time()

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

    # Model weight file validation (.safetensors or .bin)
    def _check_model_weights():
        weight_extensions = (".safetensors", ".bin")
        if not os.path.isdir(cosmos_model_dir):
            raise FileNotFoundError(
                f"Model directory not found: {cosmos_model_dir}. "
                f"Download weights with: huggingface-cli download "
                f"nvidia/Cosmos-Predict2.5-14B-Video2World --local-dir {cosmos_model_dir}"
            )
        found = []
        for root, _dirs, files in os.walk(cosmos_model_dir):
            for f in files:
                if f.endswith(weight_extensions):
                    found.append(os.path.join(root, f))
        if not found:
            raise FileNotFoundError(
                f"No .safetensors or .bin weight files found in {cosmos_model_dir}. "
                f"Download weights with: huggingface-cli download "
                f"nvidia/Cosmos-Predict2.5-14B-Video2World --local-dir {cosmos_model_dir}"
            )
        return f"{len(found)} weight file(s) found"

    results.append(check("model weight files", _check_model_weights))

    input_image_path = "/workspace/inputs/ball_on_table.png"
    results.append(
        check(
            "input image exists",
            lambda p=input_image_path: _require_file(p),
        )
    )

    elapsed_files = time.time() - t0
    print(f"  [TIME] File existence checks: {elapsed_files:.2f}s")

    # --- Summary ---
    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

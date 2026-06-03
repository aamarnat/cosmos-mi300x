#!/usr/bin/env python3
"""Download HuggingFace model weights for Cosmos-Predict2.5-14B."""

import argparse
import os
import sys
import time

from huggingface_hub import login, snapshot_download

REPO_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"


def download_model(model_dir: str, hf_token: str | None = None) -> str:
    """Download model weights from HuggingFace and validate expected files."""
    os.makedirs(model_dir, exist_ok=True)

    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
    else:
        print("WARNING: No HF token found. Downloading gated models may fail.")

    # Phase 1 — Download
    t0 = time.time()
    download_path = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"[TIMING] Download completed in {time.time() - t0:.2f}s")

    # Phase 2 — Validation
    t1 = time.time()
    expected_files = [
        os.path.join(model_dir, "model_index.json"),
        os.path.join(model_dir, "transformer", "config.json"),
        os.path.join(model_dir, "vae", "config.json"),
    ]
    missing = [f for f in expected_files if not os.path.exists(f)]
    if missing:
        print("ERROR: The following expected model weight files are missing:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)
    else:
        print("All expected model weight files found.")
    print(f"[TIMING] Validation completed in {time.time() - t1:.2f}s")

    return download_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Cosmos model weights from HuggingFace."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/workspace/models/cosmos-predict2.5-14b",
        help="Directory to store downloaded model weights.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace API token for gated model access.",
    )
    args = parser.parse_args()
    download_model(args.model_dir, args.hf_token)

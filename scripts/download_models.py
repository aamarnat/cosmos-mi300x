#!/usr/bin/env python3
"""Download Cosmos Predict2.5-14B model weights from Hugging Face Hub."""

import argparse
import os
import sys

from huggingface_hub import snapshot_download, login

REPO_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"


def download_model(model_dir: str, hf_token: str | None = None) -> str:
    """Download model weights to the specified directory.

    Args:
        model_dir: Local directory to store the downloaded model.
        hf_token: Optional Hugging Face API token for gated repos.

    Returns:
        The path where the model was downloaded.
    """
    os.makedirs(model_dir, exist_ok=True)

    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
    else:
        print("WARNING: No HF token provided. If the repo is gated, download will fail.")

    download_path = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    expected_files = [
        "model_index.json",
        "transformer/config.json",
        "vae/config.json",
    ]
    missing = [f for f in expected_files if not os.path.isfile(os.path.join(model_dir, f))]
    if missing:
        print(f"WARNING: Missing expected files after download: {missing}")
        sys.exit(1)

    return download_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Cosmos Predict2.5-14B model weights.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/workspace/models/cosmos-predict2.5-14b",
        help="Directory to download model weights into.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face API token (or set HF_TOKEN env var).",
    )
    args = parser.parse_args()
    path = download_model(args.model_dir, args.hf_token)
    print(f"Model downloaded to: {path}")

#!/usr/bin/env python3
"""Download Cosmos Predict2.5-14B model weights from Hugging Face Hub.

This script handles authentication, downloading via snapshot_download,
and defensive validation of expected weight files after download.
"""

import argparse
import os
import sys

from huggingface_hub import login, snapshot_download

REPO_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"


def download_model(model_dir: str, hf_token: str | None = None):
    """Download model weights to the specified directory.

    Args:
        model_dir: Local directory to store the downloaded model.
        hf_token: Optional Hugging Face authentication token. Falls back
            to the HF_TOKEN environment variable if not provided.

    Returns:
        The path returned by snapshot_download on success.
    """
    os.makedirs(model_dir, exist_ok=True)

    # Resolve HF token: explicit parameter takes precedence over env var.
    token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")

    if token:
        login(token=token)
    else:
        print(
            "WARNING: No HF token was found. Downloading gated models may fail. "
            "Set the HF_TOKEN environment variable or pass --hf-token."
        )

    download_path = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    # --- Defensive weight validation (team rule) ---
    # Verify that all three expected files are present after download.
    expected_files = [
        os.path.join(model_dir, "model_index.json"),
        os.path.join(model_dir, "transformer", "config.json"),
        os.path.join(model_dir, "vae", "config.json"),
    ]

    missing_files = [f for f in expected_files if not os.path.exists(f)]

    if missing_files:
        print("ERROR: The following expected model weight files are missing:")
        for missing in missing_files:
            print(f"  - {missing}")
        sys.exit(1)

    print(f"SUCCESS: Model downloaded and validated at {download_path}")
    return download_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Cosmos Predict2.5-14B model weights from Hugging Face Hub."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/workspace/models/cosmos-predict2.5-14b",
        help="Local directory to store the downloaded model weights.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face authentication token. Falls back to HF_TOKEN env var.",
    )
    args = parser.parse_args()
    download_model(args.model_dir, args.hf_token)

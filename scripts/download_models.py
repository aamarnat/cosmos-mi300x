#!/usr/bin/env python3
"""Download Cosmos Predict2.5-14B model weights from Hugging Face Hub.

This script uses the huggingface_hub library to download the model snapshot
for nvidia/Cosmos-Predict2.5-14B (diffusers/base/post-trained revision),
validates that the expected weight files are present, and reports wall-clock
timing for each phase.
"""

import argparse
import os
import sys
import time

from huggingface_hub import login, snapshot_download

REPO_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"


def download_model(model_dir: str, hf_token: str | None = None):
    """Download the model snapshot and validate expected weight files.

    Args:
        model_dir: Local directory to store the downloaded model.
        hf_token: Optional Hugging Face API token. Falls back to the
            ``HF_TOKEN`` environment variable when not provided.

    Returns:
        The path returned by ``snapshot_download``.
    """
    os.makedirs(model_dir, exist_ok=True)

    # Resolve HF token: explicit parameter > environment variable
    token = hf_token if hf_token else os.environ.get("HF_TOKEN")

    if token:
        login(token=token)
    else:
        print(
            "WARNING: No HF token was found. Downloading gated models may fail."
        )

    # ------------------------------------------------------------------
    # Phase 1: Download
    # ------------------------------------------------------------------
    t0 = time.time()
    download_path = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"[TIMING] Download completed in {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------
    # Phase 2: Validation
    # ------------------------------------------------------------------
    t1 = time.time()

    expected_files = [
        os.path.join(model_dir, "model_index.json"),
        os.path.join(model_dir, "transformer", "config.json"),
        os.path.join(model_dir, "vae", "config.json"),
    ]

    missing = [f for f in expected_files if not os.path.exists(f)]

    if missing:
        print("ERROR: The following expected model weight files are missing:")
        for path in missing:
            print(path)
        sys.exit(1)
    else:
        print("Success: All expected weight files were found.")

    print(f"[TIMING] Validation completed in {time.time() - t1:.2f}s")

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
        help="Hugging Face API token for accessing gated models.",
    )
    args = parser.parse_args()
    download_model(args.model_dir, args.hf_token)

#!/usr/bin/env python3
"""Download Cosmos-Predict2.5-14B model weights from the Hugging Face Hub.

This script pulls the full diffusers checkpoint for the NVIDIA
Cosmos-Predict2.5-14B model into a local directory.  It implements
defensive error handling: if any expected weight files are absent after the
download completes the script prints a WARNING and exits with a non-zero
status so that downstream pipeline steps fail fast rather than silently
proceeding with an incomplete model tree.
"""

import argparse
import os
import sys

from huggingface_hub import login, snapshot_download

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"

# Files that must be present for the checkpoint to be considered complete.
_EXPECTED_FILES = [
    "model_index.json",
    "transformer/config.json",
    "vae/config.json",
]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def download_model(model_dir: str, hf_token: str | None = None) -> str:
    """Download the model snapshot to *model_dir* and verify key files exist.

    Parameters
    ----------
    model_dir:
        Local directory that will receive the downloaded checkpoint.
    hf_token:
        Optional Hugging Face access token.  When *None* the function falls
        back to the ``HF_TOKEN`` environment variable.  A WARNING is emitted
        when neither source provides a token (gated repos will fail).

    Returns
    -------
    str
        Absolute path to the directory containing the downloaded checkpoint.
    """
    # Ensure the target directory exists.
    os.makedirs(model_dir, exist_ok=True)

    # Resolve the HF token and authenticate when one is available.
    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
    else:
        print(
            "WARNING: No Hugging Face token provided via --hf-token or the "
            "HF_TOKEN environment variable.  Downloads from gated repositories "
            "will fail.",
            file=sys.stderr,
        )

    # Pull the full snapshot from the Hub.
    download_path: str = snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=model_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )

    # Verify that the key files are present.
    missing = [
        f for f in _EXPECTED_FILES
        if not os.path.isfile(os.path.join(download_path, f))
    ]
    if missing:
        print(
            "WARNING: The following expected model files are missing after "
            f"download — the checkpoint may be incomplete: {missing}",
            file=sys.stderr,
        )
        sys.exit(1)

    return download_path


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download the Cosmos-Predict2.5-14B diffusers checkpoint from "
            "the Hugging Face Hub."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        default="/workspace/models/cosmos-predict2.5-14b",
        help="Local directory to store the downloaded model weights.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help=(
            "Hugging Face access token for gated repositories.  "
            "Falls back to the HF_TOKEN environment variable when omitted."
        ),
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    path = download_model(model_dir=args.model_dir, hf_token=args.hf_token)
    print(f"Model downloaded successfully to: {path}")


if __name__ == "__main__":
    main()

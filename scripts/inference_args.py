import argparse
import os


def parse_args():
    """Return parsed CLI arguments for the inference pipeline."""
    parser = argparse.ArgumentParser(
        description="Cosmos diffusion-based video inference",
    )
    parser.add_argument(
        "--input-image",
        type=str,
        default=None,
        help="Path to the input image file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/",
        help="Directory for generated outputs",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=os.environ.get("COSMOS_CHECKPOINT", "./checkpoints/"),
        help="Directory containing model checkpoints",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "bf16"],
        default="fp16",
        help="Floating-point precision for inference",
    )
    return parser.parse_args()

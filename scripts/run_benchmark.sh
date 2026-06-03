#!/usr/bin/env bash
# Run FP16 and BF16 inference back-to-back, then generate the report.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/workspace/models/cosmos-predict2.5-14b}"
IMAGE="${IMAGE:-/workspace/inputs/ball_on_table.png}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs}"
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Cosmos 2.5 MI300X Benchmark ==="
echo "Model:  $MODEL_DIR"
echo "Image:  $IMAGE"
echo "Output: $OUTPUT_DIR"
echo ""

# Create input image if it doesn't exist
if [ ! -f "$IMAGE" ]; then
    echo "Creating input image..."
    python "$SCRIPTS_DIR/create_input_image.py" --output "$IMAGE"
fi

echo "--- Running BF16 inference ---"
python "$SCRIPTS_DIR/run_inference.py" \
    --model-dir "$MODEL_DIR" \
    --image "$IMAGE" \
    --output-dir "$OUTPUT_DIR" \
    --precision bf16

echo ""
echo "--- Running FP16 inference ---"
python "$SCRIPTS_DIR/run_inference.py" \
    --model-dir "$MODEL_DIR" \
    --image "$IMAGE" \
    --output-dir "$OUTPUT_DIR" \
    --precision fp16

echo ""
echo "--- Generating benchmark report ---"
python "$SCRIPTS_DIR/generate_report.py" \
    --output-dir "$OUTPUT_DIR" \
    --report-path "$OUTPUT_DIR/../cosmos_benchmark_results.md"

echo ""
echo "=== Benchmark complete! See cosmos_benchmark_results.md ==="

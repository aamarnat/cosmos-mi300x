#!/bin/bash
FAILED=0
COUNT=0
for f in cosmos_benchmark_results.md cosmos_benchmark_results.json \
          cosmos_output_bf16_5fps.mp4 cosmos_output_bf16_16fps.mp4 \
          cosmos_output_fp16_5fps.mp4 cosmos_output_fp16_16fps.mp4 \
          cosmos_frame_bf16_first.png cosmos_frame_bf16_last.png \
          cosmos_frame_fp16_first.png cosmos_frame_fp16_last.png \
          input_frame.png; do
    COUNT=$((COUNT + 1))
    if [ ! -s "$f" ]; then
        echo "FAIL: $f is missing or empty"
        FAILED=$((FAILED + 1))
    else
        echo "OK: $f ($(du -h "$f" | cut -f1))"
    fi
done
if [ "$FAILED" -ne 0 ]; then
    echo "$FAILED/$COUNT files failed validation."
    exit 1
fi
echo "All $COUNT/$COUNT files validated OK."

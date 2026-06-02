#!/usr/bin/env bash
# commit_artifacts.sh — Orchestrates validation and git commit of all Cosmos benchmark artifacts.
# Each validation step is checked explicitly so the correct abort message is shown on failure.

# ---------------------------------------------------------------------------
# Step 1 — Report validation
# ---------------------------------------------------------------------------
bash validate_report.sh
REPORT_EXIT=$?
if [ $REPORT_EXIT -ne 0 ]; then
    echo 'ABORTING: Report validation failed. Not committing partial/invalid results.'
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 2 — Artifact validation
# ---------------------------------------------------------------------------
bash validate_artifacts.sh
ARTIFACT_EXIT=$?
if [ $ARTIFACT_EXIT -ne 0 ]; then
    echo 'ABORTING: Artifact validation failed. Not committing partial/invalid results.'
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 3 — JSON validation
# ---------------------------------------------------------------------------
bash validate_json.sh
JSON_EXIT=$?
if [ $JSON_EXIT -ne 0 ]; then
    echo 'ABORTING: JSON validation failed. Not committing partial/invalid results.'
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 4 — Stage all artifacts
# ---------------------------------------------------------------------------
git add commit_artifacts.sh validate_report.sh validate_artifacts.sh validate_json.sh \
        Dockerfile.cosmos generate_input_image.py benchmark_cosmos.py run_cosmos.sh \
        input_image.png \
        cosmos_benchmark_results.md cosmos_benchmark_results.json \
        cosmos_output_bf16_5fps.mp4 cosmos_output_bf16_16fps.mp4 \
        cosmos_output_fp16_5fps.mp4 cosmos_output_fp16_16fps.mp4 \
        cosmos_first_frame_bf16.png cosmos_last_frame_bf16.png \
        cosmos_first_frame_fp16.png cosmos_last_frame_fp16.png
ADD_EXIT=$?
if [ $ADD_EXIT -ne 0 ]; then
    echo "ERROR: 'git add' failed with exit code $ADD_EXIT."
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 5 — Commit
# ---------------------------------------------------------------------------
git commit -m 'feat: Cosmos 2.5 Predict 14B ROCm benchmark on AMD MI300X

- BF16 and FP16 inference on single MI300X GPU
- 25 frames, 1280x704 resolution, 35 denoising steps
- Uses HuggingFace Diffusers (ROCm compatible)
- Full timing breakdown and VRAM usage in report
- Generated videos at 5fps and 16fps'
COMMIT_EXIT=$?
if [ $COMMIT_EXIT -ne 0 ]; then
    echo "ERROR: 'git commit' failed with exit code $COMMIT_EXIT."
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 6 — Success
# ---------------------------------------------------------------------------
echo 'ALL VALIDATIONS PASSED. Git commit successful.'
exit 0

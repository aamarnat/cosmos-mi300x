## Cosmos 2.5 Predict 14B on AMD MI300X — Investigation Findings

### Approach Summary
Direct use of the NVIDIA Cosmos repository is NOT feasible on ROCm due to hard dependencies on transformer_engine (no ROCm support), NeMo/Megatron-Core (CUDA-specific), and custom CUDA kernels. Instead, use the HuggingFace Diffusers integration (`CosmosVideoToWorldPipeline`) which provides a pure-PyTorch implementation compatible with ROCm. The diffusers pipeline uses `torch.nn.functional.scaled_dot_product_attention` (SDPA) which has native ROCm support via the Composable Kernel (CK) backend on MI300X (gfx942). Both FP16 and BF16 are natively supported on MI300X CDNA3; BF16 is expected to be slightly faster due to better hardware utilization. The 14B model (~28GB in half precision) fits easily in MI300X's 192GB HBM3.

### Key Technical Decisions
1. **Base image**: `rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0` (verified tag exists), with pip upgrade to PyTorch 2.4+ ROCm for better SDPA support
2. **No flash-attn package needed**: PyTorch SDPA with CK backend provides equivalent performance on MI300X without version compatibility headaches
3. **No transformer_engine/apex/megatron**: Diffusers pipeline avoids all NVIDIA-specific compiled dependencies
4. **Docker GPU flags**: `--device /dev/kfd --device /dev/dri --group-add video` (NOT `--gpus all` which is NVIDIA-specific)
5. **24 frames at dt=0.2**: 4.8 seconds of video, configure via pipeline parameters `num_frames=25` (24 generated + 1 conditioning)
6. **Timing via `torch.cuda.Event`** (works on ROCm/HIP) for GPU timing and `time.perf_counter` for wall-clock

### Files Required (6 files)
1. `Dockerfile.cosmos` — Multi-stage Docker build with ROCm PyTorch + diffusers
2. `inference.py` — Main inference script with timing instrumentation, FP16/BF16 comparison
3. `generate_input.py` — Creates synthetic ball-on-table test image
4. `run.sh` — End-to-end orchestration script (build, run, collect results)
5. `cosmos_benchmark_results.md` — Template/output for benchmark results
6. `ARCHITECT_SPEC.md` — Full specification for team leads

### Critical Gotchas
- First ROCm run triggers MIOpen kernel tuning (10-30 min), must not kill early
- Use `ROCR_VISIBLE_DEVICES=0` not `CUDA_VISIBLE_DEVICES` for single GPU selection
- No `-it` flag in docker run (non-interactive SSH context)
- Model download requires HF token with license acceptance for gated Cosmos model (~28GB download)
- `imageio[ffmpeg]` needed for MP4 encoding
- Set `HSA_FORCE_FINE_GRAIN_PCIE=1` for better CPU-GPU transfer performance
- Must `docker build` before `docker run` (no pre-built image available)

# Cosmos 2.5 Predict 14B on AMD MI300X — Technical Specification

## Summary
Running NVIDIA Cosmos 2.5 Predict 14B (Image2World) on AMD MI300X requires systematic replacement of three NVIDIA-specific dependencies: transformer-engine, flash-attention (CUDA variant), and apex. The model itself (DiT 14B + Video VAE + conditioning) is standard PyTorch and loads fine on ROCm. Total estimated inference time: 2-4 minutes for 24 frames on single MI300X.

## Environment
- **Base Image**: `rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0`
- **PyTorch**: 2.4.0+rocm6.2 (build from nightly if base image version insufficient)
- **ROCm**: 6.2.0 (minimum 6.1 for MI300X gfx942 support)
- **Triton**: 3.0+ with ROCm backend
- **Python**: 3.10
- **GPU Architecture**: gfx942 (MI300X)
- **GPU Memory**: 192 GB HBM3 (model needs ~50-72 GB, well within budget)

## Three Critical Patches Required

### Patch 1: Remove transformer-engine
- Replace `transformer_engine.pytorch.Linear` → `torch.nn.Linear`
- Replace `transformer_engine.pytorch.LayerNormLinear` → `torch.nn.LayerNorm` + `torch.nn.Linear`
- Replace `transformer_engine.pytorch.LayerNormMLP` → `torch.nn.LayerNorm` + MLP block
- Disable FP8 recipe/context managers (no-op wrappers)
- Files affected: `cosmos_predict1/diffusion/module/layers.py`, `cosmos_predict1/diffusion/model/dit_model.py`, and any imports of `transformer_engine`

### Patch 2: Replace FlashAttention with PyTorch SDPA
- Replace `flash_attn.flash_attn_func` → `torch.nn.functional.scaled_dot_product_attention`
- Handle tensor shape differences: FA uses (B,S,H,D), SDPA uses (B,H,S,D) — transpose needed
- Replace `flash_attn.flash_attn_varlen_func` if used → implement with padding masks + SDPA
- Performance impact: ~20-30% slower attention vs native FlashAttention, acceptable
- Files affected: `cosmos_predict1/diffusion/module/attention.py` and related

### Patch 3: Remove apex dependency
- Replace `apex.normalization.FusedLayerNorm` → `torch.nn.LayerNorm`
- Replace `apex.normalization.FusedRMSNorm` → manual RMSNorm implementation
- Remove any apex optimizer references (not needed for inference)
- Files affected: normalization layers throughout the codebase

## Additional Fixes
- Set `PYTORCH_ROCM_ARCH=gfx942` for any JIT compilation
- Patch any `torch.cuda` hardcoded references to be device-agnostic (torch.cuda works on ROCm via HIP)
- Triton kernels in Cosmos (e.g., for RMSNorm, rotary embeddings) should work on ROCm Triton backend — test and fall back to PyTorch if they fail
- Video tokenizer custom CUDA extensions: replace with native PyTorch conv3d + causal padding
- Set `HSA_FORCE_FINE_GRAIN_PCIE=1` for MI300X memory coherence

## Inference Pipeline (run_inference.py)
1. **Model Loading** (timed): Load 14B DiT checkpoint + VAE + conditioning model
2. **Preprocessing** (timed): Load input image, resize to model input resolution, encode through VAE encoder to latent space
3. **Denoising/Generation** (timed): Run diffusion reverse process — 50 denoising steps through 14B DiT, conditioned on image latent
4. **Postprocessing** (timed): Decode latent video through VAE decoder, convert to pixel space, save as MP4
5. Report wall-clock time for each phase and total

## Precision Strategy
- **BF16**: Primary mode. MI300X has 1,307 TFLOPS BF16. Better numerical stability for transformer attention. Expected faster due to no overflow handling needed.
- **FP16**: Secondary mode. Same TFLOPS on MI300X but risk of overflow in LayerNorm/attention logits. Use `torch.autocast('cuda', dtype=torch.float16)`.
- **FP8**: Skip — requires transformer-engine which we removed.

## File Structure
```
Dockerfile.rocm               — Complete reproducible environment
patches/
  remove_transformer_engine.py — TE replacement module
  replace_flash_attn.py        — FA→SDPA replacement module  
  remove_apex.py               — Apex replacement module
  apply_all_patches.py         — Master patcher that modifies Cosmos source
scripts/
  setup_environment.sh         — Clone Cosmos, install deps, apply patches
  generate_test_image.py       — Create 1024x1024 ball-on-table test image
  run_inference.py             — Main inference script with timing breakdown
  benchmark.py                 — Run FP16+BF16, generate results markdown
cosmos_benchmark_results.md    — Output benchmark file (template + filled by benchmark.py)
ARCHITECT_SPEC.md              — This specification document
```

## Docker Build & Run Commands
```bash
# Build
docker build -f Dockerfile.rocm -t cosmos-mi300x .

# Run (single MI300X GPU)
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v $(pwd)/output:/workspace/output \
  -e HIP_VISIBLE_DEVICES=0 \
  -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  cosmos-mi300x \
  python scripts/benchmark.py
```

## Key Risk: Cosmos 2.5 vs 1.0 Differences
- Cosmos 2.5 may not be fully open-sourced yet (as of investigation date). The HuggingFace model `nvidia/Cosmos-Predict2-14B-Video2World` exists but Cosmos 2.5 branding is evolving.
- If 2.5 weights unavailable, fall back to Cosmos 1.0 Predict 14B (`nvidia/Cosmos-1.0-Diffusion-14B-Image2World`) which has the same architecture family.
- Pin to a specific commit of `https://github.com/NVIDIA/Cosmos` repo.

## Expected Results (estimates based on similar DiT models on MI300X)
- Model loading: 30-90s
- Preprocessing: 1-5s
- Denoising (50 steps, 14B): 90-240s
- Postprocessing: 5-15s
- Total BF16: ~2-4 minutes
- Total FP16: ~2-4 minutes (similar, possibly slightly slower due to overflow guard)
- BF16 expected to be 5-15% faster than FP16 due to better SDPA kernel selection on ROCm

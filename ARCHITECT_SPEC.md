## Cosmos 2.5 Predict 14B on AMD MI300X — Technical Specification

### Summary
Running NVIDIA Cosmos 2.5 Predict 14B on AMD Instinct MI300X requires significant adaptation work. The model cannot run out-of-the-box due to hard dependencies on NVIDIA-proprietary libraries (Transformer Engine, Apex, CUDA kernels). The recommended approach is a shim-based strategy: replace NVIDIA-specific modules with pure PyTorch equivalents that run on ROCm/HIP.

### Key Findings

1. **Three critical NVIDIA-only dependencies must be replaced**:
   - `transformer_engine` → Custom PyTorch nn.Module shims (Linear, LayerNorm, TransformerLayer)
   - `apex` → Native PyTorch equivalents (nn.LayerNorm, optim.AdamW)
   - Custom CUDA kernels → PyTorch native ops or Triton ROCm kernels

2. **Flash Attention path**: Use `torch.nn.functional.scaled_dot_product_attention` (PyTorch 2.3+ has ROCm-optimized backends including CK-based flash attention for MI300X). Alternatively, AMD's flash-attn fork works but SDPA is more reliable.

3. **Environment**: ROCm 6.2.3 + PyTorch 2.3.0+rocm6.2 in Docker (rocm/pytorch base image). Target architecture: gfx942 (MI300X).

4. **Memory**: 14B params × 2 bytes (FP16/BF16) = ~28GB. MI300X has 192GB HBM3 — ample headroom for model + activations + video tensors.

5. **Precision**: Both FP16 and BF16 should perform similarly on MI300X (both achieve 1.3 PFLOPS). BF16 is preferred for numerical stability. FP8 is not applicable (Transformer Engine FP8 is Hopper-specific).

6. **Megatron-Core**: Can be bypassed for single-GPU inference by providing a minimal shim that mocks tensor/pipeline parallelism.

7. **Cosmos Tokenizer**: The 3D VAE video tokenizer uses standard conv3d operations that work on ROCm without modification.

8. **All `cuda` device references** in the Cosmos codebase must be changed to use `torch.device` abstraction or explicit HIP mapping.

### Architecture of Solution
- Docker container with ROCm 6.2.3 base
- Python shim package (`cosmos_rocm_shim`) providing drop-in replacements for TE, Apex, Megatron
- Patch files for Cosmos source code (import redirection, device references, kernel fallbacks)
- Inference script with detailed timing instrumentation (model load, preprocess, denoise, postprocess)
- Benchmark script comparing FP16 vs BF16
- Test image generation script (ball on table)

### Expected Performance
- Model loading: 30-60s
- Preprocessing: <1s
- Denoising (50 steps): 45-90s per precision mode
- Postprocessing: 2-5s
- Total end-to-end: 80-150s

### Risks
- Model weights may require NVIDIA developer agreement
- Numerical differences from TE→PyTorch replacement (acceptable for inference)
- Some custom kernels may need case-by-case Triton rewrites
- Flash attention head dimension compatibility (fallback to math backend available)
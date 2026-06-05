## Cosmos 2.5 Predict 14B on AMD MI300X — Investigation Findings

### Executive Summary
Running Cosmos 2.5 Predict 14B on MI300X is FEASIBLE but requires significant adaptation work. It does NOT run out of the box — there are 5 major CUDA-only dependencies that must be replaced with ROCm-compatible alternatives.

### Architecture
- Cosmos 2.5 Predict 14B: Diffusion Transformer (DiT) for image-to-video generation
- Key deps: Transformer Engine, Flash Attention, Apex, Megatron-Core, Cosmos Tokenizer
- ALL have CUDA-only components; NONE support ROCm natively

### Recommended Approach: PyTorch-Native Shim Replacement
Replace CUDA-only libraries with pure PyTorch equivalents that work on ROCm:
1. **Transformer Engine** → Custom shim with nn.LayerNorm + nn.Linear (LayerNormLinear, LayerNormMLP, DotProductAttention)
2. **Flash Attention** → torch.nn.functional.scaled_dot_product_attention (ROCm uses Composable Kernel backend)
3. **Apex** → PyTorch native RMSNorm/LayerNorm, torch.amp for mixed precision
4. **Megatron-Core** → Stub out, extract only needed parallel primitives (single-GPU so most is unnecessary)
5. **Cosmos Tokenizer** → Rewrite CausalConv3d with standard PyTorch Conv3d + manual causal masking

### Weight Loading
- Weights from HuggingFace: nvidia/Cosmos-2.5-Predict-14B (safetensors)
- Requires parameter name remapping from TE format to shim format
- Key mappings: te_layernorm_linear.* → shim layernorm + linear separate params

### Environment
- Base: rocm/pytorch:rocm6.3_ubuntu22.04_py3.10_pytorch_release_2.5.0
- GPU arch: gfx942 (MI300X)
- Must set: PYTORCH_ROCM_ARCH=gfx942, HSA_OVERRIDE_GFX_VERSION=9.4.2
- Memory: 14B FP16 ≈ 28GB params + ~40GB activations = ~70GB total (MI300X has 192GB — ample)

### Precision Modes
- BF16: Predicted faster on MI300X (native CDNA3 matrix core support, no loss scaling needed)
- FP16: Works but may need gradient scaling; slightly slower expected on MI300X
- FP8: NOT feasible without Transformer Engine

### Video Generation Config
- 24 frames, 5fps (4.8s video), dt=0.2
- Resolution: 704×1280 (Cosmos default) or 576×1024 (fallback)
- Denoising steps: 35 (default)
- Input: single image of ball on table

### Expected Timing (estimated)
- Model loading: 30-60s (14B params from disk)
- Preprocessing: 2-5s (image encoding through tokenizer)
- Denoising: 120-300s (35 steps × 24 frames, SDPA instead of Flash Attn adds ~30% overhead)
- Postprocessing: 5-10s (latent decode + video write)
- Total: ~3-6 minutes end-to-end

### Key Risks
1. Weight name mismatch between TE checkpoints and shim modules — need careful mapping
2. SDPA on ROCm may not support all attention mask patterns Cosmos uses — need testing
3. Cosmos Tokenizer's causal convolution has custom CUDA padding logic — must replicate exactly
4. Numerical accuracy of shim replacements vs original TE ops — validate output quality
5. Some Cosmos 2.5 features may use undocumented CUDA extensions

### Alternative Approaches Considered
- HuggingFace Diffusers: Only supports Cosmos 1.0 fully; 2.5 is partial/experimental — not reliable
- Direct HIP porting of TE: Months of work, not practical
- CPU fallback for CUDA ops: Too slow for 14B model inference

### Files to Produce
1. Dockerfile — reproducible ROCm environment
2. shims/ — transformer_engine_shim.py, flash_attn_shim.py, apex_shim.py, tokenizer_shim.py
3. rocm_patches/apply_patches.py — monkey-patches Cosmos imports
4. weight_converter.py — remaps TE checkpoint keys to shim format
5. run_inference.py — end-to-end inference with timing instrumentation
6. cosmos_benchmark_results.md — timing results and system info
7. ARCHITECT_SPEC.md — complete specification for workers
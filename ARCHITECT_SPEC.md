## Cosmos 2.5 Predict 14B on AMD MI300X — Technical Specification

### VERDICT: Feasible but requires significant patching. No out-of-box ROCm support.

### Key Findings:

1. **Three CUDA-only blockers**: transformer_engine, flash_attn, and apex must ALL be replaced with PyTorch-native equivalents via sys.modules shim patching before any Cosmos imports.

2. **Recommended approach**: Module-level monkey-patching strategy:
   - `transformer_engine.pytorch` → Custom shim (nn.Linear, nn.LayerNorm, nn.RMSNorm, SDPA-based attention)
   - `flash_attn` → torch.nn.functional.scaled_dot_product_attention (uses CK flash backend on ROCm 6.2+)
   - `apex` → PyTorch native equivalents
   - FP8 features → Disabled entirely; use BF16/FP16 only

3. **Docker environment**: `rocm/pytorch:rocm6.3_ubuntu24.04_py3.12_pytorch_release_2.6.0` base image with gfx942 (MI300X) support. PyTorch 2.6+ required for best SDPA CK backend support.

4. **Memory**: 14B model in BF16 (~28GB weights + ~30-40GB activations for 24 frames) fits comfortably in MI300X 192GB HBM3.

5. **Precision**: BF16 recommended as primary (MI300X: 1.3 PFLOPS BF16). FP16 as secondary test. FP8 not available without transformer_engine.

6. **Estimated performance**: Model load ~30-60s, denoising 35 steps × ~2-5s/step = ~70-175s, VAE decode ~5-15s. Total ~2-5 minutes for 24 frames.

7. **Critical risks**: 
   - (HIGH) TE may be deeply embedded in checkpoint format — weights may contain FP8 tensors or TE-specific metadata requiring conversion during loading
   - (HIGH) Cosmos 2.5 exact API needs discovery from actual codebase; pipeline interface may differ from documentation
   - (MEDIUM) Video VAE may have custom CUDA kernels needing hipification or PyTorch fallbacks
   - (LOW) Triton kernels in Cosmos should work via AMD's ROCm Triton fork

8. **Rejected approaches**: ONNX/MIGraphX export (too complex for DiT + denoising loop), vLLM (not applicable to diffusion models).

### Implementation Structure:
- `cosmos_rocm/te_shim.py` — transformer_engine replacement module
- `cosmos_rocm/flash_attn_shim.py` — flash attention replacement using SDPA
- `cosmos_rocm/patch_imports.py` — sys.modules monkey-patching (must run before ANY cosmos imports)
- `Dockerfile.rocm` — Reproducible container build
- `benchmark.py` — End-to-end benchmark with timing breakdown (load/preprocess/denoise/postprocess)
- `cosmos_benchmark_results.md` — Output report with system info and timings

### Commands:
```bash
docker build -f Dockerfile.rocm -t cosmos-mi300x .
docker run --device=/dev/kfd --device=/dev/dri --group-add video \
  -v ./models:/workspace/models \
  -v ./output:/workspace/output \
  cosmos-mi300x python benchmark.py
```
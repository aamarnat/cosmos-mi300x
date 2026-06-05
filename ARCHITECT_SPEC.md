# Cosmos 1.0 Image2World — AMD MI300X Port: Architect's Technical Specification

> **Status**: Authoritative reference. All implementation decisions must be consistent
> with this document. When any file in the repository conflicts with this spec, the spec
> takes precedence and the file must be updated accordingly.

---

## Table of Contents

1. [Purpose and Scope](#1-purpose-and-scope)
2. [Three Critical Patches](#2-three-critical-patches)
   - 2.1 [TE Removal Patch](#21-te-removal-patch-transformer-engine--torchnn)
   - 2.2 [FA → SDPA Patch](#22-fa--sdpa-patch-flash-attention--scaled-dot-product-attention)
   - 2.3 [Apex Removal Patch](#23-apex-removal-patch-apex--pure-pytorch-equivalents)
3. [File Structure](#3-file-structure)
4. [Docker Build & Run Reference Commands](#4-docker-build--run-reference-commands)
5. [Expected Performance / Timing Ranges](#5-expected-performance--timing-ranges)
6. [Dependency Versions](#6-dependency-versions)

---

## 1. Purpose and Scope

This specification defines the complete technical design for porting **NVIDIA Cosmos 1.0
Diffusion 14B Image2World** to run natively on **AMD Instinct MI300X** (ROCm 6.2,
gfx942) without any NVIDIA-proprietary runtime dependencies.

The Cosmos model itself — a 14 B-parameter Diffusion Transformer (DiT) plus a Video VAE
and conditioning encoder — is standard PyTorch and loads cleanly on ROCm.  The
incompatibility is entirely in three third-party packages that Cosmos's `requirements.txt`
pulls in:

| Package | Reason incompatible on ROCm |
|---|---|
| `transformer_engine` | NVIDIA-proprietary FP8/fused-attention runtime; no ROCm backend |
| `flash_attn` | CUDA-only kernel library; not available for ROCm/HIP |
| `apex` | NVIDIA fused optimizer/norm kernels; no ROCm build |

The three patches described in Section 2 replace each of these with fully equivalent
pure-PyTorch implementations.  The rest of this document describes the exact code
transformations, the project layout, the Docker environment, the expected timing
envelopes, and every pinned dependency version.

---

## 2. Three Critical Patches

### 2.1 TE Removal Patch: `transformer_engine` → `torch.nn`

**File**: `patches/te_replacement.py`

#### Why TransformerEngine is removed

`transformer_engine` (TE) is an NVIDIA library that provides FP8 training and
inference kernels implemented as CUDA extensions.  There is no ROCm port of TE.
Importing it on an AMD GPU raises `ImportError` before any model code runs.

#### What TE provides (and what replaces it)

| TE symbol | Replacement |
|---|---|
| `transformer_engine.pytorch.Linear` | `torch.nn.Linear` (drop-in subclass) |
| `transformer_engine.pytorch.LayerNormLinear` | `torch.nn.LayerNorm` + `torch.nn.Linear` composed in a single `nn.Module` |
| `transformer_engine.pytorch.LayerNormMLP` | `torch.nn.LayerNorm` + two-layer MLP (`fc1` → activation → `fc2`) |
| `transformer_engine.pytorch.fp8_autocast` | No-op context manager (`__enter__`/`__exit__` do nothing) |
| `transformer_engine.pytorch.get_fp8_recipe` | Always returns `None` |
| `transformer_engine.pytorch.DelayedScaling` | No-op stub (accepts all kwargs, does nothing) |

#### Code changes

All six replacements live in `patches/te_replacement.py`.  The shim is injected
into `sys.modules` under the keys `"transformer_engine"` and
`"transformer_engine.pytorch"` **before** any Cosmos module is imported.  This
means zero edits to Cosmos source files are required:

```python
# Inside scripts/run_inference.py → install_shims()
te_pytorch_mod = types.ModuleType("transformer_engine.pytorch")
te_pytorch_mod.Linear          = Linear          # torch.nn.Linear subclass
te_pytorch_mod.LayerNormLinear = LayerNormLinear # LayerNorm + Linear
te_pytorch_mod.LayerNormMLP    = LayerNormMLP    # LayerNorm + MLP
te_pytorch_mod.fp8_autocast    = fp8_autocast    # no-op context manager
te_pytorch_mod.get_fp8_recipe  = get_fp8_recipe  # returns None
te_pytorch_mod.DelayedScaling  = DelayedScaling  # no-op stub
sys.modules["transformer_engine.pytorch"] = te_pytorch_mod

te_mod = types.ModuleType("transformer_engine")
te_mod.pytorch = te_pytorch_mod
sys.modules["transformer_engine"] = te_mod
```

#### Shape contract

- `Linear(in, out, bias, **te_kwargs)` — extra kwargs silently ignored; inherits
  all `torch.nn.Linear` methods and state-dict keys.
- `LayerNormLinear(in, out, bias, **te_kwargs)` — applies `LayerNorm(in)` then
  `Linear(in, out, bias)`.  Input/output shape: `(..., in)` → `(..., out)`.
- `LayerNormMLP(hidden, ffn_hidden, bias, activation_func, **te_kwargs)` — applies
  `LayerNorm(hidden)` → `Linear(hidden, ffn_hidden)` → `activation_func` (default
  `F.gelu`) → `Linear(ffn_hidden, hidden)`.  Output shape equals input shape.

#### Cosmos files affected

```
cosmos_predict1/diffusion/module/layers.py
cosmos_predict1/diffusion/model/dit_model.py
```
(any file that does `from transformer_engine.pytorch import ...` or
`import transformer_engine`)

---

### 2.2 FA → SDPA Patch: Flash Attention → Scaled Dot-Product Attention

**File**: `patches/replace_flash_attn.py`

#### Why Flash Attention is replaced

`flash_attn` ships pre-compiled CUDA kernels (`flash_attn_2_cuda.cpython-*.so`).
These kernels do not exist for the ROCm HIP runtime.  Importing `flash_attn` on
an AMD GPU raises `ImportError`.

#### Replacement strategy

PyTorch ≥ 2.0 ships `torch.nn.functional.scaled_dot_product_attention` (SDPA),
which selects the best available kernel at runtime — on ROCm this dispatches to
the built-in efficient-attention kernel (comparable performance to FlashAttention
2 for most head dimensions).

#### Tensor layout difference

Flash Attention's public API uses layout `(B, S, H, D)` (batch, sequence, heads,
head-dim).  PyTorch SDPA expects `(B, H, S, D)`.  The shim performs the required
transposes:

```python
# patches/replace_flash_attn.py — flash_attn_func()
q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
k = k.transpose(1, 2)
v = v.transpose(1, 2)

out = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None,
    dropout_p=dropout_p,
    is_causal=causal,
    scale=softmax_scale,   # None → defaults to 1/sqrt(D)
)

return out.transpose(1, 2)  # (B, H, S, D) → (B, S, H, D)
```

#### Modules provided

| Class / function | Replaces |
|---|---|
| `flash_attn_func(q, k, v, dropout_p, softmax_scale, causal)` | `flash_attn.flash_attn_func` |
| `FlashSelfAttention(causal, softmax_scale, attention_dropout)` | `flash_attn.modules.mha.FlashSelfAttention` |
| `FlashCrossAttention(causal, softmax_scale, attention_dropout)` | `flash_attn.modules.mha.FlashCrossAttention` |

`FlashSelfAttention.forward` accepts either a combined `qkv` tensor of shape
`(B, S, 3, H, D)` (split with `.unbind(dim=2)`) or separate `q`, `k`, `v`
tensors.  `FlashCrossAttention.forward` always expects separate `q`, `k`, `v`.

#### sys.modules injection

```python
# Inside scripts/run_inference.py → install_shims()
fa_mod.flash_attn_func             = flash_attn_func
sys.modules["flash_attn"]          = fa_mod

sys.modules["flash_attn.flash_attn_interface"].flash_attn_func = flash_attn_func
sys.modules["flash_attn.modules.mha"].FlashSelfAttention  = FlashSelfAttention
sys.modules["flash_attn.modules.mha"].FlashCrossAttention = FlashCrossAttention
```

#### Performance impact

SDPA on ROCm is approximately 10–30 % slower than a native FlashAttention 2 CUDA
kernel for large sequence lengths.  This is acceptable: the MI300X's 192 GB HBM3
and 1,307 TFLOPS BF16 throughput leaves ample headroom for the 14 B DiT.

#### Cosmos files affected

```
cosmos_predict1/diffusion/module/attention.py
```
(and any file that does `from flash_attn import ...` or
`from flash_attn.modules.mha import ...`)

---

### 2.3 Apex Removal Patch: `apex` → Pure-PyTorch Equivalents

**File**: `patches/remove_apex.py`

#### Why Apex is removed

NVIDIA Apex provides fused CUDA kernels for layer normalization, RMS normalization,
and optimizers.  Building Apex requires CUDA-specific compiler toolchains and
header files that are absent from the ROCm stack.  Importing `apex` on an AMD GPU
raises `ImportError`.

#### What Apex provides (for inference) and what replaces it

| Apex symbol | Replacement | Notes |
|---|---|---|
| `apex.normalization.FusedLayerNorm` | `torch.nn.LayerNorm` (thin subclass) | Interface-identical; fused CUDA kernel simply omitted |
| `apex.normalization.FusedRMSNorm` | Custom pure-PyTorch `FusedRMSNorm(nn.Module)` | RMS norm: `x / sqrt(mean(x²) + ε)` × weight; no mean subtraction |
| `apex.optimizers.*` | Empty module stub | Apex optimizers are not needed for inference |

#### FusedLayerNorm implementation

```python
# patches/remove_apex.py
class FusedLayerNorm(nn.LayerNorm):
    """Pure-PyTorch drop-in for apex.normalization.FusedLayerNorm.
    Signature: FusedLayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
    """
    pass   # inherits everything from nn.LayerNorm
```

#### FusedRMSNorm implementation

```python
# patches/remove_apex.py
class FusedRMSNorm(nn.Module):
    """Pure-PyTorch drop-in for apex.normalization.FusedRMSNorm.
    Signature: FusedRMSNorm(normalized_shape, eps=1e-6, elementwise_affine=True)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x_normed = x / rms
        if self.weight is not None:
            return x_normed * self.weight
        return x_normed
```

Note: unlike `LayerNorm`, `FusedRMSNorm` does **not** subtract the mean before
normalising; it normalises purely by root mean square.  There is no bias term.

#### sys.modules injection

The `install_apex_shim()` function (called before any Cosmos imports) injects
three module entries into `sys.modules`:

```python
# patches/remove_apex.py — install_apex_shim()
sys.modules["apex.normalization"].FusedLayerNorm = FusedLayerNorm
sys.modules["apex.normalization"].FusedRMSNorm   = FusedRMSNorm
sys.modules["apex.optimizers"]                   = types.ModuleType("apex.optimizers")
sys.modules["apex"].normalization                = norm_mod
sys.modules["apex"].optimizers                   = opt_mod
```

`install_apex_shim()` is **idempotent** — calling it more than once is safe.

#### Optimizer note (training vs. inference)

During **training**, Apex's `FusedAdam` / `FusedSGD` would be replaced by
`torch.optim.AdamW` / `torch.optim.SGD`.  This project targets **inference only**,
so `apex.optimizers` is shimmed as an empty module; no optimizer is instantiated.

#### Cosmos files affected

```
cosmos_predict1/diffusion/module/layers.py   (FusedLayerNorm / FusedRMSNorm imports)
```
(any file that does `from apex.normalization import ...` or `import apex`)

---

## 3. File Structure

```
.                                    ← project root / Docker context
├── Dockerfile.rocm                  ← reproducible ROCm build environment
├── docker_run.sh                    ← convenience wrapper: docker run with all
│                                       required flags pre-filled (executable)
├── verify_docker_setup.sh           ← static verification of Dockerfile,
│                                       .dockerignore, and docker_run.sh
├── .dockerignore                    ← excludes output/, __pycache__/, .git, etc.
├── .gitignore
├── README.md
├── ARCHITECT_SPEC.md                ← THIS FILE — authoritative spec
│
├── patches/                         ← ROCm compatibility shim modules
│   ├── te_replacement.py            ← Patch 1: transformer_engine → torch.nn
│   ├── replace_flash_attn.py        ← Patch 2: flash_attn → F.scaled_dot_product_attention
│   └── remove_apex.py               ← Patch 3: apex → FusedLayerNorm/FusedRMSNorm shims
│
├── scripts/
│   ├── run_inference.py             ← main timed inference pipeline (BF16 + FP16)
│   ├── verify_run_inference.py      ← 10-check static analyser for run_inference.py
│   ├── setup_environment.sh         ← clone Cosmos, filter requirements, apply patches
│   └── generate_test_image.py       ← synthesise 1024×1024 ball-on-table test PNG
│
├── tests/
│   └── test_te_replacement.py       ← standalone validation for patches/te_replacement.py
│
└── output/
    └── test_input.png               ← generated test image (1024×1024, RGB)
```

> **Note**: `patches/apply_all_patches.py` (referenced by `setup_environment.sh`)
> is the master patcher that programmatically modifies Cosmos source files when a
> source-level (rather than shim-level) edit is required.  The shim approach used
> by `install_shims()` in `run_inference.py` means this script is not required for
> the primary inference path, but it must exist for the setup script to complete.

---

## 4. Docker Build & Run Reference Commands

### 4.1 Base Image

```
rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0
```

This image provides:
- ROCm 6.2.0 (minimum required for MI300X gfx942 support)
- PyTorch 2.3.0 with ROCm backend
- Python 3.10
- CUDA-compat HIP layer (`torch.cuda.*` calls transparently map to HIP)

### 4.2 Build Command

```bash
docker build -f Dockerfile.rocm -t cosmos-mi300x .
```

The build copies the entire project into `/workspace` inside the image and installs
all pinned Python dependencies (see Section 6).  `transformer_engine`, `flash_attn`,
and `apex` are **not** installed — they are replaced by the shims in `patches/`.

### 4.3 Run Commands

#### Run benchmark (BF16 + FP16, single MI300X GPU)

```bash
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v "$(pwd)/output:/workspace/output" \
  -e HIP_VISIBLE_DEVICES=0 \
  -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  cosmos-mi300x \
  python scripts/benchmark.py
```

#### Run single-precision inference

```bash
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v "$(pwd)/output:/workspace/output" \
  -e HIP_VISIBLE_DEVICES=0 \
  -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  cosmos-mi300x \
  python scripts/run_inference.py \
    --image output/test_input.png \
    --precision bf16 \
    --num-frames 24 \
    --dt 0.2 \
    --cosmos-src /workspace/cosmos_src \
    --checkpoint-dir /workspace/checkpoints
```

### 4.4 Required Runtime Flags

| Flag | Value | Purpose |
|---|---|---|
| `--device=/dev/kfd` | (fixed) | Expose the KFD (Kernel Fusion Driver) device to the container — required for any ROCm GPU access |
| `--device=/dev/dri` | (fixed) | Expose DRI render nodes (GPU render devices) |
| `--group-add video` | (fixed) | Add container user to the `video` group for `/dev/dri` access |
| `--security-opt seccomp=unconfined` | (fixed) | Required for ROCm's `ioctl` calls into the KFD driver |
| `-v $(pwd)/output:/workspace/output` | host path | Bind-mount output directory for generated video files |
| `-e HIP_VISIBLE_DEVICES=0` | `0` (override as needed) | Select the first MI300X; use `0,1` for two-GPU |
| `-e HSA_FORCE_FINE_GRAIN_PCIE=1` | `1` (required) | Enable fine-grain PCIe memory access on MI300X for coherent host–device memory operations |
| `-e PYTORCH_ROCM_ARCH=gfx942` | `gfx942` (MI300X) | Target architecture for Triton JIT compilation and any HIP kernel builds |

### 4.5 Environment Variables Set in Dockerfile (defaults)

These are baked into the image and can be overridden at `docker run` time with `-e`:

```dockerfile
ENV HSA_FORCE_FINE_GRAIN_PCIE=1
ENV PYTORCH_ROCM_ARCH=gfx942
ENV HIP_VISIBLE_DEVICES=0
ENV PYTHONUNBUFFERED=1
```

`PYTHONUNBUFFERED=1` ensures Python log output is flushed immediately, which is
important for streaming logs from long-running inference jobs.

---

## 5. Expected Performance / Timing Ranges

All figures below are for **Cosmos 1.0 Diffusion 14B Image2World**,
**24 output frames**, **50 denoising steps**, on a **single AMD Instinct MI300X**
(192 GB HBM3, 1,307 TFLOPS BF16).

### 5.1 Phase Timing Table

| Phase | Variable | BF16 range | FP16 range |
|---|---|---|---|
| Model Loading | `t_load` | 30 – 90 s | 30 – 90 s |
| Preprocessing | `t_preprocess` | 1 – 5 s | 1 – 5 s |
| Denoising (50 steps) | `t_denoise` | 90 – 240 s | 90 – 240 s |
| Postprocessing | `t_postprocess` | 5 – 15 s | 5 – 15 s |
| **Total** | `t_total` | **~2 – 4 min** | **~2 – 4 min** |

### 5.2 Precision Comparison

- **BF16 (primary)**: Expected to be **5–15 % faster** than FP16 on ROCm due to
  better SDPA kernel selection — the BF16 SDPA path avoids the overflow-guard
  logic that FP16 requires in attention logit softmax.
- **FP16 (secondary)**: Risk of overflow in `LayerNorm` and attention logits at
  very large sequence lengths; `torch.autocast('cuda', dtype=torch.float16)` is
  used to manage this automatically.
- **FP8**: Not supported — `transformer_engine` has been removed and the no-op
  `fp8_autocast` context manager does nothing.

### 5.3 Validation Criteria (CI / Manual)

A run is considered **successful** if ALL of the following hold:

1. `t_load` ≤ 120 s (model loads without OOM; 192 GB HBM3 easily fits ~50–72 GB model).
2. `t_preprocess` ≤ 10 s (image I/O + VAE encode is CPU/IO bound).
3. `t_denoise` ≤ 300 s (50-step DiT denoising within 5 minutes).
4. `t_postprocess` ≤ 30 s (VAE decode + MP4 encode).
5. `t_total` ≤ 450 s (7.5 minutes end-to-end; failure indicates a hung kernel or
   GPU memory issue).
6. Output MP4 file `output/cosmos_output_{precision}.mp4` exists and is **non-zero
   bytes**.
7. No uncaught Python exception (exit code 0).

### 5.4 Memory Budget

| Component | Estimated VRAM |
|---|---|
| DiT 14B weights (BF16) | ~28 GB |
| Video VAE weights | ~4 GB |
| Conditioning encoder | ~2 GB |
| Activations / KV-cache (50 steps, 24 frames) | ~16 – 38 GB |
| **Total** | **~50 – 72 GB** |

The MI300X's 192 GB HBM3 provides a comfortable margin — no model sharding or
CPU offloading is required.

---

## 6. Dependency Versions

### 6.1 Base Image

```
rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0
```

### 6.2 Python Runtime (from base image)

| Component | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.3.0+rocm6.2 |
| ROCm | 6.2.0 |
| GPU target architecture | gfx942 (MI300X) |

### 6.3 Pinned pip Dependencies (installed in Dockerfile.rocm)

All packages use strict `==` pinning — no floating specifiers (`>=`, `~=`, `>`).

| Package | Pinned version |
|---|---|
| `torchvision` | 0.18.0 |
| `triton` | 3.0.0 |
| `einops` | 0.8.0 |
| `timm` | 1.0.3 |
| `transformers` | 4.44.2 |
| `accelerate` | 0.33.0 |
| `safetensors` | 0.4.4 |
| `opencv-python-headless` | 4.10.0.84 |
| `Pillow` | 10.4.0 |
| `imageio` | 2.35.1 |
| `imageio-ffmpeg` | 0.5.1 |
| `huggingface_hub` | 0.24.6 |
| `tokenizers` | 0.19.1 |
| `decord` | 0.6.0 |
| `numpy` | 1.26.4 |
| `scipy` | 1.14.1 |
| `tqdm` | 4.66.5 |
| `omegaconf` | 2.3.0 |
| `hydra-core` | 1.3.2 |
| `av` | 12.3.0 |

### 6.4 Explicitly Excluded Packages (CUDA-only, replaced by shims)

| Package | Why excluded | Replacement |
|---|---|---|
| `transformer_engine` | NVIDIA FP8 kernels, no ROCm port | `patches/te_replacement.py` |
| `flash_attn` | CUDA-only FlashAttention kernels | `patches/replace_flash_attn.py` (→ `F.scaled_dot_product_attention`) |
| `apex` | NVIDIA fused CUDA norms/optimizers | `patches/remove_apex.py` (→ `nn.LayerNorm`, manual `FusedRMSNorm`) |

### 6.5 Cosmos Source Pin

| Item | Value |
|---|---|
| Repository | `https://github.com/NVIDIA/Cosmos` |
| Pinned commit SHA | `aec264da48b53cac7b88e53e7703a5ad3e05a1e7` |
| Model ID (HuggingFace Hub) | `nvidia/Cosmos-1.0-Diffusion-14B-Image2World` |
| Install mode | Editable (`pip install --no-deps -e`) — `--no-deps` prevents pip from re-pulling excluded packages |

### 6.6 System Packages (installed via apt in Dockerfile.rocm)

| Package | Purpose |
|---|---|
| `git` | Cloning Cosmos repository in `setup_environment.sh` |
| `ffmpeg` | MP4 encoding fallback for `imageio-ffmpeg` |
| `libsm6` | OpenCV headless runtime dependency |
| `libxext6` | OpenCV headless runtime dependency |
| `wget` | Checkpoint download utilities |
| `curl` | Checkpoint download utilities |

---

*End of Architect's Technical Specification.*

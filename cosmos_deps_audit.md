# NVIDIA Cosmos 2.5 — Dependency Audit for ROCm Compatibility

> **Source:** https://github.com/NVIDIA/Cosmos (branch `archived-ces2025`, tag `Announcement-CES2026`)
> **Audited files:** `requirements.txt`, `pyproject.toml`, `cosmos1/models/tokenizer/nemo/requirements.txt`, `Dockerfile`
> **Purpose:** Reference for subsequent ROCm-porting subtasks. Identifies CUDA-only packages, ROCm alternatives, and where stubs/skips are needed.

---

## 1. Core Python Dependencies (`requirements.txt`)

| Package | Typical Pin | CUDA-Only? | ROCm Alternative | Stub/Skip Needed? |
|---|---|---|---|---|
| `av` | unpinned | No | — same package | No |
| `better-profanity` | unpinned | No | — same package | No |
| `einops` | `==0.7.0` | No | — same package | No |
| `einx` | `==0.1.3` | No | — same package | No |
| `huggingface-hub` | `>=0.26.2` | No | — same package | No |
| `hydra-core` | unpinned | No | — same package | No |
| `imageio[ffmpeg]` | unpinned | No | — same package | No |
| `iopath` | unpinned | No | — same package | No |
| `loguru` | unpinned | No | — same package | No |
| `mediapy` | unpinned | No | — same package | No |
| `nltk` | unpinned | No | — same package | No |
| `peft` | unpinned | No | — same package | No |
| `pillow` | unpinned | No | — same package | No |
| `pytorch_retinaface` | git pin | No | — same package | No |
| `sentencepiece` | unpinned | No | — same package | No |
| `termcolor` | unpinned | No | — same package | No |
| `transformers` | `==4.48.0` | No | — same package | No |

---

## 2. NeMo / Post-Training Sub-dependencies (`cosmos1/models/tokenizer/nemo/requirements.txt`)

| Package | Typical Pin | CUDA-Only? | ROCm Alternative | Stub/Skip Needed? |
|---|---|---|---|---|
| `megatron-energon` | `==4.0.0` | No (data lib) | — same package | No |
| `pyav` | unpinned | No | — same package | No |
| `NeMo-Run` | git HEAD | No (orchestration) | — same package | No |
| `moviepy` | `==1.0.3` | No | — same package | No |
| `imageio` | unpinned | No | — same package | No |

---

## 3. Implicit / Runtime-Pulled CUDA-Only Packages

These are **not listed** in `requirements.txt` but are pulled in transitively or are hard runtime requirements identified from source code and the base Docker image.

| Package | Typical Version | CUDA-Only? | ROCm Alternative | Stub/Skip Needed? |
|---|---|---|---|---|
| `torch` / `torchvision` | `>=2.5` (via `nvcr.io/nvidia/pytorch:24.10-py3` base image) | **Yes** (CUDA build) | `torch` built for ROCm (`rocm6.x` wheel from pytorch.org) | **Yes** — install ROCm wheel |
| `flash-attn` | `>=2.6` (used by NeMo/Megatron attention backend `AttnBackend.flash`) | **Yes** | `flash-attn-rocm` (ROCm fork) or `aotriton`-backed FA via ROCm PyTorch; AMD ships patches via [ROCm/flash-attention](https://github.com/ROCm/flash-attention) | **Yes** — install ROCm fork or fall back to `F.scaled_dot_product_attention` |
| `apex` | NVIDIA fork (`>=0.1`) (used by Megatron-LM optimizers & fused kernels) | **Yes** | No direct drop-in; [ROCm/apex](https://github.com/ROCm/apex) is a community fork with partial support | **Yes** — install ROCm/apex or stub fused-optimizer path |
| `transformer-engine` | `>=1.7` (used by NeMo for FP8 / fused attention layers) | **Yes** (CUDA + cuDNN) | No complete ROCm equivalent; AMD has a partial port but FP8 requires CDNA3+ (MI300) with ROCm 6.2+ | **Yes** — stub/skip FP8 layers; use BF16 fallback |
| `xformers` | `>=0.0.27` (used by some diffusion attention paths) | **Yes** | [facebookresearch/xformers](https://github.com/facebookresearch/xformers) has experimental ROCm support; or replace with `F.scaled_dot_product_attention` | **Yes** — conditional import with SDPA fallback |
| `triton` | `>=2.3` (used via `torch._inductor.config.triton.*` and NeMo kernels) | **Partial** (triton-lang supports ROCm via HIP backend as of v2.2+) | `triton` from ROCm-patched PyTorch pip wheels (ships matching `triton-rocm`) | **Partial** — standard `triton` package may work; validate kernel compilation |
| `megatron-core` | `>=0.9` (imported directly: `megatron.core.*`) | **Yes** (expects CUDA apex, TE, FA) | [ROCm/Megatron-LM](https://github.com/ROCm/Megatron-LM) fork; or upstream with ROCm-safe flags | **Yes** — use ROCm fork or disable fused kernels via env flags |
| `nemo` (NeMo Framework) | `>=2.0` | **Yes** (depends on apex, TE, FA) | No official ROCm NeMo release; community effort exists | **Yes** — NeMo post-training path requires stub or skip on ROCm |
| `safetensors` | `>=0.4` | No | — same package | No |
| `torchvision` | matches `torch` | **Yes** (CUDA build) | ROCm wheel from pytorch.org (same version, `+rocm` suffix) | **Yes** — install ROCm wheel |

---

## 4. System / Infrastructure Dependencies

| Component | CUDA-Only? | ROCm Alternative | Notes |
|---|---|---|---|
| Base image `nvcr.io/nvidia/pytorch:24.10-py3` | **Yes** | `rocm/pytorch` Docker image (AMD DockerHub) | Replace base image for ROCm builds |
| `ffmpeg` (system) | No | — same | Available in standard repos |
| CUDA Toolkit `>=12.1` | **Yes** | ROCm `>=6.0` + HIP | Required for GPU acceleration |

---

## 5. Summary: CUDA-Only Packages Requiring Action

| Package | Action for ROCm |
|---|---|
| `torch` / `torchvision` | Install `+rocm` wheels from pytorch.org |
| `flash-attn` | Install `ROCm/flash-attention` fork, or use `F.scaled_dot_product_attention` fallback |
| `apex` | Install `ROCm/apex` fork; stub fused optimizer if unavailable |
| `transformer-engine` | Skip FP8; use BF16; stub TE imports |
| `xformers` | Use `F.scaled_dot_product_attention` fallback; skip if absent |
| `triton` | Use `triton-rocm` from ROCm PyTorch wheel extras |
| `megatron-core` | Use ROCm/Megatron-LM fork or set `--no-use-fused-kernels` |
| `nemo` | Post-training path: stub or skip entire NeMo dependency tree on ROCm |

---

## 6. Packages Safe on ROCm (No Changes Needed)

`av`, `better-profanity`, `einops`, `einx`, `huggingface-hub`, `hydra-core`, `imageio`, `iopath`, `loguru`, `mediapy`, `megatron-energon`, `moviepy`, `nltk`, `peft`, `pillow`, `pytorch_retinaface`, `safetensors`, `sentencepiece`, `termcolor`, `transformers`, `NeMo-Run`

---

*Last updated: 2026-05-27. Re-audit when NVIDIA Cosmos publishes a 2.5-tagged release with updated dependency pins.*

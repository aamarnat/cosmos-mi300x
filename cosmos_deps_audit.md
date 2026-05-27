# NVIDIA Cosmos — Dependency Audit for ROCm Compatibility

> **Source:** <https://github.com/NVIDIA/Cosmos> (branch `archived-ces2025`)
> **Audited files:** `requirements.txt`, `pyproject.toml`, `cosmos1/models/tokenizer/nemo/requirements.txt`, `Dockerfile`
> **Purpose:** Reference for subsequent ROCm-porting subtasks.  Identifies CUDA-only packages, ROCm alternatives, and where stubs/skips are needed.

---

## 1. Core Python Dependencies (`requirements.txt`)

These are explicitly listed in the repo's `requirements.txt` (also pulled via `pyproject.toml`'s dynamic dependencies).

| Package | Version Pin | CUDA-Only? | ROCm Alternative | Stub/Skip? |
|---|---|---|---|---|
| `av` | unpinned | No | same package | No |
| `better-profanity` | unpinned | No | same package | No |
| `einops` | `==0.7.0` | No | same package | No |
| `einx` | `==0.1.3` | No | same package | No |
| `huggingface-hub` | `>=0.26.2` | No | same package | No |
| `hydra-core` | unpinned | No | same package | No |
| `imageio[ffmpeg]` | unpinned | No | same package | No |
| `iopath` | unpinned | No | same package | No |
| `loguru` | unpinned | No | same package | No |
| `mediapy` | unpinned | No | same package | No |
| `nltk` | unpinned | No | same package | No |
| `peft` | unpinned | No | same package | No |
| `pillow` | unpinned | No | same package | No |
| `pytorch_retinaface` | git `@b843f45` | No | same package | No |
| `sentencepiece` | unpinned | No | same package | No |
| `termcolor` | unpinned | No | same package | No |
| `transformers` | `==4.48.0` | No | same package | No |

---

## 2. NeMo / Post-Training Sub-dependencies

From `cosmos1/models/tokenizer/nemo/requirements.txt` (shell `pip install` commands).

| Package | Version Pin | CUDA-Only? | ROCm Alternative | Stub/Skip? |
|---|---|---|---|---|
| `megatron-energon` | `==4.0.0` | No (data lib) | same package | No |
| `pyav` | unpinned | No | same package | No |
| `NeMo-Run` | git HEAD | No (orchestration) | same package | No |
| `moviepy` | `==1.0.3` | No | same package | No |
| `imageio` | unpinned | No | same package | No |

---

## 3. Implicit / Runtime CUDA-Only Packages

Not in `requirements.txt` but are hard runtime deps from source imports and the Docker base image (`nvcr.io/nvidia/pytorch:24.10-py3`).

| Package | Source Evidence | CUDA-Only? | ROCm Alternative | Stub/Skip? |
|---|---|---|---|---|
| **`torch` / `torchvision`** | Base Docker image; used everywhere | **Yes** (CUDA build) | `torch` + `torchvision` `+rocm6.x` wheels from pytorch.org | **Yes** — install ROCm wheels |
| **`transformer-engine`** | Directly imported: `cosmos1/models/diffusion/module/attention.py` (`import transformer_engine as te`) | **Yes** (CUDA + cuDNN; FP8) | No complete ROCm port; AMD has partial FP8 on CDNA3+ (MI300) w/ ROCm ≥6.2 | **Yes** — stub TE imports; use BF16 `F.scaled_dot_product_attention` fallback |
| **`flash-attn`** | Indirect via `megatron-core` `AttnBackend.flash` (see `cosmos1/models/autoregressive/nemo/cosmos.py`) | **Yes** | [ROCm/flash-attention](https://github.com/ROCm/flash-attention) fork; or `aotriton`-backed FA shipped with ROCm PyTorch | **Yes** — install ROCm fork or fall back to `F.scaled_dot_product_attention` |
| **`apex`** | Indirect via NeMo / Megatron-LM (fused optimizers, fused layer-norm) | **Yes** | [ROCm/apex](https://github.com/ROCm/apex) community fork (partial) | **Yes** — install ROCm/apex or stub fused-optimizer paths |
| **`megatron-core`** | Directly imported: `megatron.core.tensor_parallel`, `megatron.core.transformer.enums` | **Yes** (expects apex, TE, FA) | [ROCm/Megatron-LM](https://github.com/ROCm/Megatron-LM) fork; or upstream with `--no-persist-layer-norm`, `--no-async-tensor-model-parallel-allreduce` | **Yes** — use ROCm fork or disable fused kernels via env flags |
| **`nemo`** (NeMo Framework) | Directly imported: `nemo.lightning`, `nemo.collections.diffusion` | **Yes** (depends on apex, TE, FA) | No official ROCm NeMo; community forks exist | **Yes** — NeMo path requires stub/skip on ROCm |
| **`triton`** | Indirect via `torch.compile` / `torch._inductor` and Megatron kernels | **Partial** (HIP backend since v2.2+) | `triton` from ROCm PyTorch pip wheels (ships matching `triton-rocm`) | **Partial** — validate kernel compilation on MI300X |
| **`safetensors`** | Directly imported: `safetensors.torch.load_file` in model loading | No | same package | No |

> **Note:** `xformers` is **not** imported anywhere in the Cosmos source tree.
> The autoregressive path uses a custom `scaled_dot_product_attention` wrapper
> (`cosmos1/models/autoregressive/modules/attention.py`) backed by PyTorch's
> native `F.scaled_dot_product_attention`, which works on ROCm.

---

## 4. System / Infrastructure Dependencies

| Component | CUDA-Only? | ROCm Alternative | Notes |
|---|---|---|---|
| Docker base `nvcr.io/nvidia/pytorch:24.10-py3` | **Yes** | `rocm/pytorch` image (AMD DockerHub) or custom build | Replace entire base image |
| `ffmpeg` (system, via `apt`) | No | same | Standard repos |
| CUDA Toolkit `>=12.1` | **Yes** | ROCm `>=6.0` + HIP runtime | GPU acceleration runtime |

---

## 5. Summary: CUDA-Only Packages Requiring Action

| Package | Action for ROCm |
|---|---|
| `torch` / `torchvision` | Install `+rocm` wheels from pytorch.org |
| `transformer-engine` | Stub imports; replace `DotProductAttention` with `F.scaled_dot_product_attention`; use BF16 |
| `flash-attn` | Install ROCm/flash-attention fork, or use SDPA fallback |
| `apex` | Install ROCm/apex fork; stub fused optimizers if unavailable |
| `megatron-core` | Use ROCm/Megatron-LM fork or disable fused kernels via env flags |
| `nemo` | Stub or skip entire NeMo dependency tree on ROCm |
| `triton` | Use `triton-rocm` from ROCm PyTorch; validate kernel compilation |

---

## 6. Packages Safe on ROCm (No Changes Needed)

`av`, `better-profanity`, `einops`, `einx`, `huggingface-hub`, `hydra-core`,
`imageio`, `iopath`, `loguru`, `mediapy`, `megatron-energon`, `moviepy`,
`nltk`, `peft`, `pillow`, `pytorch_retinaface`, `pyav`, `safetensors`,
`sentencepiece`, `termcolor`, `transformers`, `NeMo-Run`

---

*Last updated: 2026-05-27. Re-audit when nvidia-cosmos org publishes updated dependency pins.*

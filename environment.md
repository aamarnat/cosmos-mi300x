# Environment Variables

This document describes every environment variable used in the Cosmos 2.5 MI300X
container setup.  It covers variables baked into the image via `Dockerfile`,
variables injected at runtime by `docker_run.sh`, and variables that must be
provided by the user on the host before launching the container.

---

## Variable Reference

| Variable | Default Value | Set In | Purpose |
|---|---|---|---|
| `HIP_VISIBLE_DEVICES` | `0` | Dockerfile · docker_run.sh | Restricts execution to GPU 0 (single MI300X for benchmark). Override at runtime for multi-GPU (e.g. `HIP_VISIBLE_DEVICES=0,1,2,3`). |
| `PYTORCH_ROCM_ARCH` | `gfx942` | Dockerfile · docker_run.sh | Ensures PyTorch JIT/compilation targets MI300X architecture. Must match the physical GPU's GCN ISA. |
| `TOKENIZERS_PARALLELISM` | `false` | Dockerfile · docker_run.sh | Suppresses HuggingFace tokenizer fork safety warning. Setting to `false` silences the warning without affecting throughput. |
| `PYTHONUNBUFFERED` | `1` | Dockerfile | Forces unbuffered Python stdout/stderr for real-time log output. Ensures log lines appear immediately in `docker logs -f` and CI pipelines. |
| `HF_HOME` | `/root/.cache/huggingface` | Dockerfile | HuggingFace model/dataset cache root. Volume-mounted at runtime from host so that downloaded weights persist across container restarts. |
| `TRANSFORMERS_CACHE` | `/root/.cache/huggingface/transformers` | Dockerfile | Legacy transformers cache path for backward compatibility. Points to a subdirectory of `HF_HOME` and is covered by the same volume mount. |
| `HF_TOKEN` | _(none — user must provide)_ | docker_run.sh (user-provided) | HuggingFace access token for downloading gated models (e.g., Cosmos 2.5). Passed at runtime via `docker_run.sh`. User must set in host environment. |
| `COSMOS_IMAGE` | `cosmos-rocm:latest` | docker_run.sh · Makefile (user-provided) | Override Docker image name in `docker_run.sh` and `Makefile`. Set on the host to switch between image tags or local builds without editing scripts. |
| `HSA_OVERRIDE_GFX_VERSION` | _(not set)_ | — | **Do not set.** See the [Notes](#notes) section below. |

---

## User-Provided Variables

The following variables have no hard-coded default in the project and must be
supplied by the operator before calling `docker_run.sh`:

| Variable | When Required |
|---|---|
| `HF_TOKEN` | Any time a gated or private HuggingFace model is downloaded (e.g. Cosmos 2.5 Predict 14B). |
| `COSMOS_IMAGE` | When using a non-default image tag or a locally built image. |
| `HIP_VISIBLE_DEVICES` | When you want to restrict or expand GPU visibility beyond the default single-GPU setting. |

Export them in your shell session before running the script:

```bash
# Required for gated model access
export HF_TOKEN="hf_YourTokenHere"

# Optional overrides
export COSMOS_IMAGE="cosmos-rocm:dev"
export HIP_VISIBLE_DEVICES="0,1,2,3"

./docker_run.sh
```

Alternatively, pass them inline for a one-off run:

```bash
HF_TOKEN="hf_YourTokenHere" HIP_VISIBLE_DEVICES=2 ./docker_run.sh
```

---

## Notes

### `HSA_OVERRIDE_GFX_VERSION` — intentionally not set

`HSA_OVERRIDE_GFX_VERSION` is a ROCm compatibility shim that forces the HSA
runtime to present a different GFX version string to software that would otherwise
refuse to run on an unrecognised GPU.  It is commonly needed for newer AMD GPUs
that pre-date a given ROCm release's device table.

**This variable is explicitly not set anywhere in this project.**  The MI300X
(`gfx942`) is natively recognised by ROCm 7.2.4 — the version used as our base
image (`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`).
Setting `HSA_OVERRIDE_GFX_VERSION` when the real architecture is already known
would override correct hardware detection with a potentially wrong value, which
can cause silent correctness errors or degraded performance.

This decision was validated during live testing on the 8×MI300X system (T002) and
is recorded in both `Dockerfile` and `docker_run.sh` as an explicit comment:

```
# NOTE (T002): HSA_OVERRIDE_GFX_VERSION is intentionally NOT set —
#              MI300X gfx942 is natively supported
```

If you are porting this setup to a different AMD GPU that is *not* natively
supported by the ROCm version in use, consult AMD's ROCm compatibility matrix
before considering whether to set this variable.  Do not set it for MI300X.

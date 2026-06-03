# Environment Variables

This document describes every environment variable used in the Cosmos 2.5 MI300X
container setup. It covers variables baked into the image via `Dockerfile`, variables
injected at runtime by `docker_run.sh`, and variables that must be provided by the
user on the host before launching the container.

---

## Variable Reference

| Variable | Default Value | Set In | Purpose |
|---|---|---|---|
| `HIP_VISIBLE_DEVICES` | `0` (Dockerfile) / `0,1,2,3,4,5,6,7` (docker_run.sh) | Dockerfile · docker_run.sh | Restricts ROCm GPU visibility to the specified device indices. The Dockerfile default (`0`) pins the image to a single MI300X for benchmark reproducibility. `docker_run.sh` widens this to all eight GPUs by default and forwards the caller's override if `HIP_VISIBLE_DEVICES` is already set in the host environment. |
| `PYTORCH_ROCM_ARCH` | `gfx942` | Dockerfile · docker_run.sh | Tells PyTorch's JIT compiler and any ROCm kernel compilation to target the MI300X ISA (`gfx942`). Must match the physical GPU's GCN architecture so that compiled kernels are valid. |
| `TOKENIZERS_PARALLELISM` | `false` | Dockerfile · docker_run.sh | Suppresses the HuggingFace tokenizers fork-safety warning that fires when a forked child process inherits a parallelised tokenizer. Setting this to `false` silences the warning without affecting throughput. |
| `PYTHONUNBUFFERED` | `1` | Dockerfile | Forces Python's `stdout` and `stderr` streams into unbuffered mode. Ensures that log lines appear in real time when the container is run with `docker logs -f` or in CI pipelines, rather than being held in an internal buffer. |
| `HF_HOME` | `/root/.cache/huggingface` | Dockerfile | Root cache directory for all HuggingFace assets (models, datasets, tokenizers). At runtime `docker_run.sh` bind-mounts the host path `$HF_HOME` (defaulting to `~/.cache/huggingface`) onto this container path so that downloaded weights persist across container restarts. |
| `TRANSFORMERS_CACHE` | `/root/.cache/huggingface/transformers` | Dockerfile | Legacy cache path recognised by older versions of the `transformers` library. Kept for backward compatibility with any script that reads this variable directly. Points to a subdirectory of `HF_HOME` and is covered by the same volume mount. |
| `HF_TOKEN` | _(empty — user must provide)_ | docker_run.sh (user-provided on host) | HuggingFace access token required to download gated model weights (e.g., Cosmos 2.5 Predict 14B). `docker_run.sh` forwards `$HF_TOKEN` from the host environment into the container via `-e HF_TOKEN`. **The user must export this variable on the host before calling `docker_run.sh`**; it is never hard-coded in any project file. If the variable is absent and the model requires authentication, the HuggingFace download will fail with a 401 error. |
| `COSMOS_IMAGE` | `cosmos-rocm:7.2.4-20260603` | docker_run.sh (user-provided on host) | Selects the Docker image that `docker_run.sh` will run. Override this on the host to switch between image tags or a local build without editing the script. |
| `HSA_OVERRIDE_GFX_VERSION` | _(not set — see Notes)_ | — | **Do not set.** See the [Notes](#notes) section below. |

---

## Notes

### `HSA_OVERRIDE_GFX_VERSION` — intentionally absent

`HSA_OVERRIDE_GFX_VERSION` is a compatibility shim that forces the HSA runtime to
present a different GFX version string to software that would otherwise refuse to
run on an unrecognised GPU. It is commonly needed for newer AMD GPUs that pre-date
a given ROCm release's device table.

**This variable is intentionally not set anywhere in this project.** The MI300X
(`gfx942`) is natively recognised by ROCm 7.2.4 — the version used as the base
image (`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`). Setting
`HSA_OVERRIDE_GFX_VERSION` when the real architecture is already known would
override correct hardware detection with a potentially wrong value, which can cause
silent correctness errors or degraded performance.

This decision was validated during live testing on the 8×MI300X system (T002) and
is recorded in both `Dockerfile` and `docker_run.sh` as an explicit comment:

```
# NOTE (T002): HSA_OVERRIDE_GFX_VERSION is intentionally NOT set —
#              MI300X gfx942 is natively supported
```

If you are porting this setup to a different AMD GPU that is *not* natively
supported by the ROCm version in use, consult AMD's ROCm compatibility matrix
before considering whether to set this variable.

---

## How to Set User-Provided Variables

The following variables have no hard-coded value in any project file and must be
supplied by the operator before calling `docker_run.sh`:

| Variable | When required |
|---|---|
| `HF_TOKEN` | Any time a gated/private HuggingFace model is downloaded |
| `COSMOS_IMAGE` | When using a non-default image tag or a locally built image |
| `HIP_VISIBLE_DEVICES` | When you want to restrict or expand GPU visibility at runtime |
| `HF_HOME` | When the HuggingFace cache lives somewhere other than `~/.cache/huggingface` |

Export them in your shell session before running the script:

```bash
# Required for gated model access
export HF_TOKEN=hf_YourTokenHere

# Optional overrides
export COSMOS_IMAGE=cosmos-rocm:dev
export HIP_VISIBLE_DEVICES=0
export HF_HOME=/data/hf_cache

./docker_run.sh
```

Alternatively, pass them inline for a one-off run:

```bash
HF_TOKEN=hf_YourTokenHere HIP_VISIBLE_DEVICES=2 ./docker_run.sh
```

---

## Runtime Override Examples

```bash
# Run on a single GPU (GPU 0 — matches Dockerfile default)
HIP_VISIBLE_DEVICES=0 ./docker_run.sh

# Run on a specific single GPU (GPU 2)
HIP_VISIBLE_DEVICES=2 ./docker_run.sh

# Run across GPUs 0–3
HIP_VISIBLE_DEVICES=0,1,2,3 ./docker_run.sh

# Use a locally built image
COSMOS_IMAGE=cosmos-rocm:dev ./docker_run.sh

# Provide a HuggingFace token for gated model download
export HF_TOKEN=hf_YourTokenHere
./docker_run.sh

# Use a custom HuggingFace cache directory
HF_HOME=/data/hf_cache ./docker_run.sh
```

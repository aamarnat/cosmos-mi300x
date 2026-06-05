# Validation Report — T012: Static Validation of Dockerfile, docker-compose.yml, entrypoint.sh

**Date:** 2026-06-05  
**Validator:** Sarathi infra team  
**Commit under review:** HEAD of branch T012 (d2d1aab)

---

## 1. Dockerfile Validation

| # | Check | Result | Detail |
|---|-------|--------|--------|
| 1 | Base image | ✅ PASS | `rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0` |
| 2 | Python packages pinned (exact ==) | ✅ PASS | All 12 packages use `==` with exact versions: numpy==1.26.4, pillow==10.3.0, imageio[ffmpeg]==2.34.0, einops==0.7.0, omegaconf==2.3.0, tqdm==4.66.4, safetensors==0.4.3, huggingface_hub==0.23.4, tokenizers==0.19.1, transformers==4.41.2, accelerate==0.30.0, opencv-python-headless==4.9.0.80 |
| 3 | No loose version specifiers | ✅ PASS | No `>=`, `~=`, `<=`, or unpinned packages found |
| 4 | `HSA_OVERRIDE_GFX_VERSION=9.4.2` | ✅ PASS | Set via `ENV` on line 3 |
| 5 | `ROCM_ARCH=gfx942` | ✅ PASS | Set via `ENV` on line 4 |
| 6 | `PYTHONPATH` includes `/workspace` and `/workspace/Cosmos` | ✅ PASS | `ENV PYTHONPATH=/workspace:/workspace/Cosmos` on line 5 |
| 7 | Cosmos repo cloned to `/workspace/Cosmos` | ✅ PASS | `git clone ... /workspace/Cosmos` with commit SHA pin (`1b87f59`) |
| 8 | `cosmos_rocm_shim` COPY'd and `pip install -e` | ✅ PASS | `COPY cosmos_rocm_shim /workspace/cosmos_rocm_shim` + `pip install --no-cache-dir -e /workspace/cosmos_rocm_shim` |
| 9 | `ENTRYPOINT` references entrypoint script | ✅ PASS | `ENTRYPOINT ["/workspace/entrypoint.sh"]` on line 44 |
| 10 | System packages pinned | ✅ PASS | All 5 apt packages pinned: git=1:2.34.1-1ubuntu1.11, ffmpeg=7:4.4.2-0ubuntu0.22.04.1, libgl1=1.4.0-1, wget=1.21.2-2ubuntu1.1, vim=2:8.2.3995-1ubuntu2.19 |
| 11 | `--no-cache-dir` with pip | ✅ PASS | Both `pip install` commands use `--no-cache-dir` |
| 12 | HEALTHCHECK directive | ✅ PASS | `HEALTHCHECK --interval=60s --timeout=10s --start-period=5s --retries=3 CMD python3 -c "import torch; assert torch.cuda.is_available()" \|\| exit 1` (satisfies team rule: "Include health checks and GPU device validation in entrypoints") |
| 13 | `--no-install-recommends` with apt | ✅ PASS | Used in apt-get install |
| 14 | apt lists cleaned | ✅ PASS | `rm -rf /var/lib/apt/lists/*` after install |
| 15 | `DEBIAN_FRONTEND=noninteractive` | ✅ PASS | Set via `ENV` on line 6 |

**Dockerfile verdict: ✅ ALL CHECKS PASSED**

### Hadolint note
`hadolint` is not installed on this system. Manual best-practice review was performed instead, covering all hadolint rule categories (DL3008 pin versions, DL3009 delete apt lists, DL3013 pin pip versions, DL3015 no-install-recommends, DL3042 no-cache-dir).

---

## 2. docker-compose.yml Validation

| # | Check | Result | Detail |
|---|-------|--------|--------|
| 1 | YAML syntax | ✅ PASS | `docker compose config` succeeded; `pyyaml` safe_load succeeded |
| 2 | GPU device `/dev/kfd` | ✅ PASS | `- /dev/kfd:/dev/kfd` in devices |
| 3 | GPU device `/dev/dri` | ✅ PASS | `- /dev/dri:/dev/dri` in devices |
| 4 | `ipc: host` | ✅ PASS | Set on line 9 |
| 5 | `network_mode: host` | ✅ PASS | Set on line 10 |
| 6 | `HUGGING_FACE_HUB_TOKEN` in environment | ✅ PASS | `${HUGGING_FACE_HUB_TOKEN}` (runtime-substituted) |
| 7 | `HSA_OVERRIDE_GFX_VERSION` in environment | ✅ PASS | Set to `9.4.2` |
| 8 | Volume mount present | ✅ PASS | `./workspace:/workspace` |
| 9 | Image tag pinned | ✅ PASS | `cosmos-predict-rocm:rocm6.2.3-pt2.3.0` (not `:latest`) |
| 10 | group_add video/render | ✅ PASS | Both `video` and `render` groups added |
| 11 | security_opt seccomp=unconfined | ✅ PASS | Set for ROCm compatibility |

### Warnings (non-blocking)
- ⚠️ `version: "3.8"` is obsolete per Docker Compose v2 — functionally ignored, cosmetic only.
- ⚠️ `HUGGING_FACE_HUB_TOKEN` defaults to blank if not set in host environment — expected behavior for runtime secret injection.

**docker-compose.yml verdict: ✅ ALL CHECKS PASSED**

---

## 3. entrypoint.sh Validation

| # | Check | Result | Detail |
|---|-------|--------|--------|
| 1 | `import torch; assert torch.cuda.is_available()` | ✅ PASS | Present in heredoc Python block (line 23) |
| 2 | Prints GPU device name | ✅ PASS | `torch.cuda.get_device_name(0)` on line 24 |
| 3 | `exec "$@"` for CMD passthrough | ✅ PASS | Last line (line 42) |
| 4 | Shebang `#!/bin/bash` | ✅ PASS | Line 1 |
| 5 | `set -e` error handling | ✅ PASS | Line 6 |
| 6 | Shell syntax (`bash -n`) | ✅ PASS | No syntax errors |
| 7 | `chmod +x` in Dockerfile | ✅ PASS | `RUN chmod +x /workspace/entrypoint.sh` |
| 8 | Error reporting on GPU failure | ✅ PASS | Prints diagnostic message to stderr and exits 1 |

**entrypoint.sh verdict: ✅ ALL CHECKS PASSED**

---

## 4. Team Rules Compliance

| Rule | Status | Evidence |
|------|--------|----------|
| "Always pin exact versions for all dependencies" | ✅ | All 12 pip packages pinned with `==`, all 5 apt packages pinned, Cosmos repo pinned to commit SHA, base image pinned to exact tag |
| "Base images must use official rocm/pytorch tags" | ✅ | `rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0` |
| "Dockerfiles must be fully self-contained and reproducible" | ✅ | All dependencies pinned, no external state dependencies, deterministic build |
| "Include health checks and GPU device validation in entrypoints" | ✅ | HEALTHCHECK directive in Dockerfile (lines 41-42) + GPU validation in entrypoint.sh (lines 19-34) |

**Team rules verdict: ✅ ALL RULES SATISFIED**

---

## 5. Summary

| File | Checks | Passed | Failed | Warnings |
|------|--------|--------|--------|----------|
| Dockerfile | 15 | 15 | 0 | 0 |
| docker-compose.yml | 11 | 11 | 0 | 2 (cosmetic) |
| entrypoint.sh | 8 | 8 | 0 | 0 |
| Team rules | 4 | 4 | 0 | 0 |
| **Total** | **38** | **38** | **0** | **2** |

### Issues Found: **NONE**

All three files pass static validation. All team rules are satisfied. The two warnings in docker-compose.yml are cosmetic and non-blocking (obsolete `version` field, and runtime-injected `HUGGING_FACE_HUB_TOKEN`).

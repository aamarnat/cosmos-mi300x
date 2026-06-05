#!/usr/bin/env bash
# verify_docker_setup.sh
# Static verification of Dockerfile.rocm, .dockerignore, and docker_run.sh.
# No actual Docker build is performed.
# Exits 0 only when every check passes.

set -uo pipefail

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
PASS=0
FAIL=0

pass() { echo "PASS: $1"; ((PASS++)); }
fail() { echo "FAIL: $1"; ((FAIL++)); }

check() {
  # check <description> <boolean-expression...>
  local desc="$1"; shift
  if "$@" &>/dev/null; then
    pass "$desc"
  else
    fail "$desc"
  fi
}

# NOTE: use grep -F -- to prevent strings starting with '-' from being
# misinterpreted as grep options (e.g. --device, --group-add, -e ...).
file_contains() { grep -qF -- "$2" "$1"; }
file_contains_re() { grep -qE -- "$2" "$1"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="$SCRIPT_DIR/Dockerfile.rocm"
DOCKERIGNORE="$SCRIPT_DIR/.dockerignore"
DOCKER_RUN="$SCRIPT_DIR/docker_run.sh"

# ---------------------------------------------------------------------------
# Dockerfile.rocm checks
# ---------------------------------------------------------------------------
echo "=== Dockerfile.rocm ==="

# 1. File exists
check "Dockerfile.rocm exists" test -f "$DOCKERFILE"

# 2. First FROM line uses the exact base image
check "FROM uses rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0" \
  bash -c "grep -m1 '^FROM' '$DOCKERFILE' | grep -qF 'rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0'"

# 3. ENV HSA_FORCE_FINE_GRAIN_PCIE=1
check "ENV HSA_FORCE_FINE_GRAIN_PCIE=1 present" \
  file_contains "$DOCKERFILE" "ENV HSA_FORCE_FINE_GRAIN_PCIE=1"

# 4. ENV PYTORCH_ROCM_ARCH=gfx942
check "ENV PYTORCH_ROCM_ARCH=gfx942 present" \
  file_contains "$DOCKERFILE" "ENV PYTORCH_ROCM_ARCH=gfx942"

# 5. ENV HIP_VISIBLE_DEVICES=0
check "ENV HIP_VISIBLE_DEVICES=0 present" \
  file_contains "$DOCKERFILE" "ENV HIP_VISIBLE_DEVICES=0"

# 6. ENV PYTHONUNBUFFERED=1
check "ENV PYTHONUNBUFFERED=1 present" \
  file_contains "$DOCKERFILE" "ENV PYTHONUNBUFFERED=1"

# 7. WORKDIR /workspace
check "WORKDIR /workspace present" \
  file_contains "$DOCKERFILE" "WORKDIR /workspace"

# 8. COPY . /workspace
check "COPY . /workspace present" \
  file_contains "$DOCKERFILE" "COPY . /workspace"

# 9. Excluded packages do NOT appear as installable names in pip/RUN lines.
#    Strategy: strip comment lines, then search for the package tokens.
#    A package name appearing after a '#' on the same line is fine; we only
#    care if it appears as an actual install target (standalone token).

_excluded_pkg_absent() {
  local pkg="$1"
  # Remove full comment lines, then check the remaining text has no occurrence
  # of the package name as a word boundary followed by nothing or ==...
  grep -vE '^\s*#' "$DOCKERFILE" \
    | grep -vqE "(pip install|RUN)[^#]*\b${pkg}\b"
}

check "transformer_engine not installable in Dockerfile.rocm" \
  _excluded_pkg_absent "transformer_engine"

check "flash_attn not installable in Dockerfile.rocm" \
  _excluded_pkg_absent "flash_attn"

check "apex not installable in Dockerfile.rocm" \
  _excluded_pkg_absent "apex"

# 10. All required Python packages are present (grep each name)
_pkg_present() { grep -qF "$1" "$DOCKERFILE"; }

REQUIRED_PKGS=(
  torchvision
  triton
  einops
  timm
  transformers
  accelerate
  safetensors
  opencv-python-headless
  Pillow
  imageio
  imageio-ffmpeg
  huggingface_hub
  tokenizers
  decord
  numpy
  scipy
  tqdm
  omegaconf
  hydra-core
  av
)

for pkg in "${REQUIRED_PKGS[@]}"; do
  check "Package '$pkg' listed in Dockerfile.rocm" _pkg_present "$pkg"
done

# 11. No floating version specifiers — every package must use == pinning.
#     Detect any pip install token that matches name[>=~><!]+version without ==.
#     We only look inside RUN lines (non-comment portions).
_no_floating_versions() {
  # Extract the pip install block(s), remove comment lines, then look for
  # specifiers that are NOT ==  (i.e., >=, ~=, >, <, !=)
  grep -vE '^\s*#' "$DOCKERFILE" \
    | grep -vqE '\b[A-Za-z0-9_.-]+\s*(>=|~=|!=|>(?!=)|<(?!=))\s*[0-9]'
}

check "No floating version specifiers (all packages == pinned)" \
  _no_floating_versions

# ---------------------------------------------------------------------------
# .dockerignore checks
# ---------------------------------------------------------------------------
echo ""
echo "=== .dockerignore ==="

# 1. File exists
check ".dockerignore exists" test -f "$DOCKERIGNORE"

# 2. Required entries
_di_contains() { file_contains "$DOCKERIGNORE" "$1"; }

check ".dockerignore contains 'output/'"          _di_contains "output/"
check ".dockerignore contains '__pycache__/'"     _di_contains "__pycache__/"
# Accept either the literal *.pyc or the broader *.py[cod] glob (a superset
# of *.pyc that also covers *.pyo and *.pyd — both satisfy the requirement).
check ".dockerignore contains '*.pyc' (or broader '*.py[cod]')" \
  bash -c "grep -qF -- '*.pyc' '$DOCKERIGNORE' || grep -qF -- '*.py[cod]' '$DOCKERIGNORE'"
check ".dockerignore contains '.git'"             _di_contains ".git"
check ".dockerignore contains '*.egg-info'"       _di_contains "*.egg-info"

# ---------------------------------------------------------------------------
# docker_run.sh checks
# ---------------------------------------------------------------------------
echo ""
echo "=== docker_run.sh ==="

# 1. File exists
check "docker_run.sh exists" test -f "$DOCKER_RUN"

# 2. File is executable
check "docker_run.sh is executable" test -x "$DOCKER_RUN"

# 3-10. Content checks
_dr_contains() { file_contains "$DOCKER_RUN" "$1"; }

check "docker_run.sh contains '--device=/dev/kfd'"              _dr_contains "--device=/dev/kfd"
check "docker_run.sh contains '--device=/dev/dri'"              _dr_contains "--device=/dev/dri"
check "docker_run.sh contains '--group-add video'"              _dr_contains "--group-add video"
check "docker_run.sh contains '--security-opt seccomp=unconfined'" _dr_contains "--security-opt seccomp=unconfined"
check "docker_run.sh contains '-e HIP_VISIBLE_DEVICES=0'"      _dr_contains "-e HIP_VISIBLE_DEVICES=0"
check "docker_run.sh contains '-e HSA_FORCE_FINE_GRAIN_PCIE=1'" _dr_contains "-e HSA_FORCE_FINE_GRAIN_PCIE=1"
check "docker_run.sh contains '-e PYTORCH_ROCM_ARCH=gfx942'"   _dr_contains "-e PYTORCH_ROCM_ARCH=gfx942"
check "docker_run.sh contains 'cosmos-mi300x'"                  _dr_contains "cosmos-mi300x"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "================================"
echo "Results: $PASS passed, $FAIL failed."
echo "================================"

if [[ "$FAIL" -gt 0 ]]; then
  exit 1
fi
exit 0

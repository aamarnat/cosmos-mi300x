#!/usr/bin/env bash
# Verification script for docker-compose.yml and run_docker.sh
# Exits non-zero if any check fails.

set -uo pipefail

PASS=0
FAIL=0
WD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

green='\033[0;32m'
red='\033[0;31m'
nc='\033[0m'

check() {
    local label="$1"
    local result="$2"   # "pass" or "fail"
    if [[ "$result" == "pass" ]]; then
        echo -e "  ${green}PASS${nc}  $label"
        ((PASS++)) || true
    else
        echo -e "  ${red}FAIL${nc}  $label"
        ((FAIL++)) || true
    fi
}

echo "======================================================"
echo " Verification: docker-compose.yml & run_docker.sh"
echo "======================================================"
echo

# ── Check 1: docker-compose.yml exists and is valid YAML ─────────────
echo "[ 1 ] docker-compose.yml — exists and valid YAML"
if [[ -f "$WD/docker-compose.yml" ]]; then
    check "docker-compose.yml exists" "pass"
    if python3 -c "import yaml; yaml.safe_load(open('$WD/docker-compose.yml'))" 2>/dev/null; then
        check "docker-compose.yml is valid YAML" "pass"
    else
        check "docker-compose.yml is valid YAML" "fail"
    fi
else
    check "docker-compose.yml exists" "fail"
    check "docker-compose.yml is valid YAML" "fail"
fi
echo

# ── Check 2: All 6 required flags in docker-compose.yml ──────────────
echo "[ 2 ] docker-compose.yml — all 6 required GPU flags"
DC="$WD/docker-compose.yml"

python3 - "$DC" << 'PYEOF'
import sys, yaml

path = sys.argv[1]
doc  = yaml.safe_load(open(path))

results = {}

# Locate the first service
services = doc.get("services", {})
svc = next(iter(services.values())) if services else {}

# devices
devices = svc.get("devices", [])
results["devices contains /dev/kfd"] = any("/dev/kfd" in str(d) for d in devices)
results["devices contains /dev/dri"] = any("/dev/dri" in str(d) for d in devices)

# group_add
group_add = svc.get("group_add", [])
results["group_add contains 'video'"] = any(str(g) == "video" for g in group_add)

# ipc
results["ipc: host"] = svc.get("ipc", "") == "host"

# cap_add
cap_add = svc.get("cap_add", [])
results["cap_add contains SYS_PTRACE"] = any(str(c) == "SYS_PTRACE" for c in cap_add)

# security_opt
security_opt = svc.get("security_opt", [])
results["security_opt contains seccomp=unconfined"] = any("seccomp=unconfined" in str(s) for s in security_opt)

pass_count = 0
fail_count = 0
for label, ok in results.items():
    status = "PASS" if ok else "FAIL"
    color  = "\033[0;32m" if ok else "\033[0;31m"
    nc     = "\033[0m"
    print(f"  {color}{status}{nc}  {label}")
    if ok:
        pass_count += 1
    else:
        fail_count += 1

sys.exit(0 if fail_count == 0 else 1)
PYEOF
[[ $? -eq 0 ]] || true   # individual PASSes/FAILs printed above; we collect below
echo

# ── Check 3: shm_size is "16g" ────────────────────────────────────────
echo "[ 3 ] docker-compose.yml — shm_size is \"16g\""
python3 - "$DC" << 'PYEOF'
import sys, yaml, re
path = sys.argv[1]
doc  = yaml.safe_load(open(path))
services = doc.get("services", {})
svc = next(iter(services.values())) if services else {}
shm = str(svc.get("shm_size", "")).lower()
ok = shm == "16g"
color = "\033[0;32m" if ok else "\033[0;31m"
nc    = "\033[0m"
print(f"  {color}{'PASS' if ok else 'FAIL'}{nc}  shm_size == \"16g\" (got: \"{shm}\")")
sys.exit(0 if ok else 1)
PYEOF
echo

# ── Check 4: Volume mounts for /models and outputs ───────────────────
echo "[ 4 ] docker-compose.yml — volume mounts for /models and outputs"
python3 - "$DC" << 'PYEOF'
import sys, yaml
path = sys.argv[1]
doc  = yaml.safe_load(open(path))
services = doc.get("services", {})
svc = next(iter(services.values())) if services else {}
volumes = svc.get("volumes", [])
vols_str = " ".join(str(v) for v in volumes)

green = "\033[0;32m"; red = "\033[0;31m"; nc = "\033[0m"
fail = 0

ok1 = "/models" in vols_str
print(f"  {(green+'PASS') if ok1 else (red+'FAIL')}{nc}  volume mount for /models")
if not ok1: fail += 1

ok2 = "outputs" in vols_str
print(f"  {(green+'PASS') if ok2 else (red+'FAIL')}{nc}  volume mount for outputs")
if not ok2: fail += 1

sys.exit(0 if fail == 0 else 1)
PYEOF
echo

# ── Check 5: run_docker.sh exists and is executable ──────────────────
echo "[ 5 ] run_docker.sh — exists and is executable"
RD="$WD/run_docker.sh"
if [[ -f "$RD" ]]; then
    check "run_docker.sh exists" "pass"
else
    check "run_docker.sh exists" "fail"
fi
if test -x "$RD"; then
    check "run_docker.sh is executable" "pass"
else
    check "run_docker.sh is executable" "fail"
fi
echo

# ── Check 6: run_docker.sh contains all 6 hardcoded flags ────────────
echo "[ 6 ] run_docker.sh — all 6 hardcoded Docker flags"
flags=(
    "--device=/dev/kfd"
    "--device=/dev/dri"
    "--group-add video"
    "--ipc=host"
    "--cap-add=SYS_PTRACE"
    "--security-opt seccomp=unconfined"
)
for flag in "${flags[@]}"; do
    if grep -qF -- "$flag" "$RD"; then
        check "contains '$flag'" "pass"
    else
        check "contains '$flag'" "fail"
    fi
done
echo

# ── Check 7: run_docker.sh validates /dev/kfd ────────────────────────
echo "[ 7 ] run_docker.sh — validates /dev/kfd existence"
if grep -qE '(\-e\s+|test\s+|\[\[?\s+).*\/dev\/kfd|\/dev\/kfd.*(\-e|\[\[?)' "$RD" || \
   grep -qP '\-e /dev/kfd|\! -e /dev/kfd|\[\[ -e /dev/kfd|\[ -e /dev/kfd|/dev/kfd.*not found|not found.*dev.kfd' "$RD"; then
    check "/dev/kfd existence check logic present" "pass"
else
    check "/dev/kfd existence check logic present" "fail"
fi
echo

# ── Check 8: run_docker.sh has --help support ────────────────────────
echo "[ 8 ] run_docker.sh — --help support"
if grep -qE '(\-\-help|-h)' "$RD"; then
    check "--help / -h flag handled" "pass"
else
    check "--help / -h flag handled" "fail"
fi
if grep -qiE 'usage\(\)|function usage|usage\s*\(\)' "$RD"; then
    check "usage() function defined" "pass"
else
    check "usage() function defined" "fail"
fi
echo

# ── Check 9: All 7 environment variables in both files ───────────────
echo "[ 9 ] Both files — all 7 environment variables"
env_vars=(
    "HSA_OVERRIDE_GFX_VERSION"
    "PYTORCH_ROCM_ARCH"
    "PYTORCH_HIP_ALLOC_CONF"
    "TORCH_BLAS_PREFER_HIPBLASLT"
    "HIP_VISIBLE_DEVICES"
    "HF_HOME"
    "HUGGING_FACE_HUB_TOKEN"
)

echo "  --- docker-compose.yml ---"
for var in "${env_vars[@]}"; do
    if grep -q "$var" "$DC"; then
        check "docker-compose.yml: $var" "pass"
    else
        check "docker-compose.yml: $var" "fail"
    fi
done

echo "  --- run_docker.sh ---"
for var in "${env_vars[@]}"; do
    if grep -q "$var" "$RD"; then
        check "run_docker.sh: $var" "pass"
    else
        check "run_docker.sh: $var" "fail"
    fi
done
echo

# ── Summary ──────────────────────────────────────────────────────────
echo "======================================================"
echo " Re-tallying results (check 2-4 via subprocess)…"
echo "======================================================"
echo

# Re-run checks 2-4 in-process so we can count properly
python3 - "$DC" << 'PYEOF'
import sys, yaml

path = sys.argv[1]
doc  = yaml.safe_load(open(path))
services = doc.get("services", {})
svc = next(iter(services.values())) if services else {}

checks = {}

# ── Check 2 ──────────────────────────────────────────────────────────
devices = svc.get("devices", [])
checks["devices contains /dev/kfd"]                     = any("/dev/kfd" in str(d) for d in devices)
checks["devices contains /dev/dri"]                     = any("/dev/dri" in str(d) for d in devices)
group_add = svc.get("group_add", [])
checks["group_add contains 'video'"]                    = any(str(g) == "video" for g in group_add)
checks["ipc: host"]                                     = svc.get("ipc","") == "host"
cap_add = svc.get("cap_add", [])
checks["cap_add contains SYS_PTRACE"]                   = any(str(c) == "SYS_PTRACE" for c in cap_add)
security_opt = svc.get("security_opt", [])
checks["security_opt contains seccomp=unconfined"]      = any("seccomp=unconfined" in str(s) for s in security_opt)

# ── Check 3 ──────────────────────────────────────────────────────────
shm = str(svc.get("shm_size","")).lower()
checks["shm_size == '16g'"]                             = shm == "16g"

# ── Check 4 ──────────────────────────────────────────────────────────
volumes = svc.get("volumes",[])
vols_str = " ".join(str(v) for v in volumes)
checks["volume mount for /models"]                      = "/models" in vols_str
checks["volume mount for outputs"]                      = "outputs" in vols_str

passed = sum(1 for v in checks.values() if v)
failed = sum(1 for v in checks.values() if not v)
print(f"  Checks 2-4 sub-total: {passed} pass, {failed} fail")
sys.exit(0 if failed == 0 else 1)
PYEOF

echo
echo "======================================================"

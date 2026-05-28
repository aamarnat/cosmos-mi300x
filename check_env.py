#!/usr/bin/env python3
import sys, os, subprocess, torch

def run_cmd(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None

def record(results, passed, label, detail=""):
    tag = "PASS" if passed else "FAIL"
    msg = f"[{tag}] {label}"
    if detail:
        msg += f": {detail}"
    print(msg)
    results.append((label, passed))

def main():
    results = []

    # Check 1 — GPU info
    try:
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        pci_id = None
        ri = run_cmd("rocminfo")
        if ri:
            for ln in ri.splitlines():
                if "Device ID" in ln:
                    pci_id = ln.split(":")[-1].strip(); break
        record(results, True, "Check 1",
               f"GPU detected: {gpu} | VRAM: {vram:.1f} GB | PCI ID: {pci_id or 'unknown'}")
    except Exception as e:
        record(results, False, "Check 1", f"GPU detection failed: {e}")

    # Check 2 — ROCm version
    try:
        ver = None
        vf = "/opt/rocm/.info/version"
        if os.path.exists(vf):
            with open(vf) as f:
                ver = f.read().strip()
        else:
            ri = run_cmd("rocminfo")
            if ri:
                for ln in ri.splitlines()[:10]:
                    if "rocm" in ln.lower():
                        ver = ln.strip(); break
        if not ver:
            raise RuntimeError("version string not found")
        record(results, True, "Check 2", f"ROCm version: {ver}")
    except Exception as e:
        record(results, False, "Check 2", f"ROCm version check failed: {e}")

    # Check 3 — PyTorch version
    try:
        avail = torch.cuda.is_available()
        record(results, avail, "Check 3",
               f"PyTorch version: {torch.__version__} | cuda.is_available(): {avail}")
    except Exception as e:
        record(results, False, "Check 3", f"PyTorch version check failed: {e}")

    # Check 4 — HIP/CUDA runtime version
    try:
        hip_v = getattr(torch.version, "hip", None)
        cuda_v = getattr(torch.version, "cuda", None)
        rt = hip_v or cuda_v
        if not rt:
            raise RuntimeError("both torch.version.hip and torch.version.cuda are None")
        lbl = "HIP" if hip_v else "CUDA"
        record(results, True, "Check 4", f"{lbl} runtime version: {rt}")
    except Exception as e:
        record(results, False, "Check 4", f"HIP/CUDA runtime check failed: {e}")

    # Check 5 — Kernel & driver version
    try:
        kv = os.uname().release
        dv = None
        sp = "/sys/module/amdgpu/version"
        if os.path.exists(sp):
            with open(sp) as f:
                dv = f.read().strip()
        else:
            mi = run_cmd("modinfo amdgpu")
            if mi:
                for ln in mi.splitlines():
                    if ln.startswith("version:"):
                        dv = ln.split(":", 1)[1].strip(); break
        ok = bool(dv)
        record(results, ok, "Check 5",
               f"Kernel: {kv} | AMD driver: {dv or 'NOT FOUND'}")
    except Exception as e:
        record(results, False, "Check 5", f"Kernel & driver check failed: {e}")

    # Check 6 — Memory round-trip
    try:
        t = torch.empty(256, 1024, 1024, dtype=torch.float32)
        t_back = t.to('cuda').to('cpu')
        assert t_back.shape == (256, 1024, 1024)
        record(results, True, "Check 6", "1 GB tensor round-trip OK")
    except Exception as e:
        record(results, False, "Check 6", str(e))

    # Check 7 — Final summary
    passes = sum(1 for _, ok in results if ok)
    total = len(results)
    print("=" * 50)
    print(f"=== SUMMARY: {passes}/{total} checks passed ===")
    if passes == total:
        print("[PASS]")
        sys.exit(0)
    else:
        print("[FAIL]")
        sys.exit(1)

if __name__ == '__main__':
    main()
# Total lines: 118
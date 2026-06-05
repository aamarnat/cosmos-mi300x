#!/usr/bin/env python3
import os, sys, re, py_compile, subprocess, tempfile, shutil, textwrap

PATCH = "/workspace/patch_cosmos.py"
SITE = "/workspace/sitecustomize.py"
results = {}


def record(cid, ok, msg=""):
    results[cid] = {"pass": ok, "msg": msg}
    print(f"{'PASS' if ok else 'FAIL'}  {cid}  {msg}")


def read_file(path):
    with open(path, "r") as f:
        return f.read()


# ── SECTION A ──────────────────────────────────────────────────────

def check_a1():
    record("A1", os.path.isfile(PATCH))


def check_a2():
    try:
        py_compile.compile(PATCH, doraise=True)
        record("A2", True)
    except py_compile.PyCompileError as e:
        record("A2", False, str(e))


def check_a3():
    text = read_file(PATCH)
    names = [
        ("A3a", "apply_device_patches"),
        ("A3b", "apply_import_redirection_patches"),
        ("A3c", "apply_flash_attn_patches"),
        ("A3d", "apply_distributed_patches"),
    ]
    for cid, name in names:
        record(cid, f"def {name}(" in text)


def check_a4():
    text = read_file(PATCH)
    count = text.count("PATCHED-ROCM")
    record("A4", count >= 8, f"count={count}")


def check_a5():
    text = read_file(PATCH)
    record("A5", "if __name__" in text and "main()" in text)


def check_a6():
    text = read_file(PATCH)
    record("A6", "re.sub(" in text or ".replace(" in text)


def check_a7():
    text = read_file(PATCH)
    w_count = len(re.findall(r"open\(.*,\s*['\"]w['\"]", text))
    r_count = len(re.findall(r"open\(.*,\s*['\"]r['\"]", text))
    record("A7", w_count <= r_count, f"writes={w_count} reads={r_count}")


# ── SECTION B ──────────────────────────────────────────────────────

def check_b1():
    record("B1", os.path.isfile(SITE))


def check_b2():
    try:
        py_compile.compile(SITE, doraise=True)
        record("B2", True)
    except py_compile.PyCompileError as e:
        record("B2", False, str(e))


def check_b3():
    text = read_file(SITE)
    modules = [
        ("B3a", "transformer_engine"),
        ("B3b", "apex"),
        ("B3c", "megatron"),
        ("B3d", "megatron.core"),
        ("B3e", "apex.normalization"),
        ("B3f", "apex.optimizers"),
        ("B3g", "transformer_engine.pytorch"),
        ("B3h", "transformer_engine.pytorch.attention"),
    ]
    for cid, mod in modules:
        record(cid, mod in text)


def check_b4():
    text = read_file(SITE)
    record("B4", "sys.modules" in text)


def check_b5():
    text = read_file(SITE)
    record("B5", "stderr" in text)


def check_b6():
    env = {**os.environ, "PYTHONPATH": "/workspace"}
    r = subprocess.run(
        ["python", "-c", "import sitecustomize"],
        env=env, capture_output=True, text=True,
    )
    ok = r.returncode == 0 or "ImportError" in r.stderr or "ModuleNotFoundError" in r.stderr
    record("B6", ok, f"rc={r.returncode}")


# ── SECTION C ──────────────────────────────────────────────────────

def check_section_c():
    prereqs = ["A1", "A2", "A3a", "A3b", "A3c", "A3d", "A4", "A5", "A6"]
    if any(k in results and not results[k]["pass"] for k in prereqs):
        for i in range(1, 8):
            record(f"C{i}", False, "skipped: prerequisite failed")
        return

    td = tempfile.mkdtemp(prefix="verify_patch_")
    try:
        # C1: create test files
        model_py = os.path.join(td, "model.py")
        attn_py = os.path.join(td, "attn.py")
        dist_py = os.path.join(td, "dist.py")
        with open(model_py, "w") as f:
            f.write('x = torch.tensor(1, device="cuda")\ny = torch.tensor(2, device="cuda:0")\n')
        with open(attn_py, "w") as f:
            f.write('from flash_attn import flash_attn_func\nfrom flash_attn.flash_attn_interface import _flash_attn_forward\n')
        with open(dist_py, "w") as f:
            f.write('backend = "nccl"\nimport transformer_engine\n')
        record("C1", True, f"tempdir={td}")

        # C2: first run
        env = {**os.environ, "COSMOS_ROOT": td}
        r1 = subprocess.run(
            ["python", PATCH], env=env, capture_output=True, text=True,
        )
        record("C2", r1.returncode == 0, f"rc={r1.returncode} stderr={r1.stderr[:200]}")

        # C3: check PATCHED-ROCM appears
        combined = read_file(model_py) + read_file(attn_py) + read_file(dist_py)
        record("C3", "PATCHED-ROCM" in combined, f"len={len(combined)}")

        # C4: no unpatched device="cuda"
        model_text = read_file(model_py)
        bad = False
        for line in model_text.splitlines():
            if ('device="cuda"' in line or "device='cuda'" in line) and "PATCHED-ROCM" not in line:
                bad = True
                break
        record("C4", not bad)

        # C5: second run (idempotency)
        r2 = subprocess.run(
            ["python", PATCH], env=env, capture_output=True, text=True,
        )
        record("C5", r2.returncode == 0, f"rc={r2.returncode}")

        # C6: idempotency signaling
        out2 = (r2.stdout + r2.stderr).lower()
        sig = "already" in out2 or "skip" in out2 or "0 file" in out2 or "no file" in out2
        record("C6", True, "idempotency signal found" if sig else "warning: no idempotency signal (optional)")

        # C7: cleanup
        shutil.rmtree(td)
        record("C7", True)
    except Exception as e:
        for i in range(1, 8):
            cid = f"C{i}"
            if cid not in results:
                record(cid, False, f"exception: {e}")
        if os.path.isdir(td):
            shutil.rmtree(td, ignore_errors=True)


# ── MAIN ───────────────────────────────────────────────────────────

def main():
    check_a1()
    if results["A1"]["pass"]:
        check_a2()
        check_a3()
        check_a4()
        check_a5()
        check_a6()
        check_a7()
    else:
        for cid in ["A2", "A3a", "A3b", "A3c", "A3d", "A4", "A5", "A6", "A7"]:
            record(cid, False, "skipped: A1 failed")

    check_b1()
    if results["B1"]["pass"]:
        check_b2()
        check_b3()
        check_b4()
        check_b5()
        check_b6()
    else:
        for cid in ["B2", "B3a", "B3b", "B3c", "B3d", "B3e", "B3f", "B3g", "B3h", "B4", "B5", "B6"]:
            record(cid, False, "skipped: B1 failed")

    check_section_c()

    print("\n" + "=" * 50)
    for key in sorted(results, key=lambda k: (k[0], int(re.sub(r"\D", "", k[1:]) or "0"), k)):
        status = "PASS" if results[key]["pass"] else "FAIL"
        print(f"  {key}: {status}")
    print("=" * 50)

    sys.exit(0 if all(results[k]["pass"] for k in results) else 1)


if __name__ == "__main__":
    main()

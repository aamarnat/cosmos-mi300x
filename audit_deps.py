#!/usr/bin/env python3
"""audit_deps.py — checks project dependencies for ROCm compatibility."""
import argparse, re, sys
from importlib.metadata import version as pkg_version, PackageNotFoundError
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # type: ignore

BLOCKLIST = {
    r"^nvidia-":   "remove nvidia-* pkg",
    r"^flash-attn$": "replace with ROCm flash-attn fork",
    r"^xformers$": "use ROCm xformers or remove",
    r"^triton$":   "pin to ROCm triton fork",
}
_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")

def warn(msg): print(f"WARNING: {msg}", file=sys.stderr)

def classify(pkg):
    name = pkg.lower().replace("_", "-")
    for pat, action in BLOCKLIST.items():
        if re.search(pat, name):
            return False, action
    return True, "none"

def inst_ver(pkg):
    try:    return pkg_version(pkg)
    except PackageNotFoundError: return "not installed"

def parse_req(path):
    pkgs = []
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "-")): continue
            m = _NAME.match(line)
            if m: pkgs.append(m.group(1))
    except OSError as e: warn(f"cannot read {path}: {e}")
    return pkgs

def parse_setup(path):
    pkgs = []
    try:
        src = path.read_text()
        blk = re.search(r"install_requires\s*=\s*\[(.*?)\]", src, re.DOTALL)
        if blk:
            for item in re.findall(r'["\']([^"\']+)["\']', blk.group(1)):
                m = _NAME.match(item.strip())
                if m: pkgs.append(m.group(1))
    except OSError as e: warn(f"cannot read {path}: {e}")
    return pkgs

def parse_toml(path):
    pkgs = []
    if tomllib is None:
        warn(f"skipping {path} — tomllib/tomli not available"); return pkgs
    try:
        data = tomllib.loads(path.read_text())
    except OSError as e:  warn(f"cannot read {path}: {e}");  return pkgs
    except Exception as e: warn(f"cannot parse {path}: {e}"); return pkgs
    deps = (data.get("project", {}).get("dependencies", []) or
            data.get("tool", {}).get("flit", {}).get("metadata", {}).get("requires", []))
    for item in deps:
        m = _NAME.match(item.strip())
        if m: pkgs.append(m.group(1))
    return pkgs

def render(rows):
    hdrs = ("package", "installed-version", "ROCm-safe?", "action-needed")
    w = [len(h) for h in hdrs]
    for r in rows:
        for i, v in enumerate((r["pkg"], r["ver"], r["safe"], r["action"])):
            w[i] = max(w[i], len(v))
    sep = "+-" + "-+-".join("-"*x for x in w) + "-+"
    fmt = "| " + " | ".join(f"{{:<{x}}}" for x in w) + " |"
    print(sep); print(fmt.format(*hdrs)); print(sep)
    for r in rows: print(fmt.format(r["pkg"], r["ver"], r["safe"], r["action"]))
    print(sep)

def main():
    ap = argparse.ArgumentParser(description="Audit deps for ROCm safety.")
    ap.add_argument("--req-file", default="requirements.txt",
                    help="Requirements file (default: requirements.txt)")
    args = ap.parse_args()
    pkgs = []
    req = Path(args.req_file)
    if req.exists(): pkgs += parse_req(req)
    else: warn(f"{req} not found — skipping")
    sp = Path("setup.py")
    if sp.exists(): pkgs += parse_setup(sp)
    pp = Path("pyproject.toml")
    if pp.exists(): pkgs += parse_toml(pp)
    seen, unique = set(), []
    for p in pkgs:
        k = p.lower().replace("_", "-")
        if k not in seen: seen.add(k); unique.append(p)
    if not unique: warn("no dependencies found in any parsed file.")
    rows = []
    for pkg in unique:
        safe, action = classify(pkg)
        rows.append({"pkg": pkg, "ver": inst_ver(pkg),
                     "safe": "yes" if safe else "NO", "action": action})
    render(rows)
    n, fails = len(rows), sum(1 for r in rows if r["safe"] == "NO")
    if fails == 0:
        print(f"\nRESULT: PASS — all {n} dependencies are ROCm-safe"); return 0
    print(f"\nRESULT: FAIL — {fails} of {n} dependencies need patching"); return 1

if __name__ == "__main__":
    sys.exit(main())

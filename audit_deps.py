#!/usr/bin/env python3
"""audit_deps.py — scan project dependency files for ROCm compatibility."""
import argparse, re, sys
from importlib.metadata import version as pkg_version, PackageNotFoundError
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    try:  import tomli as tomllib           # type: ignore[no-redef]
    except ModuleNotFoundError: tomllib = None  # type: ignore[assignment]

BLOCKLIST = {
    r"^nvidia-":     "remove nvidia-* pkg",
    r"^flash-attn$": "replace with ROCm flash-attn fork",
    r"^xformers$":   "use ROCm xformers or remove",
    r"^triton$":     "pin to ROCm triton fork",
}
_NAME_RE = re.compile(r"^([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)")

def warn(msg): print(f"WARNING: {msg}", file=sys.stderr)
def _norm(n): return n.lower().replace("_", "-")
def _ename(line):
    m = _NAME_RE.match(line.strip())
    return m.group(1) if m else None

def classify(pkg):
    name = _norm(pkg)
    for pat, action in BLOCKLIST.items():
        if re.search(pat, name): return False, action
    return True, "none"

def installed_version(pkg):
    try: return pkg_version(pkg)
    except PackageNotFoundError: return "not installed"

def parse_requirements(path):
    pkgs = []
    try:
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith(("#", "-")): continue
            name = _ename(line)
            if name: pkgs.append(name)
    except OSError as e: warn(f"cannot read {path}: {e}")
    return pkgs

def parse_setup_py(path):
    pkgs = []
    try:
        src = path.read_text()
        blk = re.search(r"install_requires\s*=\s*\[(.*?)\]", src, re.DOTALL)
        if blk:
            for item in re.findall(r'["\']([^"\']+)["\']', blk.group(1)):
                name = _ename(item)
                if name: pkgs.append(name)
    except OSError as e: warn(f"cannot read {path}: {e}")
    return pkgs

def parse_pyproject(path):
    pkgs = []
    if tomllib is None:
        warn(f"skipping {path} — tomllib/tomli unavailable"); return pkgs
    try:
        with path.open("rb") as fh: data = tomllib.load(fh)
    except OSError as e:   warn(f"cannot read {path}: {e}");  return pkgs
    except Exception as e: warn(f"cannot parse {path}: {e}"); return pkgs
    deps = data.get("project", {}).get("dependencies", [])
    if not deps:
        deps = (data.get("tool", {}).get("flit", {})
                     .get("metadata", {}).get("requires", []))
    for item in deps:
        name = _ename(item)
        if name: pkgs.append(name)
    return pkgs

def _render(rows):
    hdrs = ("package", "installed-version", "ROCm-safe?", "action-needed")
    widths = [len(h) for h in hdrs]
    for r in rows:
        for i, v in enumerate((r["pkg"], r["ver"], r["safe"], r["act"])):
            widths[i] = max(widths[i], len(v))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep); print(fmt.format(*hdrs)); print(sep)
    for r in rows:
        print(fmt.format(r["pkg"], r["ver"], r["safe"], r["act"]))
    print(sep)

def main():
    ap = argparse.ArgumentParser(description="Audit project deps for ROCm safety.")
    ap.add_argument("--req-file", default="requirements.txt",
                    help="Path to requirements file (default: requirements.txt)")
    args = ap.parse_args()
    all_pkgs = []
    req = Path(args.req_file)
    if req.exists(): all_pkgs += parse_requirements(req)
    else: warn(f"{req} not found — skipping")
    sp = Path("setup.py")
    if sp.exists(): all_pkgs += parse_setup_py(sp)
    pp = Path("pyproject.toml")
    if pp.exists(): all_pkgs += parse_pyproject(pp)
    seen, unique = set(), []
    for p in all_pkgs:
        k = _norm(p)
        if k not in seen: seen.add(k); unique.append(p)
    if not unique: warn("no dependencies found in any parsed file")
    rows = []
    for pkg in unique:
        safe, action = classify(pkg)
        rows.append({"pkg": pkg, "ver": installed_version(pkg),
                     "safe": "yes" if safe else "NO", "act": action})
    _render(rows)
    total, fails = len(rows), sum(1 for r in rows if r["safe"] == "NO")
    if fails == 0:
        print(f"\nRESULT: PASS — all {total} dependencies are ROCm-safe")
        return 0
    print(f"\nRESULT: FAIL — {fails} of {total} dependencies need patching")
    return 1

if __name__ == "__main__":
    sys.exit(main())

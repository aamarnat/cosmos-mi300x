#!/usr/bin/env python3
"""extract_cosmos_deps.py

Scans the Cosmos repository for all dependency declarations, consolidates
them into a single deduplicated list, and writes the result to
``deps/cosmos_original_deps.txt`` relative to this script's project root.

Environment variables
---------------------
COSMOS_REPO_PATH
    Absolute or relative path to the cosmos-predict2 repository root.
    Defaults to ``./cosmos-predict2`` (relative to the project root).

Exit codes
----------
0  – success
1  – no dependency files were found in the repo
"""

import configparser
import glob
import os
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

# Project root = parent of the directory that contains this script.
_SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SCRIPT_DIR.parent


def _cosmos_repo_root() -> Path:
    """Return the resolved path to the Cosmos repository root."""
    env_val = os.environ.get("COSMOS_REPO_PATH", "")
    if env_val:
        return Path(env_val).expanduser().resolve()
    # Default: <project_root>/cosmos-predict2
    return (PROJECT_ROOT / "cosmos-predict2").resolve()


def _output_path() -> Path:
    return PROJECT_ROOT / "deps" / "cosmos_original_deps.txt"


# ---------------------------------------------------------------------------
# Individual parsers
# ---------------------------------------------------------------------------

# Regex that matches a valid PEP 508 package name at the start of a line
# (possibly preceded by whitespace) and rejects comment-only lines,
# -r/-c/-f/-e include directives, and blank lines.
_PKG_LINE_RE = re.compile(
    r"^\s*([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)"  # package name
    r"(\s*[><=!~^][^\s#;]*)?"                             # optional specifier(s)
    r"(\s*;[^#]*)?"                                       # optional environment marker
    r"\s*(#.*)?$"                                         # optional inline comment
)

_SKIP_LINE_RE = re.compile(
    r"^\s*($|#|-r\s|-c\s|-f\s|-e\s|--)"
)


def _parse_requirements_file(path: Path) -> list[str]:
    """Return raw dependency strings from a requirements*.txt file."""
    deps: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return deps
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if _SKIP_LINE_RE.match(line):
            continue
        m = _PKG_LINE_RE.match(line)
        if m:
            # Reconstruct: name + specifier (strip trailing whitespace / comment)
            dep = line.split("#")[0].split(";")[0].strip()
            if dep:
                deps.append(dep)
    return deps


def _parse_setup_py(path: Path) -> list[str]:
    """Extract install_requires entries from setup.py via regex (no exec)."""
    deps: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return deps

    # Match install_requires=[...] or install_requires=(...)
    block_m = re.search(
        r"install_requires\s*=\s*[\[\(](.*?)[\]\)]",
        text,
        re.DOTALL,
    )
    if not block_m:
        return deps

    block = block_m.group(1)
    # Extract quoted strings
    for quoted in re.findall(r'["\']([^"\']+)["\']', block):
        dep = quoted.strip()
        if dep and _PKG_LINE_RE.match(dep):
            deps.append(dep)
    return deps


def _parse_setup_cfg(path: Path) -> list[str]:
    """Extract install_requires from setup.cfg."""
    deps: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return deps

    cfg = configparser.ConfigParser()
    try:
        cfg.read_string(text)
    except configparser.Error:
        return deps

    raw = cfg.get("options", "install_requires", fallback="")
    for line in raw.splitlines():
        dep = line.strip()
        if dep and not dep.startswith("#") and _PKG_LINE_RE.match(dep):
            deps.append(dep)

    # Also check extras_require sections (options.extras_require)
    for section in cfg.sections():
        if section.startswith("options.extras_require"):
            for _key, val in cfg.items(section):
                for line in val.splitlines():
                    dep = line.strip()
                    if dep and not dep.startswith("#") and _PKG_LINE_RE.match(dep):
                        deps.append(dep)

    return deps


def _parse_pyproject_toml(path: Path) -> list[str]:
    """Extract dependencies from pyproject.toml (PEP 517/518 layouts)."""
    deps: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return deps

    # Try stdlib tomllib (Python 3.11+) first, then tomli, then regex fallback.
    toml_data: dict | None = None
    try:
        import tomllib  # type: ignore[import]
        toml_data = tomllib.loads(text)
    except ModuleNotFoundError:
        try:
            import tomli  # type: ignore[import]
            toml_data = tomli.loads(text)
        except ModuleNotFoundError:
            pass

    if toml_data is not None:
        # PEP 621: [project] dependencies
        project = toml_data.get("project", {})
        for dep in project.get("dependencies", []):
            dep = dep.strip()
            if dep:
                deps.append(dep)
        # Optional dependencies
        for _extra, extra_deps in project.get("optional-dependencies", {}).items():
            for dep in extra_deps:
                dep = dep.strip()
                if dep:
                    deps.append(dep)
        # Poetry: [tool.poetry.dependencies] / [tool.poetry.dev-dependencies]
        poetry = toml_data.get("tool", {}).get("poetry", {})
        for section_key in ("dependencies", "dev-dependencies", "group"):
            section = poetry.get(section_key, {})
            if isinstance(section, dict):
                for pkg, spec in section.items():
                    if pkg.lower() == "python":
                        continue
                    if isinstance(spec, str):
                        deps.append(f"{pkg}{spec}" if spec not in ("*", "") else pkg)
                    elif isinstance(spec, dict):
                        ver = spec.get("version", "")
                        if ver and ver != "*":
                            deps.append(f"{pkg}{ver}")
                        else:
                            deps.append(pkg)
    else:
        # Regex fallback: grab anything that looks like a dep string inside
        # a [project] dependencies or [tool.poetry.dependencies] block.
        dep_section_re = re.compile(
            r'\[(?:project\.dependencies|tool\.poetry\.(?:dev-)?dependencies)\]'
            r'(.*?)(?=\n\[|\Z)',
            re.DOTALL,
        )
        for block_m in dep_section_re.finditer(text):
            for quoted in re.findall(r'["\']([^"\']+)["\']', block_m.group(1)):
                dep = quoted.strip()
                if dep and _PKG_LINE_RE.match(dep):
                    deps.append(dep)

    return deps


# ---------------------------------------------------------------------------
# Normalisation & deduplication
# ---------------------------------------------------------------------------

def _normalise_name(name: str) -> str:
    """Return a canonical (lower-case, hyphen-normalised) package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _dep_name(dep: str) -> str:
    """Extract just the package name from a dependency string."""
    m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", dep)
    return m.group(0) if m else dep


def _deduplicate(
    entries: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """
    Deduplicate (dep_string, source_file) pairs.

    When the same package appears multiple times, keep the entry with the
    most specific version specifier.  Ties are broken by first-seen order.
    """
    # canonical_name -> (dep_string, source_file, specifier_length)
    seen: dict[str, tuple[str, str, int]] = {}
    for dep, src in entries:
        canonical = _normalise_name(_dep_name(dep))
        spec_len = len(dep) - len(_dep_name(dep))
        if canonical not in seen or spec_len > seen[canonical][2]:
            seen[canonical] = (dep, src, spec_len)
    return [(dep, src) for dep, src, _ in seen.values()]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cosmos_root = _cosmos_repo_root()
    output_file = _output_path()

    if not cosmos_root.is_dir():
        print(
            f"ERROR: Cosmos repo not found at {cosmos_root}\n"
            "       Set COSMOS_REPO_PATH to the correct location.",
            file=sys.stderr,
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # Discover all candidate files
    # ------------------------------------------------------------------
    candidate_files: list[Path] = []

    for name in ("requirements.txt", "setup.py", "setup.cfg", "pyproject.toml"):
        p = cosmos_root / name
        if p.is_file():
            candidate_files.append(p)

    # requirements/*.txt  (any depth under a "requirements" directory)
    for match in glob.glob(
        str(cosmos_root / "requirements" / "**" / "*.txt"), recursive=True
    ):
        p = Path(match)
        if p.is_file() and p not in candidate_files:
            candidate_files.append(p)

    if not candidate_files:
        print(
            "ERROR: No dependency files found in the Cosmos repository "
            f"({cosmos_root}).",
            file=sys.stderr,
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # Parse each file
    # ------------------------------------------------------------------
    all_entries: list[tuple[str, str]] = []  # (dep_string, relative_source_path)

    parsers = {
        "requirements": _parse_requirements_file,
        "setup.py": _parse_setup_py,
        "setup.cfg": _parse_setup_cfg,
        "pyproject.toml": _parse_pyproject_toml,
    }

    sources_used: list[str] = []

    for path in candidate_files:
        rel = path.relative_to(cosmos_root)
        rel_str = str(rel)

        if path.name == "setup.py":
            parser = parsers["setup.py"]
        elif path.name == "setup.cfg":
            parser = parsers["setup.cfg"]
        elif path.name == "pyproject.toml":
            parser = parsers["pyproject.toml"]
        else:
            parser = parsers["requirements"]

        deps = parser(path)
        if deps:
            sources_used.append(rel_str)
            for dep in deps:
                all_entries.append((dep, rel_str))

    # ------------------------------------------------------------------
    # Deduplicate
    # ------------------------------------------------------------------
    consolidated = _deduplicate(all_entries)
    # Sort alphabetically by canonical package name for readability
    consolidated.sort(key=lambda t: _normalise_name(_dep_name(t[0])))

    # ------------------------------------------------------------------
    # Write output
    # ------------------------------------------------------------------
    output_file.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Consolidated Cosmos dependency list",
        f"# Generated from: {cosmos_root}",
        f"# Source files parsed: {len(candidate_files)}",
        f"# Total unique dependencies: {len(consolidated)}",
        "#",
        "# Format: <package[specifier]>  # from <source_file>",
        "#",
    ]
    for dep, src in consolidated:
        lines.append(f"{dep}  # from {src}")

    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Summary to stdout
    # ------------------------------------------------------------------
    print(f"Cosmos repository : {cosmos_root}")
    print(f"Source files found: {len(candidate_files)}")
    for path in candidate_files:
        print(f"  - {path.relative_to(cosmos_root)}")
    print(f"Unique dependencies: {len(consolidated)}")
    print(f"Output written to : {output_file}")

    sys.exit(0)


if __name__ == "__main__":
    main()

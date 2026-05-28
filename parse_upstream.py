"""Parse dependency files from the Cosmos repository (or any upstream project).

This module provides two public parsing functions:

``parse_requirements(filepath)``
    Reads a *requirements.txt*-style file and returns a list of dependency
    dicts.  Comments, blank lines, and pip option lines (``-f``,
    ``--find-links``, ``--extra-index-url``, etc.) are handled gracefully:
    pure-option lines are skipped; inline comments are stripped before
    parsing.

``parse_pyproject(filepath)``
    Reads a ``pyproject.toml`` file and extracts dependencies from
    ``[project.dependencies]`` and every group inside
    ``[project.optional-dependencies]``.  Returns the same dict format.

Both functions return a ``list[dict]`` where every dict has:

    name          (str)  -- canonical package name (lower-cased, extras stripped)
    version_spec  (str)  -- PEP 440 version constraint string, e.g. ``>=2.0,<3``
                            (empty string when no constraint is present)
    original_line (str)  -- raw text of the dependency as it appeared in the file
    group         (str)  -- ``"default"`` for regular deps; the option-group name
                            for optional / extras dependencies in pyproject.toml

Running directly
----------------
    python parse_upstream.py /path/to/requirements.txt
    python parse_upstream.py /path/to/pyproject.toml
    UPSTREAM_REQUIREMENTS_PATH=/path/to/requirements.txt python parse_upstream.py

Exits 0 on success, non-zero on any error.
"""

from __future__ import annotations

import os
import re
import sys

# ---------------------------------------------------------------------------
# Module metadata
# ---------------------------------------------------------------------------

__version__ = "1.0.0"
__all__ = ["parse_requirements", "parse_pyproject"]

# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

# Pip option prefixes that carry no package information and should be skipped.
_PIP_OPTION_PREFIXES: tuple[str, ...] = (
    "-f ",
    "-f\t",
    "--find-links",
    "--extra-index-url",
    "--index-url",
    "-i ",
    "-i\t",
    "--no-index",
    "--trusted-host",
    "--pre",
    "--require-hashes",
    "--constraint",
    "-c ",
    "-c\t",
    "--requirement",
    "-r ",
    "-r\t",
    "--editable",
    "-e ",
    "-e\t",
    "--no-binary",
    "--only-binary",
    "--prefer-binary",
    "-Z",
    "--always-unzip",
)

# ---------------------------------------------------------------------------
# Regex patterns (PEP 508 / PEP 440)
# ---------------------------------------------------------------------------

# Matches a valid PEP 508 package name (hyphens, underscores, dots allowed).
_NAME_RE = re.compile(
    r"^([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?|[A-Za-z0-9])"
)

# Matches the extras bracket immediately after the package name, e.g. [dev,test]
_EXTRAS_RE = re.compile(r"^\[[^\]]*\]")

# Matches one or more PEP 440 version specifiers separated by commas.
# Deliberately permissive: captures everything up to whitespace or a semicolon
# (environment marker delimiter).
_VERSION_SPEC_RE = re.compile(
    r"^"
    r"(?P<spec>"
    r"(?:===|~=|==|!=|<=|>=|<|>)"  # operator
    r"\s*"
    r"[^\s,;]+"                    # version token
    r"(?:\s*,\s*(?:===|~=|==|!=|<=|>=|<|>)\s*[^\s,;]+)*"  # optional further specs
    r")"
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_pip_option_line(stripped: str) -> bool:
    """Return True when *stripped* is a pip option line that has no package name."""
    return any(stripped.startswith(prefix) for prefix in _PIP_OPTION_PREFIXES)


def _strip_inline_comment(text: str) -> str:
    """Remove a trailing ``# …`` inline comment, respecting the PEP 508 rule
    that ``#`` only begins a comment when preceded by whitespace."""
    # Find the first occurrence of whitespace + '#'
    match = re.search(r"\s+#.*$", text)
    if match:
        return text[: match.start()]
    return text


def _parse_dep_string(dep: str, group: str = "default") -> dict | None:
    """Parse a single PEP 508 dependency string into a result dict.

    Returns *None* when *dep* does not look like a valid package specifier
    (so callers can decide to skip it).

    Parameters
    ----------
    dep:
        A single dependency string, already stripped of comments and
        leading/trailing whitespace.
    group:
        The dependency group this entry belongs to.  Use ``"default"`` for
        ``[project.dependencies]`` and the extras key name for entries from
        ``[project.optional-dependencies]``.
    """
    if not dep:
        return None

    remainder = dep.strip()

    # --- Package name -------------------------------------------------------
    name_match = _NAME_RE.match(remainder)
    if not name_match:
        return None
    name = name_match.group(0)
    remainder = remainder[name_match.end():]

    # --- Optional extras bracket, e.g. [security,socks] --------------------
    extras_match = _EXTRAS_RE.match(remainder)
    if extras_match:
        remainder = remainder[extras_match.end():]

    # --- Optional whitespace before version spec ---------------------------
    remainder = remainder.lstrip()

    # --- Version specifier --------------------------------------------------
    version_spec = ""
    spec_match = _VERSION_SPEC_RE.match(remainder)
    if spec_match:
        # Normalise internal whitespace: remove spaces around commas/operators
        raw_spec = spec_match.group("spec")
        # Compact any spaces next to operators and commas
        raw_spec = re.sub(r"\s*,\s*", ",", raw_spec)
        raw_spec = re.sub(r"(===|~=|==|!=|<=|>=|<|>)\s+", r"\1", raw_spec)
        version_spec = raw_spec.strip()
        remainder = remainder[spec_match.end():]

    # --- Environment marker (everything after ';') is silently ignored ------
    # We do not expose markers in the current schema; callers receive the
    # full original_line so they can re-parse if needed.

    return {
        "name": name.lower().replace("_", "-"),
        "version_spec": version_spec,
        "original_line": dep,
        "group": group,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_requirements(filepath: str) -> list[dict]:
    """Parse a *requirements.txt*-style file.

    Each non-blank, non-comment, non-option line is parsed as a PEP 508
    dependency string.  Lines that cannot be parsed (malformed) are stored
    with ``name`` set to the raw text, ``version_spec`` empty, so no
    information is silently discarded.

    Parameters
    ----------
    filepath:
        Absolute or relative path to the requirements file.

    Returns
    -------
    list[dict]
        One dict per recognised dependency.  Every dict contains:

        - ``name``          (str) canonical lower-cased package name
        - ``version_spec``  (str) version constraint or empty string
        - ``original_line`` (str) raw line text from the file
        - ``group``         (str) always ``"default"`` for requirements files

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    OSError
        On other I/O errors.
    """
    results: list[dict] = []

    with open(filepath, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n").rstrip("\r")
            stripped = line.strip()

            # --- Skip blank lines and full-line comments -------------------
            if not stripped or stripped.startswith("#"):
                continue

            # --- Skip pure pip-option lines --------------------------------
            if _is_pip_option_line(stripped):
                continue

            # --- Strip inline comment and re-strip -------------------------
            cleaned = _strip_inline_comment(stripped).strip()
            if not cleaned:
                continue

            # --- Parse ------------------------------------------------------
            entry = _parse_dep_string(cleaned, group="default")
            if entry is None:
                # Unrecognised line: preserve it verbatim so nothing is lost
                entry = {
                    "name": cleaned,
                    "version_spec": "",
                    "original_line": cleaned,
                    "group": "default",
                }

            # Always keep original_line as the cleaned (comment-stripped) form
            # of the source line, which is more useful than the raw file line.
            entry["original_line"] = cleaned
            results.append(entry)

    return results


def parse_pyproject(filepath: str) -> list[dict]:
    """Parse a ``pyproject.toml`` file and extract dependency entries.

    Reads ``[project.dependencies]`` (a list of PEP 508 strings) and every
    group in ``[project.optional-dependencies]`` (a dict mapping group name →
    list of PEP 508 strings).

    Parameters
    ----------
    filepath:
        Absolute or relative path to the ``pyproject.toml`` file.

    Returns
    -------
    list[dict]
        One dict per dependency found.  Every dict contains:

        - ``name``          (str) canonical lower-cased package name
        - ``version_spec``  (str) version constraint or empty string
        - ``original_line`` (str) the raw PEP 508 string from the TOML file
        - ``group``         (str) ``"default"`` for ``[project.dependencies]``
                            or the optional-dependency group name

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ImportError
        If neither ``tomllib`` (Python ≥ 3.11) nor ``tomli`` is available.
    OSError / tomllib.TOMLDecodeError
        On I/O or parse errors.
    """
    # ------------------------------------------------------------------
    # Import tomllib; fall back to the third-party tomli for Python < 3.11
    # ------------------------------------------------------------------
    try:
        import tomllib  # type: ignore[import]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import,no-redef]
        except ImportError as exc:
            raise ImportError(
                "No TOML library found.  Install 'tomli' "
                "(pip install tomli) on Python < 3.11, or upgrade to "
                "Python 3.11+ where 'tomllib' is part of the standard library."
            ) from exc

    with open(filepath, "rb") as fh:
        data = tomllib.load(fh)

    results: list[dict] = []

    project = data.get("project", {})

    # --- [project.dependencies] -------------------------------------------
    core_deps: list[str] = project.get("dependencies", [])
    for dep_str in core_deps:
        dep_str = dep_str.strip()
        if not dep_str:
            continue
        entry = _parse_dep_string(dep_str, group="default")
        if entry is None:
            entry = {
                "name": dep_str,
                "version_spec": "",
                "original_line": dep_str,
                "group": "default",
            }
        entry["original_line"] = dep_str
        results.append(entry)

    # --- [project.optional-dependencies] ---------------------------------
    optional_deps: dict[str, list[str]] = project.get(
        "optional-dependencies", {}
    )
    for group_name, dep_list in optional_deps.items():
        for dep_str in dep_list:
            dep_str = dep_str.strip()
            if not dep_str:
                continue
            entry = _parse_dep_string(dep_str, group=group_name)
            if entry is None:
                entry = {
                    "name": dep_str,
                    "version_spec": "",
                    "original_line": dep_str,
                    "group": group_name,
                }
            entry["original_line"] = dep_str
            results.append(entry)

    return results


# ---------------------------------------------------------------------------
# __main__ — CLI entry point
# ---------------------------------------------------------------------------

def _detect_file_type(filepath: str) -> str:
    """Return ``'toml'`` or ``'requirements'`` based on the file extension."""
    lower = filepath.lower()
    if lower.endswith(".toml"):
        return "toml"
    return "requirements"


def _print_entries(entries: list[dict]) -> None:
    """Print parsed dependency entries in a readable table format."""
    if not entries:
        print("  (no dependencies found)")
        return

    col_name  = 40
    col_spec  = 20
    col_group = 16

    header = (
        f"  {'Name':<{col_name}}  {'Version Spec':<{col_spec}}  "
        f"{'Group':<{col_group}}  Original Line"
    )
    separator = "  " + "-" * (len(header) - 2)

    print(header)
    print(separator)
    for entry in entries:
        name      = entry.get("name", "")
        spec      = entry.get("version_spec", "") or "(none)"
        group     = entry.get("group", "default")
        orig      = entry.get("original_line", "")
        # Truncate the original_line column if very long
        if len(orig) > 55:
            orig = orig[:52] + "..."
        print(
            f"  {name:<{col_name}}  {spec:<{col_spec}}  "
            f"{group:<{col_group}}  {orig}"
        )

    print()
    print(f"  Total: {len(entries)} dependenc{'y' if len(entries) == 1 else 'ies'} parsed.")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.  Returns 0 on success, non-zero on failure."""
    if argv is None:
        argv = sys.argv[1:]

    # ------------------------------------------------------------------
    # Banner
    # ------------------------------------------------------------------
    print("=" * 70)
    print(f"  parse_upstream  v{__version__}")
    print(f"  Python {sys.version}")
    print(f"  Module: {__file__}")
    print("=" * 70)
    print()

    # ------------------------------------------------------------------
    # Resolve the file path: CLI arg → env var → error
    # ------------------------------------------------------------------
    if argv:
        filepath = argv[0]
        source = "command-line argument"
    else:
        filepath = os.environ.get("UPSTREAM_REQUIREMENTS_PATH", "")
        if filepath:
            source = "environment variable UPSTREAM_REQUIREMENTS_PATH"
        else:
            print(
                "ERROR: no file path supplied.\n"
                "\n"
                "Usage:\n"
                "  python parse_upstream.py <path-to-requirements-or-pyproject>\n"
                "\n"
                "  — or —\n"
                "\n"
                "  UPSTREAM_REQUIREMENTS_PATH=<path> python parse_upstream.py",
                file=sys.stderr,
            )
            return 2

    print(f"  File  : {filepath}")
    print(f"  Source: {source}")
    print()

    # ------------------------------------------------------------------
    # Existence check
    # ------------------------------------------------------------------
    if not os.path.isfile(filepath):
        print(
            f"ERROR: file not found or not a regular file: {filepath!r}",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # Parse
    # ------------------------------------------------------------------
    file_type = _detect_file_type(filepath)

    try:
        if file_type == "toml":
            print(f"  Detected file type : pyproject.toml (TOML)")
            print()
            entries = parse_pyproject(filepath)
        else:
            print(f"  Detected file type : requirements.txt")
            print()
            entries = parse_requirements(filepath)
    except ImportError as exc:
        print(f"ERROR (import): {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR (I/O): {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pylint: disable=broad-except
        print(
            f"ERROR ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    print("=" * 70)
    print("  Parsed Dependencies")
    print("=" * 70)
    print()
    _print_entries(entries)
    print()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

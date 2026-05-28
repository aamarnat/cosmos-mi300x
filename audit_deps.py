"""audit_deps.py – Audit Cosmos dependencies for ROCm/MI300X compatibility.

Reads an upstream requirements file, looks up every package in the ROCm
compatibility database, and prints a formatted report to stdout.

Usage (no arguments needed; all inputs come from environment variables or
built-in defaults):

    python audit_deps.py

Environment variables
---------------------
UPSTREAM_REQUIREMENTS
    Path to the requirements file to audit.
    Default: fixtures/cosmos_requirements_sample.txt

Exit codes
----------
0   Audit completed successfully.
1   Fatal error (missing file, parse failure, etc.).
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Script metadata
# ---------------------------------------------------------------------------

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Default configuration (no hardcoded paths – uses a relative default that
# callers can override via the environment variable).
# ---------------------------------------------------------------------------

_DEFAULT_REQUIREMENTS = os.path.join("fixtures", "cosmos_requirements_sample.txt")

# ---------------------------------------------------------------------------
# Column widths for the output table
# ---------------------------------------------------------------------------

_COL_PKG    = 26   # Package
_COL_UPVER  = 18   # Upstream Version
_COL_ROCM   = 28   # ROCm Version / Status
_COL_ACTION = 9    # Action

# Two-space gap between every column pair
_COL_SEP = "  "

# Character used to draw the horizontal separator under the header row
_SEPARATOR_CHAR = "-"


# ---------------------------------------------------------------------------
# Action → human-readable ROCm status helpers
# ---------------------------------------------------------------------------

def _rocm_status(entry: dict) -> str:
    """Return a short ROCm status string for the ROCm Version/Status column."""
    action      = entry.get("action", "keep")
    replacement = entry.get("rocm_replacement")

    if action == "keep":
        return "(use as-is)"
    if action == "skip":
        return "(drop – no ROCm wheel)"
    if action == "replace":
        if replacement:
            return replacement
        return "(replace – see comment)"
    # Fallback: echo the raw action value so unknown actions are visible.
    return action


def _action_label(action: str) -> str:
    """Return an upper-cased action label for the Action column."""
    return action.upper()


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

def _table_header() -> str:
    """Return the formatted header row string."""
    return (
        f"{'Package':<{_COL_PKG}}{_COL_SEP}"
        f"{'Upstream Version':<{_COL_UPVER}}{_COL_SEP}"
        f"{'ROCm Version/Status':<{_COL_ROCM}}{_COL_SEP}"
        f"{'Action':<{_COL_ACTION}}"
    )


def _table_separator(header: str) -> str:
    """Return a separator line the same width as *header*."""
    return _SEPARATOR_CHAR * len(header)


def _table_row(pkg: dict, entry: dict) -> str:
    """Return one formatted data row for *pkg* / *entry*."""
    name         = pkg["name"]
    version_spec = pkg.get("version_spec") or "(any)"
    rocm_status  = _rocm_status(entry)
    action       = _action_label(entry.get("action", "keep"))

    # Truncate overly long values so the table stays readable in narrow terminals.
    if len(name) > _COL_PKG:
        name = name[: _COL_PKG - 1] + "…"
    if len(version_spec) > _COL_UPVER:
        version_spec = version_spec[: _COL_UPVER - 1] + "…"
    if len(rocm_status) > _COL_ROCM:
        rocm_status = rocm_status[: _COL_ROCM - 1] + "…"

    return (
        f"{name:<{_COL_PKG}}{_COL_SEP}"
        f"{version_spec:<{_COL_UPVER}}{_COL_SEP}"
        f"{rocm_status:<{_COL_ROCM}}{_COL_SEP}"
        f"{action:<{_COL_ACTION}}"
    )


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def _print_banner(requirements_path: str) -> None:
    """Print the audit banner (Python version, requirements path)."""
    print("=" * 72)
    print(f"  audit_deps.py  v{__version__}  –  Cosmos ROCm/MI300X Dependency Audit")
    print(f"  Python {sys.version}")
    print(f"  Requirements file : {requirements_path}")
    print("=" * 72)
    print()


# ---------------------------------------------------------------------------
# Core audit pipeline
# ---------------------------------------------------------------------------

def audit(requirements_path: str) -> int:
    """Run the full audit pipeline.

    Parameters
    ----------
    requirements_path:
        Path to the requirements.txt-style file to audit.

    Returns
    -------
    int
        0 on success, 1 on any error.
    """
    # ------------------------------------------------------------------
    # 1. Validate the path before doing any real work.
    # ------------------------------------------------------------------
    if not os.path.isfile(requirements_path):
        print(
            f"ERROR: requirements file not found or not a regular file: "
            f"{requirements_path!r}",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # 2. Import local modules (done here so ImportError surfaces cleanly).
    # ------------------------------------------------------------------
    try:
        import parse_upstream   # noqa: PLC0415
        import rocm_compat_db   # noqa: PLC0415
    except ImportError as exc:
        print(f"ERROR (import): {exc}", file=sys.stderr)
        return 1

    # ------------------------------------------------------------------
    # 3. Parse the upstream requirements file.
    # ------------------------------------------------------------------
    try:
        packages = parse_upstream.parse_requirements(requirements_path)
    except OSError as exc:
        print(f"ERROR (I/O): {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pylint: disable=broad-except
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    if not packages:
        print(
            "WARNING: no packages found in the requirements file.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # 4. Look up each package in the ROCm compatibility database.
    # ------------------------------------------------------------------
    results: list[tuple[dict, dict]] = []
    for pkg in packages:
        try:
            entry = rocm_compat_db.lookup(pkg["name"])
        except Exception as exc:  # pylint: disable=broad-except
            print(
                f"ERROR: lookup failed for package {pkg['name']!r}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        results.append((pkg, entry))

    # ------------------------------------------------------------------
    # 5. Print the formatted table.
    # ------------------------------------------------------------------
    header    = _table_header()
    separator = _table_separator(header)

    print(header)
    print(separator)
    for pkg, entry in results:
        print(_table_row(pkg, entry))
    print()

    # ------------------------------------------------------------------
    # 6. Count actions and print the summary line.
    # ------------------------------------------------------------------
    counts: dict[str, int] = {}
    for _pkg, entry in results:
        action = entry.get("action", "keep")
        counts[action] = counts.get(action, 0) + 1

    n_total   = len(results)
    n_keep    = counts.get("keep",    0)
    n_replace = counts.get("replace", 0)
    n_skip    = counts.get("skip",    0)

    print(
        f"Analyzed {n_total} packages: "
        f"{n_keep} keep, "
        f"{n_replace} replace, "
        f"{n_skip} skip."
    )

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    """Resolve configuration and run the audit.  Returns the exit code."""
    # ----------------------------------------------------------------
    # Print script version — required by team rule; must appear first.
    # ----------------------------------------------------------------
    print(f"audit_deps.py v{__version__}")

    # ----------------------------------------------------------------
    # Resolve the requirements file path (env var → built-in default).
    # ----------------------------------------------------------------
    requirements_path = os.environ.get(
        "UPSTREAM_REQUIREMENTS", _DEFAULT_REQUIREMENTS
    )

    _print_banner(requirements_path)

    # ----------------------------------------------------------------
    # Run the audit; catch any unexpected top-level exception.
    # ----------------------------------------------------------------
    try:
        return audit(requirements_path)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"\nFATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

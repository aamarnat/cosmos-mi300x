#!/usr/bin/env python3
"""
patch_cosmos.py — Source-level patcher for Cosmos 2.5 to run on AMD ROCm / HIP.

Strategy
--------
Walk every .py file under /workspace/Cosmos, apply regex-based substitutions that
replace NVIDIA-specific CUDA idioms with portable torch.device abstractions, and
record every change in a PatchLogger.  Idempotency is guaranteed by the sentinel
comment ``# PATCHED-ROCM`` — any line that already carries the sentinel is skipped.

Patch categories applied (in order per file):
  1. Device string replacement   — apply_device_patches
  2. Import redirection          — apply_import_redirection_patches
  3. Flash Attention fallback    — apply_flash_attention_patches
  4. NCCL / distributed init     — apply_distributed_patches

Run:
    python patch_cosmos.py            # dry-run: prints what would change
    python patch_cosmos.py --apply    # writes changes back to disk
"""

import re
import os
import sys
import argparse
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(message)s",
)
log = logging.getLogger("patch_cosmos")

# ---------------------------------------------------------------------------
# PatchLogger — lightweight record of every substitution applied
# ---------------------------------------------------------------------------

SENTINEL = "# PATCHED-ROCM"


@dataclass
class PatchRecord:
    filepath: str
    line_number: int          # 1-based, approximate (line of first change in block)
    description: str


class PatchLogger:
    """Collect PatchRecord entries and print a human-readable summary.

    Each record is tagged with an optional *category* string so that the
    summary can break down counts by patch category (device, import-redirect,
    flash_attn, distributed, …).
    """

    def __init__(self) -> None:
        self._records: List[PatchRecord] = []

    def record(
        self,
        filepath: str,
        line_number: int,
        description: str,
        category: str = "general",
    ) -> None:
        self._records.append(PatchRecord(filepath, line_number, description))
        log.info("  [PATCH][%s] %s:%d — %s", category, filepath, line_number, description)

    def summary(self) -> None:
        if not self._records:
            print("\n✓ No patches needed — already applied.")
            return

        # Count by category prefix embedded in description or via the category
        # tag.  For backwards compatibility we derive the category from known
        # description keywords.
        category_counts: dict = {}
        for r in self._records:
            desc_lower = r.description.lower()
            if "device" in desc_lower or ".cuda()" in desc_lower or "import torch" in desc_lower:
                cat = "device"
            elif "import-redirect" in desc_lower or "shim" in desc_lower or "te / apex" in desc_lower:
                cat = "import-redirect"
            elif "flash_attn" in desc_lower or "flash attn" in desc_lower:
                cat = "flash_attn"
            elif "nccl" in desc_lower or "backend fallback" in desc_lower or "distributed" in desc_lower:
                cat = "distributed"
            else:
                cat = "other"
            category_counts[cat] = category_counts.get(cat, 0) + 1

        print(f"\n{'='*70}")
        print(f"  Patch summary: {len(self._records)} change(s) applied")
        print(f"{'='*70}")
        # Per-category counts
        _CAT_ORDER = ["device", "import-redirect", "flash_attn", "distributed", "other"]
        for cat in _CAT_ORDER:
            if cat in category_counts:
                print(f"    [{cat}]  {category_counts[cat]} change(s)")
        print(f"  {'─'*66}")
        for r in self._records:
            print(f"  {r.filepath}:{r.line_number}  {r.description}")
        print(f"{'='*70}\n")

    @property
    def records(self) -> List[PatchRecord]:
        return list(self._records)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _approx_line(content: str, match_start: int) -> int:
    """Return the 1-based line number of a character offset within *content*."""
    return content[:match_start].count("\n") + 1


def _already_patched(line: str) -> bool:
    """True if the line already carries the PATCHED-ROCM sentinel."""
    return SENTINEL in line


def _line_contains_sentinel(content: str, match_start: int) -> bool:
    """Check whether the source line that contains *match_start* is already patched."""
    line_start = content.rfind("\n", 0, match_start) + 1
    line_end_nl = content.find("\n", match_start)
    line_end = line_end_nl if line_end_nl != -1 else len(content)
    return SENTINEL in content[line_start:line_end]


# ---------------------------------------------------------------------------
# Patch Category 1 — Device string replacement
# ---------------------------------------------------------------------------

def apply_device_patches(
    filepath: str,
    content: str,
    patch_logger: PatchLogger,
) -> str:
    """
    Replace hard-coded CUDA device strings / method calls with portable
    torch.device abstractions suitable for both ROCm/HIP and CUDA.

    Replacements applied (in order):
      1. torch.device('cuda')  →  torch.device('cuda' if torch.cuda.is_available() else 'cpu')
      2. torch.device("cuda")  →  same (double-quote variant)
      3. .cuda()               →  .to(torch.device('cuda'))   [bare method calls only]
      4. device='cuda'  kwarg  →  device=torch.device('cuda')
      5. device="cuda"  kwarg  →  device=torch.device('cuda')
      6. Prepend `import torch` if torch is now referenced but was not imported.

    Each replacement is guarded so lines already bearing ``# PATCHED-ROCM``
    are untouched (idempotency).
    """
    new_content = content

    # ------------------------------------------------------------------
    # 1 & 2  torch.device('cuda') / torch.device("cuda")
    # ------------------------------------------------------------------

    def _replace_torch_device_cuda(m: re.Match) -> str:  # type: ignore[type-arg]
        """Substitute torch.device('cuda') with a device-aware expression."""
        if _line_contains_sentinel(new_content, m.start()):
            return m.group(0)
        quote = m.group(1)   # captures the quote character used
        replacement = (
            f"torch.device({quote}cuda{quote} if torch.cuda.is_available() else {quote}cpu{quote})"
            f"  {SENTINEL}: device-aware abstraction"
        )
        patch_logger.record(
            filepath,
            _approx_line(new_content, m.start()),
            "torch.device('cuda') → device-aware torch.device()",
        )
        return replacement

    # Pattern: torch.device('cuda') or torch.device("cuda")
    # We must NOT match already-patched lines; the sentinel guard is inside the sub fn.
    pattern_torch_device = re.compile(
        r"""torch\.device\((['"])cuda\1\)"""
    )

    # We apply substitutions iteratively so line-number tracking in the
    # sentinel guard stays consistent.  For simplicity we rebuild
    # new_content after each category of replacement.
    new_content = pattern_torch_device.sub(_replace_torch_device_cuda, new_content)

    # ------------------------------------------------------------------
    # 3  Bare .cuda() method calls
    #    Negative lookbehind: skip if preceded by torch.device(
    #    Negative lookahead:  skip lines already carrying the sentinel
    #    We need to iterate line-by-line to do per-line sentinel checks.
    # ------------------------------------------------------------------

    pattern_bare_cuda = re.compile(
        r"(?<!torch\.device\()\.cuda\(\)"
    )

    def _replace_bare_cuda_line(line: str, lineno: int) -> str:
        if SENTINEL in line:
            return line
        # Guard: don't touch string literals like print(".cuda()")
        # We check if there's an actual attribute-access dot before .cuda()
        new_line, count = pattern_bare_cuda.subn(
            f".to(torch.device('cuda'))  {SENTINEL}: .cuda() → .to() for HIP compat",
            line,
        )
        if count:
            patch_logger.record(
                filepath,
                lineno,
                ".cuda() → .to(torch.device('cuda')) for ROCm/HIP portability",
            )
        return new_line

    lines = new_content.splitlines(keepends=True)
    lines = [
        _replace_bare_cuda_line(line, i + 1)
        for i, line in enumerate(lines)
    ]
    new_content = "".join(lines)

    # ------------------------------------------------------------------
    # 4 & 5  device='cuda' / device="cuda" keyword arguments
    # ------------------------------------------------------------------

    pattern_device_kwarg = re.compile(
        r"""(device\s*=\s*)(['"])cuda\2"""
    )

    def _replace_device_kwarg_line(line: str, lineno: int) -> str:
        if SENTINEL in line:
            return line
        new_line, count = pattern_device_kwarg.subn(
            rf"\g<1>torch.device('cuda')  {SENTINEL}: string→torch.device",
            line,
        )
        if count:
            patch_logger.record(
                filepath,
                lineno,
                "device='cuda' kwarg → device=torch.device('cuda')",
            )
        return new_line

    lines = new_content.splitlines(keepends=True)
    lines = [
        _replace_device_kwarg_line(line, i + 1)
        for i, line in enumerate(lines)
    ]
    new_content = "".join(lines)

    # ------------------------------------------------------------------
    # 6  Ensure `import torch` is present when torch is referenced
    #
    # Idempotency guard: only inject `import torch` when THIS function's
    # own device-patches (steps 1-5) actually modified the content.
    # If new_content == content at this point, none of our patterns fired,
    # so we must NOT add `import torch` just because some other patch
    # category (e.g. flash_attn try/except blocks) already injected
    # torch-referencing lines in a prior run.  That would break
    # idempotency for files that were only flash_attn-patched.
    # ------------------------------------------------------------------

    device_patches_changed = new_content != content

    has_import_torch = bool(
        re.search(r"^\s*import torch\b", new_content, re.MULTILINE)
    )

    # Only add `import torch` when:
    #   a) this function itself made changes (torch references were introduced), AND
    #   b) there is no existing `import torch` statement.
    if device_patches_changed and not has_import_torch:
        # Double-check torch is actually referenced (defensive guard).
        if "torch." in new_content:
            prepend = f"import torch  {SENTINEL}: added for device abstraction\n"
            new_content = prepend + new_content
            patch_logger.record(
                filepath,
                1,
                "Prepended 'import torch' (required for device abstraction patches)",
            )

    return new_content


# ---------------------------------------------------------------------------
# Patch Category 2 — Import redirection for TE / Apex / Megatron
# ---------------------------------------------------------------------------

# Sentinel that guards idempotency for the import-redirect block.
_IMPORT_REDIRECT_SENTINEL = "# PATCHED-ROCM: import-redirect"

# The shim-injection block inserted verbatim near the top of qualifying files.
_IMPORT_REDIRECT_BLOCK = """\
# PATCHED-ROCM: import-redirect — inject ROCm shim modules before real imports
import sys, importlib
try:
    from cosmos_rocm_shim import transformer_engine as _te_shim
    sys.modules.setdefault('transformer_engine', _te_shim)
    for _submod in ['transformer_engine.pytorch', 'transformer_engine.pytorch.attention',
                    'transformer_engine.pytorch.transformer', 'transformer_engine.pytorch.module']:
        sys.modules.setdefault(_submod, importlib.import_module(_submod.replace('transformer_engine', 'cosmos_rocm_shim.transformer_engine', 1)))
except ImportError:
    pass  # shim not installed, proceed with real TE
try:
    from cosmos_rocm_shim import apex as _apex_shim
    sys.modules.setdefault('apex', _apex_shim)
    sys.modules.setdefault('apex.normalization', importlib.import_module('cosmos_rocm_shim.apex.normalization'))
    sys.modules.setdefault('apex.optimizers', importlib.import_module('cosmos_rocm_shim.apex.optimizers'))
except ImportError:
    pass
try:
    from cosmos_rocm_shim import megatron as _meg_shim
    sys.modules.setdefault('megatron', _meg_shim)
    sys.modules.setdefault('megatron.core', importlib.import_module('cosmos_rocm_shim.megatron.core'))
except ImportError:
    pass
"""

# Patterns whose presence in a file triggers injection of the redirect block.
_REDIRECT_TRIGGER_PATTERNS: List[re.Pattern] = [  # type: ignore[type-arg]
    re.compile(r"^\s*(import|from)\s+transformer_engine\b", re.MULTILINE),
    re.compile(r"^\s*(import|from)\s+apex\b", re.MULTILINE),
    re.compile(r"^\s*(import|from)\s+megatron\b", re.MULTILINE),
]

# os.sep-normalised suffix that identifies the Cosmos package entry point.
_COSMOS_INIT_SUFFIX = os.path.join("Cosmos", "__init__.py")


def _needs_redirect(filepath: str, content: str) -> bool:
    """Return True if *filepath* should receive the import-redirect block.

    A file qualifies when it:
      * imports transformer_engine, apex, or megatron, **or**
      * is the Cosmos package entry point (``Cosmos/__init__.py``).
    """
    # Normalise path separators for a reliable suffix check.
    normalised = os.path.normpath(filepath)
    if normalised.endswith(_COSMOS_INIT_SUFFIX):
        return True
    return any(pat.search(content) for pat in _REDIRECT_TRIGGER_PATTERNS)


def _insertion_point(content: str) -> int:
    """Return the character offset at which to insert the redirect block.

    Rules (applied in order):
      1. Skip past a leading ``#!/…`` shebang line (if present).
      2. Skip past any existing ``import sys`` line (to avoid duplicating it).
      3. Return the offset of the start of the next line.

    The result is always the beginning of a line (i.e. right after a ``\\n``
    or at position 0 when the file is empty).
    """
    lines = content.splitlines(keepends=True)
    insert_after = 0  # index of the last line we want to appear *before* the block

    # Rule 1: shebang on the very first line.
    if lines and lines[0].startswith("#!"):
        insert_after = 1

    # Rule 2: ``import sys`` anywhere in the first ~20 lines following the shebang.
    #         We limit the look-ahead so we don't accidentally skip deep into the file.
    search_limit = min(insert_after + 20, len(lines))
    for i in range(insert_after, search_limit):
        if re.match(r"^\s*import\s+sys\b", lines[i]):
            insert_after = i + 1
            break

    # Convert line index → character offset.
    return sum(len(l) for l in lines[:insert_after])


def apply_import_redirection_patches(
    filepath: str,
    content: str,
    patch_logger: PatchLogger,
) -> str:
    """Prepend the ROCm shim-injection block to files that import TE/Apex/Megatron.

    Idempotency: if ``_IMPORT_REDIRECT_SENTINEL`` is already present anywhere
    in *content* the function returns *content* unchanged.

    The block is inserted:
      * after a ``#!/…`` shebang (if one exists), and
      * after an existing ``import sys`` line (to avoid duplicate imports),
      * before everything else.

    A ``PatchRecord`` is emitted for every file that receives the block,
    reporting the 1-based line number of insertion and a short description.
    """
    # --- Idempotency guard ---------------------------------------------------
    if _IMPORT_REDIRECT_SENTINEL in content:
        return content

    # --- Trigger check -------------------------------------------------------
    if not _needs_redirect(filepath, content):
        return content

    # --- Locate insertion point ----------------------------------------------
    offset = _insertion_point(content)

    # --- Build new content ---------------------------------------------------
    # Ensure there is a blank line between the injected block and whatever
    # follows, for readability.  We also need a trailing newline on the block
    # itself (already present in _IMPORT_REDIRECT_BLOCK).
    separator = "\n" if (offset > 0 and not content[offset - 1:offset] == "\n") else ""
    new_content = (
        content[:offset]
        + separator
        + _IMPORT_REDIRECT_BLOCK
        + content[offset:]
    )

    # --- Compute 1-based line number of the insertion ------------------------
    insert_line = content[:offset].count("\n") + 1

    # --- Log -----------------------------------------------------------------
    patch_logger.record(
        filepath,
        insert_line,
        "Inserted ROCm shim import-redirect block (TE / Apex / Megatron)",
    )

    return new_content


# Alias so callers can use either the old internal name or the public name from
# the task specification.
apply_import_patches = apply_import_redirection_patches


# ---------------------------------------------------------------------------
# Patch Category 3 — (stub, not yet implemented)
# ---------------------------------------------------------------------------

def apply_kernel_patches(
    filepath: str,
    content: str,
    patch_logger: PatchLogger,
) -> str:
    """
    Replace custom CUDA kernel invocations with Triton / PyTorch-native
    equivalents.  **Not yet implemented — stub.**
    """
    pass  # noqa: PIE790


# ---------------------------------------------------------------------------
# Patch Category 4 — Flash Attention fallback
# ---------------------------------------------------------------------------

# Sentinel used to detect an already-patched flash_attn import block.
_FLASH_ATTN_SENTINEL = "# PATCHED-ROCM: flash_attn fallback"

# Match bare `import flash_attn` (possibly aliased).
_RE_IMPORT_FLASH_ATTN = re.compile(
    r"^(?P<indent>[ \t]*)import flash_attn(?P<alias>\s+as\s+\w+)?\s*$",
    re.MULTILINE,
)

# Match `from flash_attn import name1, name2, …`
# Group 1: leading indent; Group 2: submodule path (may be empty string);
# Group 3: comma-separated names.
_RE_FROM_FLASH_ATTN = re.compile(
    r"^(?P<indent>[ \t]*)from flash_attn(?P<submod>(?:\.\w+)*)\s+import\s+(?P<names>[^\\\n]+?)\s*$",
    re.MULTILINE,
)


def _build_try_block_for_name(
    name: str,
    indent: str,
    submod: str,
) -> str:
    """Return a try/except block for a single flash_attn imported name.

    Parameters
    ----------
    name:
        The imported symbol, e.g. ``flash_attn_func`` or ``flash_attn_varlen_func``.
        May carry an ``as alias`` suffix.
    indent:
        Leading whitespace to prepend to every line.
    submod:
        The dotted submodule suffix, e.g. ``""`` or ``".ops.triton_ops"``.
    """
    # Separate 'real_name' from optional 'as alias'
    alias_match = re.match(r"^(\w+)\s+as\s+(\w+)$", name.strip())
    if alias_match:
        real_name = alias_match.group(1)
        bound_name = alias_match.group(2)
    else:
        real_name = name.strip()
        bound_name = real_name

    original_import = f"from flash_attn{submod} import {name.strip()}"

    if real_name == "flash_attn_varlen_func":
        # Varlen has no clean SDPA equivalent — provide a stub raiser.
        fallback_lines = (
            f"{indent}    def {bound_name}(*args, **kwargs):\n"
            f"{indent}        # PATCHED-ROCM: stub fallback — no varlen support via SDPA\n"
            f"{indent}        raise NotImplementedError(\n"
            f"{indent}            'flash_attn_varlen_func not available on ROCm; use SDPA path'\n"
            f"{indent}        )\n"
        )
    else:
        # General case: alias to scaled_dot_product_attention.
        fallback_lines = (
            f"{indent}    from torch.nn.functional import "
            f"scaled_dot_product_attention as {bound_name}\n"
        )

    block = (
        f"{indent}{_FLASH_ATTN_SENTINEL}\n"
        f"{indent}try:\n"
        f"{indent}    {original_import}\n"
        f"{indent}except ImportError:\n"
        f"{fallback_lines}"
    )
    return block


def _is_inside_try(lines: List[str], line_index: int) -> bool:
    """Return True if the line at *line_index* is already preceded by ``try:``
    within the two lines immediately above it (ignoring blank lines).

    We look backwards through non-blank lines; if the first non-blank line
    we encounter is ``try:`` (possibly with leading indent) we return True.
    """
    seen = 0
    for i in range(line_index - 1, max(line_index - 5, -1), -1):
        stripped = lines[i].rstrip()
        if not stripped:
            continue  # skip blank lines
        seen += 1
        if re.match(r"^\s*try\s*:\s*$", stripped):
            return True
        if seen >= 2:
            break
    return False


def apply_flash_attention_patches(
    filepath: str,
    content: str,
    patch_logger: PatchLogger,
) -> str:
    """Wrap flash_attn imports in try/except blocks with SDPA / stub fallbacks.

    Patch logic
    -----------
    * Scans for ``from flash_attn… import …`` and ``import flash_attn`` lines.
    * Skips lines that already carry ``_FLASH_ATTN_SENTINEL`` anywhere in the
      file (file-level idempotency guard) **or** that are already inside a
      ``try:`` block (line-level guard, checked within the 2 preceding
      non-blank lines).
    * Splits multi-name ``from … import a, b, c`` into one try/except block
      per name so that each fallback can be tailored individually.
    * For ``flash_attn_varlen_func``: the except branch defines a stub
      function that raises ``NotImplementedError``.
    * For every other name: the except branch aliases
      ``torch.nn.functional.scaled_dot_product_attention`` to that name.
    * For bare ``import flash_attn``: wraps the whole statement in a
      try/except that silently passes on ImportError.
    * Logs every replacement with filename, line number, and a description.

    Idempotency
    -----------
    If ``_FLASH_ATTN_SENTINEL`` is already present anywhere in *content* the
    function returns *content* unchanged.  This covers the case where the
    patcher is run twice on the same file.
    """
    # --- File-level idempotency guard ----------------------------------------
    if _FLASH_ATTN_SENTINEL in content:
        return content

    # Work line-by-line so we can do look-behind (is-inside-try) cheaply.
    lines = content.splitlines(keepends=True)
    output_lines: List[str] = []
    changed = False

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.rstrip("\n\r")

        # ------------------------------------------------------------------ #
        # Case A: `from flash_attn… import name1, name2, …`                  #
        # ------------------------------------------------------------------ #
        m_from = _RE_FROM_FLASH_ATTN.match(stripped)
        if m_from:
            if _is_inside_try(lines, i):
                # Already guarded — leave untouched.
                output_lines.append(raw_line)
                i += 1
                continue

            indent = m_from.group("indent")
            submod = m_from.group("submod")  # e.g. "" or ".ops.triton_ops"
            names_raw = m_from.group("names")

            # Split on commas (handles 'name', 'name as alias', etc.)
            names = [n.strip() for n in names_raw.split(",") if n.strip()]

            lineno = i + 1  # 1-based
            replacement_lines: List[str] = []
            for name in names:
                block = _build_try_block_for_name(name, indent, submod)
                replacement_lines.append(block)
                # Preserve trailing newline between blocks
                if not block.endswith("\n"):
                    replacement_lines.append("\n")

            replacement_text = "\n".join(replacement_lines)
            # Ensure a trailing newline for the whole replacement chunk.
            if not replacement_text.endswith("\n"):
                replacement_text += "\n"

            output_lines.append(replacement_text)
            changed = True

            desc = (
                f"flash_attn import ({', '.join(names)}) "
                f"→ try/except with SDPA/stub fallback"
            )
            patch_logger.record(filepath, lineno, desc)
            i += 1
            continue

        # ------------------------------------------------------------------ #
        # Case B: `import flash_attn [as alias]`                              #
        # ------------------------------------------------------------------ #
        m_bare = _RE_IMPORT_FLASH_ATTN.match(stripped)
        if m_bare:
            if _is_inside_try(lines, i):
                output_lines.append(raw_line)
                i += 1
                continue

            indent = m_bare.group("indent")
            alias_part = m_bare.group("alias") or ""
            lineno = i + 1

            block = (
                f"{indent}{_FLASH_ATTN_SENTINEL}\n"
                f"{indent}try:\n"
                f"{indent}    import flash_attn{alias_part}\n"
                f"{indent}except ImportError:\n"
                f"{indent}    pass  # flash_attn unavailable on ROCm; "
                f"use SDPA paths directly\n"
            )
            if not block.endswith("\n"):
                block += "\n"

            output_lines.append(block)
            changed = True
            patch_logger.record(
                filepath,
                lineno,
                f"import flash_attn → try/except (ImportError → pass)",
            )
            i += 1
            continue

        # ------------------------------------------------------------------ #
        # Default: emit line unchanged                                         #
        # ------------------------------------------------------------------ #
        output_lines.append(raw_line)
        i += 1

    if not changed:
        return content

    return "".join(output_lines)


# ---------------------------------------------------------------------------
# Patch Category 4 — NCCL / distributed init backend fallback
# ---------------------------------------------------------------------------

# Sentinel specific to the distributed / NCCL patch category.
_NCCL_SENTINEL = "# PATCHED-ROCM: backend fallback for non-NCCL systems"

# ---------------------------------------------------------------------------
# Regex patterns that identify init_process_group calls with a hardcoded
# 'nccl' backend.  We cover:
#
#   a) Keyword argument with single quotes:
#        [dist.|torch.distributed.]init_process_group(backend='nccl'
#   b) Keyword argument with double quotes:
#        [dist.|torch.distributed.]init_process_group(backend="nccl"
#   c) Positional first argument (single quotes only — double-quote variant
#      handled by the same pattern group):
#        [dist.|torch.distributed.]init_process_group('nccl'
#        [dist.|torch.distributed.]init_process_group("nccl"
#
# Each pattern captures:
#   Group "prefix"  — everything before the nccl token (including the quote)
#   Group "q"       — the quote character (' or ")
#
# The replacement appends  ` if torch.cuda.is_available() else 'gloo'`
# (using the same quote char) directly after the matched 'nccl'/"nccl" token,
# while leaving the rest of the argument list unchanged.
# ---------------------------------------------------------------------------

_NCCL_PATTERNS: List[Tuple[re.Pattern, str]] = [  # type: ignore[type-arg]
    # -----------------------------------------------------------------------
    # Keyword: backend='nccl'  /  backend="nccl"
    # -----------------------------------------------------------------------
    (
        re.compile(
            r"(?P<prefix>(?:dist\.|torch\.distributed\.)?init_process_group\s*\("
            r"(?:[^)]*?,\s*)?backend\s*=\s*)"
            r"(?P<q>['\"])nccl(?P=q)"
        ),
        "backend='nccl' (keyword) → backend='nccl' if torch.cuda.is_available() else 'gloo'",
    ),
    # -----------------------------------------------------------------------
    # Positional first argument: init_process_group('nccl'  /  ("nccl"
    # -----------------------------------------------------------------------
    (
        re.compile(
            r"(?P<prefix>(?:dist\.|torch\.distributed\.)?init_process_group\s*\()"
            r"(?P<q>['\"])nccl(?P=q)"
        ),
        "init_process_group('nccl') (positional) → with gloo fallback",
    ),
]


def _ensure_import_torch(content: str, filepath: str, patch_logger: PatchLogger) -> str:
    """Prepend ``import torch`` if *content* references ``torch.`` but has no import."""
    has_import = bool(re.search(r"^\s*import torch\b", content, re.MULTILINE))
    if has_import:
        return content
    # Only prepend if torch is actually referenced in the (already-modified) content.
    if "torch." not in content:
        return content
    prepend = f"import torch  {SENTINEL}: added for torch.cuda.is_available() call\n"
    patch_logger.record(
        filepath,
        1,
        "Prepended 'import torch' (required for torch.cuda.is_available() in NCCL fallback)",
        category="distributed",
    )
    return prepend + content


def apply_distributed_patches(
    filepath: str,
    content: str,
    patch_logger: PatchLogger,
) -> str:
    """Replace hardcoded ``'nccl'`` backend in ``init_process_group`` calls
    with a runtime fallback to ``'gloo'`` when CUDA is unavailable.

    Transformations
    ---------------
    For every matching line (not already bearing ``_NCCL_SENTINEL``):

    * ``init_process_group(backend='nccl'``
      → ``init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo'``

    * ``init_process_group(backend="nccl"``  (double-quote variant — same result)

    * ``init_process_group('nccl'``  (positional first-arg variant)
      → ``init_process_group('nccl' if torch.cuda.is_available() else 'gloo'``

    Prefixes ``dist.`` and ``torch.distributed.`` are also matched.

    Each changed line receives the trailing sentinel comment
    ``# PATCHED-ROCM: backend fallback for non-NCCL systems``.

    Idempotency
    -----------
    Lines already containing ``_NCCL_SENTINEL`` are left untouched.
    The function is safe to run repeatedly on the same content.

    Import guard
    ------------
    If any replacement introduces a ``torch.cuda.is_available()`` call and
    ``import torch`` is not yet present, it is prepended to the file.

    Parameters
    ----------
    filepath:
        Source path used only for logging; the file is not read here.
    content:
        Full text of the Python source file.
    patch_logger:
        Accumulates ``PatchRecord`` entries for every change made.

    Returns
    -------
    str
        Patched content (or the original *content* if nothing changed).
    """
    lines = content.splitlines(keepends=True)
    output_lines: List[str] = []
    any_changed = False

    for lineno_0based, raw_line in enumerate(lines):
        lineno = lineno_0based + 1  # 1-based for human-readable logging

        # ── Idempotency guard ────────────────────────────────────────────────
        if _NCCL_SENTINEL in raw_line:
            output_lines.append(raw_line)
            continue

        # ── Try each pattern in turn; stop at first match ────────────────────
        new_line = raw_line
        matched = False
        for pattern, desc_template in _NCCL_PATTERNS:
            m = pattern.search(new_line)
            if not m:
                continue

            q = m.group("q")  # the quote character used in the original source
            prefix = m.group("prefix")

            # Build the replacement:
            #   <prefix><q>nccl<q> if torch.cuda.is_available() else <q>gloo<q>
            # We replace only the matched span so the rest of the line (closing
            # paren, other kwargs, trailing comments, …) is preserved verbatim.
            fallback_expr = (
                f"{prefix}{q}nccl{q}"
                f" if torch.cuda.is_available() else {q}gloo{q}"
            )
            new_line = new_line[: m.start()] + fallback_expr + new_line[m.end() :]

            # Append the sentinel, preserving any existing trailing newline.
            stripped_of_newline = new_line.rstrip("\n\r")
            trailing = new_line[len(stripped_of_newline):]  # '\n' or '\r\n' or ''
            new_line = f"{stripped_of_newline}  {_NCCL_SENTINEL}{trailing}"

            patch_logger.record(
                filepath,
                lineno,
                f"init_process_group: {desc_template}",
                category="distributed",
            )
            matched = True
            break  # one change per line is sufficient

        output_lines.append(new_line)
        if matched:
            any_changed = True

    if not any_changed:
        return content

    new_content = "".join(output_lines)

    # ── Ensure `import torch` is present for torch.cuda.is_available() ──────
    new_content = _ensure_import_torch(new_content, filepath, patch_logger)

    return new_content


# ---------------------------------------------------------------------------
# Per-file orchestration
# ---------------------------------------------------------------------------

def patch_file(
    filepath: str,
    patch_logger: PatchLogger,
    apply: bool = False,
) -> None:
    """
    Read *filepath*, apply all patch categories in sequence, and either
    write the result back (if *apply* is True) or log what would change.
    """
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
            original = fh.read()
    except OSError as exc:
        log.warning("Cannot read %s: %s", filepath, exc)
        return

    content = original

    # Apply all four patch categories in sequence.
    # Each function returns the (possibly modified) content string.
    # Category 1 — device string replacement
    content = apply_device_patches(filepath, content, patch_logger) or content
    # Category 2 — import redirection (TE / Apex / Megatron shims)
    content = apply_import_redirection_patches(filepath, content, patch_logger) or content
    # Category 3 — Flash Attention try/except fallback
    content = apply_flash_attention_patches(filepath, content, patch_logger) or content
    # Category 4 — NCCL / distributed init backend fallback
    content = apply_distributed_patches(filepath, content, patch_logger) or content

    if content == original:
        log.debug("No changes: %s", filepath)
        return

    if apply:
        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(content)
            log.info("Wrote patched file: %s", filepath)
        except OSError as exc:
            log.error("Cannot write %s: %s", filepath, exc)
    else:
        log.info("[DRY-RUN] Would patch: %s", filepath)


# ---------------------------------------------------------------------------
# Directory walker
# ---------------------------------------------------------------------------

def walk_cosmos(
    cosmos_root: str,
    patch_logger: PatchLogger,
    apply: bool = False,
) -> None:
    """
    Recursively walk *cosmos_root*, visiting every .py file and calling
    patch_file on each.
    """
    try:
        if not os.path.isdir(cosmos_root):
            log.error(
                "Cosmos root directory not found: %s  (skipping)", cosmos_root
            )
            return
    except OSError as exc:
        log.error("Error accessing %s: %s  (skipping)", cosmos_root, exc)
        return

    py_files_found = 0
    for dirpath, dirnames, filenames in os.walk(cosmos_root):
        # Skip hidden directories and __pycache__
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d != "__pycache__"
        ]
        for filename in filenames:
            if filename.endswith(".py"):
                py_files_found += 1
                full_path = os.path.join(dirpath, filename)
                patch_file(full_path, patch_logger, apply=apply)

    if py_files_found == 0:
        log.warning("No .py files found under %s", cosmos_root)
    else:
        log.info("Scanned %d .py file(s) under %s", py_files_found, cosmos_root)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch Cosmos 2.5 source to run on AMD ROCm / HIP."
    )
    parser.add_argument(
        "--cosmos-root",
        default="/workspace/Cosmos",
        help="Path to the Cosmos source tree (default: /workspace/Cosmos).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help=(
            "Write patched files back to disk.  "
            "Without this flag the script runs in dry-run mode and only "
            "reports what it *would* change."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    mode = "APPLY" if args.apply else "DRY-RUN"
    log.info("patch_cosmos.py  —  mode=%s  cosmos_root=%s", mode, args.cosmos_root)
    log.info(
        "  Patch categories: "
        "(1) device  (2) import-redirect  (3) flash_attn  (4) distributed/NCCL"
    )
    if not args.apply:
        log.info(
            "  (Pass --apply to write changes.  "
            "Lines with '%s' are already patched and will be skipped.)",
            SENTINEL,
        )

    patch_logger = PatchLogger()
    walk_cosmos(args.cosmos_root, patch_logger, apply=args.apply)
    patch_logger.summary()


if __name__ == "__main__":
    main()

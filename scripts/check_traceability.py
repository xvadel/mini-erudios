#!/usr/bin/env python3
"""
scripts/check_traceability.py

Parses the traceability matrices in docs/mini/llm/README.md and
docs/mini/irs/README.md and fails (exit 1) if any row marked "done"
or "justified":

  1. Has no backtick-quoted path in the "Files (paths)" column.
  2. Has no backtick-quoted path in the "Tests" column.
  3. References a backtick-quoted path in "Evidence (results/plot/trace)"
     that does not exist on disk.
  4. References a backtick-quoted path in "Files (paths)" or "Tests"
     that does not exist on disk.

Status semantics:
  todo      — work not yet done; no path checks.
  done      — fully implemented; all file/test/evidence paths must exist.
  justified — intentionally not implemented; the referenced path in
              "Files (paths)" must exist and explain the decision.

Usage:
    uv run python scripts/check_traceability.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
MATRIX_FILES = [
    REPO_ROOT / "docs" / "mini" / "llm" / "README.md",
    REPO_ROOT / "docs" / "mini" / "irs" / "README.md",
]

# Column indices (0-based) in the pipe-delimited table
COL_MODULE = 0
COL_CONCEPT = 1
COL_HOW = 2
COL_FILES = 3
COL_TESTS = 4
COL_EVIDENCE = 5
COL_DEMO = 6
COL_EXPLANATION = 7
COL_STATUS = 8  # appended by us as the 9th column

_TODO_SENTINEL = "todo"
_DONE_SENTINEL = "done"
_JUSTIFIED_SENTINEL = "justified"

_PATH_RE = re.compile(r"`([^`]+)`")


def parse_table(md_path: Path) -> list[dict]:
    """Return a list of row-dicts from the first markdown table found in *md_path*."""
    rows: list[dict] = []
    header: list[str] = []
    in_table = False

    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            if in_table:
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        # Skip separator rows (---|---|...)
        if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
            continue
        if not header:
            header = cells
            in_table = True
        else:
            row = dict(zip(header, cells, strict=False))
            rows.append(row)

    return rows


def extract_paths(cell: str) -> list[str]:
    """Extract backtick-quoted paths from a table cell."""
    return _PATH_RE.findall(cell)


def check_matrix(md_path: Path) -> list[str]:
    """Return a list of error messages for *md_path*.

    Rules enforced:
    - For rows with Status == "done":
        "Files (paths)" must contain at least one backtick-quoted path, and every
        such path must exist on disk.
        "Tests" must contain at least one backtick-quoted path, and every such
        path must exist on disk.
        Every backtick-quoted path in "Evidence (results/plot/trace)" must exist.
    - For rows with Status == "justified":
        "Files (paths)" must contain at least one backtick-quoted path (the
        justification document), and every such path must exist on disk.
        "Tests" column is not required (concept intentionally not implemented).
        Every backtick-quoted path in "Evidence (results/plot/trace)" must exist.
    """
    if not md_path.exists():
        return [f"Matrix file missing: {md_path}"]

    errors: list[str] = []
    rows = parse_table(md_path)

    for row in rows:
        status = row.get("Status", "").strip().lower()
        if status not in (_DONE_SENTINEL, _JUSTIFIED_SENTINEL):
            continue

        concept = row.get("Concept", "?")
        rel = md_path.relative_to(REPO_ROOT)

        if status == _DONE_SENTINEL:
            # --- Files and Tests: must be non-empty AND all paths must exist ---
            for col_key in ("Files (paths)", "Tests"):
                cell = row.get(col_key, "")
                paths = extract_paths(cell)
                if not paths:
                    errors.append(
                        f"[{rel}] Concept '{concept}' — {col_key}: "
                        f"done row must contain at least one backtick-quoted path"
                    )
                for rel_path in paths:
                    abs_path = REPO_ROOT / rel_path
                    if not abs_path.exists():
                        errors.append(
                            f"[{rel}] Concept '{concept}' — {col_key}: "
                            f"path not found: {rel_path}"
                        )
        elif status == _JUSTIFIED_SENTINEL:
            # --- Files only: the justification document must exist ---
            cell = row.get("Files (paths)", "")
            paths = extract_paths(cell)
            if not paths:
                errors.append(
                    f"[{rel}] Concept '{concept}' — Files (paths): "
                    f"justified row must reference the justification document"
                )
            for rel_path in paths:
                abs_path = REPO_ROOT / rel_path
                if not abs_path.exists():
                    errors.append(
                        f"[{rel}] Concept '{concept}' — Files (paths): "
                        f"justification path not found: {rel_path}"
                    )

        # --- Evidence: every path listed must exist (both done and justified) ---
        evidence_cell = row.get("Evidence (results/plot/trace)", "")
        for rel_path in extract_paths(evidence_cell):
            abs_path = REPO_ROOT / rel_path
            if not abs_path.exists():
                errors.append(
                    f"[{rel}] Concept '{concept}' — Evidence: "
                    f"path not found: {rel_path}"
                )

    return errors


def main() -> int:
    all_errors: list[str] = []

    for matrix in MATRIX_FILES:
        all_errors.extend(check_matrix(matrix))

    if all_errors:
        print("[FAIL] Traceability check FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    print(f"[PASS] Traceability check passed ({len(MATRIX_FILES)} matrices, 0 missing paths).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

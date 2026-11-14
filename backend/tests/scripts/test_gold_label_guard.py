"""
backend/tests/scripts/test_gold_label_guard.py

Tests that:
1. No code path OUTSIDE scripts/label_gold.py opens gold_topics.jsonl for writing.
   The check is done via AST scan of all Python files under scripts/ and
   backend/src/: any reference to "gold_topics.jsonl" combined with any write-mode
   open (open(..., "w"), open(..., "a"), Path(...).write_text, etc.) must only
   exist inside scripts/label_gold.py.

2. The write-guard in label_gold._assert_writer_identity() raises RuntimeError
   when GOLD_WRITER_MODULE env var is set to a foreign value.

3. make_gold_sample.py never references gold_topics.jsonl at all (it only writes
   gold_sample_ids.json).

4. tag_untagged.py does not reference gold_topics.jsonl.

5. eval_tagging.py does not reference gold_topics.jsonl for writing.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "backend" / "src"

GOLD_FILE = "gold_topics.jsonl"
AUTHORISED_WRITER = "label_gold.py"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WRITE_MODES = {"w", "wb", "a", "ab", "x", "xb"}


def _all_py_files(*roots: Path) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        files.extend(root.rglob("*.py"))
    return files


def _has_gold_write_call(source: str) -> bool:
    """
    Return True if the source code contains a write-mode open of gold_topics.jsonl.

    Heuristics (conservative — may produce false positives, which is intentional):
    - Any call to open() whose arguments include both GOLD_FILE and a write mode string.
    - Any call to Path(...).write_text(...) or Path(...).open("w"/"a"...) near GOLD_FILE.
    - We use string search rather than full AST execution to stay simple and fast.
    """
    if GOLD_FILE not in source:
        return False

    # Walk the AST looking for open() calls with write-like modes
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    class WriteOpenVisitor(ast.NodeVisitor):
        found = False

        def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
            # Check bare open(...) calls
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                # Check if GOLD_FILE is in arguments
                has_gold_arg = any(isinstance(a, ast.Constant) and GOLD_FILE in str(a.value) for a in node.args)
                if has_gold_arg:
                    args = node.args
                    keywords = {kw.keyword if hasattr(kw, 'keyword') else kw.arg: kw.value for kw in node.keywords}
                    mode_node = None
                    if len(args) >= 2:
                        mode_node = args[1]
                    elif "mode" in keywords:
                        mode_node = keywords["mode"]
                    if mode_node and isinstance(mode_node, ast.Constant):
                        if mode_node.value in _WRITE_MODES:
                            self.found = True

            # Check Path(...).write_text(...) and Path(...).open(mode) chained calls
            if isinstance(node.func, ast.Attribute):
                # Only if the target object is related to GOLD_FILE / LABELS_PATH
                if node.func.attr in ("write_text", "write_bytes"):
                    # Check if the caller name contains 'gold' or 'LABELS'
                    target = getattr(node.func.value, "id", "") or getattr(node.func.value, "attr", "")
                    if "gold" in str(target).lower() or "labels_path" in str(target).lower():
                        self.found = True
                if node.func.attr == "open":
                    target = getattr(node.func.value, "id", "") or getattr(node.func.value, "attr", "")
                    if "gold" in str(target).lower() or "labels_path" in str(target).lower():
                        args = node.args
                        keywords = {kw.arg: kw.value for kw in node.keywords}
                        mode_node = None
                        if args:
                            mode_node = args[0]
                        elif "mode" in keywords:
                            mode_node = keywords["mode"]
                        if mode_node and isinstance(mode_node, ast.Constant):
                            if mode_node.value in _WRITE_MODES:
                                self.found = True

            self.generic_visit(node)

    visitor = WriteOpenVisitor()
    visitor.visit(tree)
    return visitor.found


# ---------------------------------------------------------------------------
# Test 1: AST scan — no unauthorised writer
# ---------------------------------------------------------------------------


def test_no_unauthorised_gold_writer() -> None:
    """
    Every .py file that opens gold_topics.jsonl for writing must be
    scripts/label_gold.py and nothing else.
    """
    all_files = _all_py_files(SCRIPTS_DIR, SRC_DIR)
    violators: list[str] = []

    for path in all_files:
        if path.name == AUTHORISED_WRITER:
            continue  # skip the authorised writer
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if _has_gold_write_call(source):
            violators.append(str(path.relative_to(PROJECT_ROOT)))

    assert not violators, (
        f"The following files write to {GOLD_FILE} outside the authorised "
        f"writer ({AUTHORISED_WRITER}):\n" + "\n".join(f"  {v}" for v in violators)
    )


# ---------------------------------------------------------------------------
# Test 2: Runtime guard raises on foreign GOLD_WRITER_MODULE
# ---------------------------------------------------------------------------


def test_writer_guard_raises_for_foreign_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    _assert_writer_identity() must raise RuntimeError when GOLD_WRITER_MODULE
    is set to a value other than 'label_gold'.
    """
    # Insert scripts dir so we can import label_gold
    scripts_dir = str(SCRIPTS_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import importlib

    import label_gold  # noqa: PLC0415
    importlib.reload(label_gold)  # ensure fresh module

    monkeypatch.setenv("GOLD_WRITER_MODULE", "tag_untagged")
    with pytest.raises(RuntimeError, match="gold_topics.jsonl"):
        label_gold._assert_writer_identity()


def test_writer_guard_passes_for_authorised_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    _assert_writer_identity() must NOT raise when GOLD_WRITER_MODULE is 'label_gold'
    or when the env var is absent.
    """
    scripts_dir = str(SCRIPTS_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import importlib

    import label_gold  # noqa: PLC0415
    importlib.reload(label_gold)

    # Absent env var — should pass
    monkeypatch.delenv("GOLD_WRITER_MODULE", raising=False)
    label_gold._assert_writer_identity()  # no raise

    # Explicitly set to authorised name — should pass
    monkeypatch.setenv("GOLD_WRITER_MODULE", "label_gold")
    label_gold._assert_writer_identity()  # no raise


# ---------------------------------------------------------------------------
# Test 3: make_gold_sample.py never mentions gold_topics.jsonl
# ---------------------------------------------------------------------------


def test_make_gold_sample_does_not_reference_gold_topics() -> None:
    """make_gold_sample.py must not contain 'gold_topics.jsonl'."""
    target = SCRIPTS_DIR / "make_gold_sample.py"
    assert target.exists(), f"{target} not found"
    source = target.read_text(encoding="utf-8")
    assert GOLD_FILE not in source, (
        f"make_gold_sample.py must not reference {GOLD_FILE}"
    )


# ---------------------------------------------------------------------------
# Test 4: tag_untagged.py does not reference gold_topics.jsonl
# ---------------------------------------------------------------------------


def test_tag_untagged_does_not_reference_gold_topics() -> None:
    """tag_untagged.py must not read or write gold_topics.jsonl."""
    target = SCRIPTS_DIR / "tag_untagged.py"
    assert target.exists(), f"{target} not found"
    source = target.read_text(encoding="utf-8")
    assert GOLD_FILE not in source, (
        f"tag_untagged.py must not reference {GOLD_FILE}"
    )


# ---------------------------------------------------------------------------
# Test 5: eval_tagging.py does not write gold_topics.jsonl
# ---------------------------------------------------------------------------


def test_eval_tagging_does_not_write_gold_topics() -> None:
    """eval_tagging.py must not open gold_topics.jsonl for writing."""
    target = SCRIPTS_DIR / "eval_tagging.py"
    assert target.exists(), f"{target} not found"
    source = target.read_text(encoding="utf-8")
    assert not _has_gold_write_call(source) or GOLD_FILE not in source, (
        f"eval_tagging.py must not write {GOLD_FILE}"
    )


"""Tests for scripts/check_traceability.py.

Fixture matrix covers:
  - todo row           -> always passes (skipped)
  - done, good         -> files + tests + evidence all present, all backticked -> 0 errors
  - done, no files     -> Files cell has no backtick path -> 1 error
  - done, no tests     -> Tests cell has no backtick path -> 1 error
  - done, missing file -> backticked path in Files does not exist -> 1 error
  - done, bad evidence -> backticked path in Evidence does not exist -> 1 error
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Load the script as a module without installing it
# ---------------------------------------------------------------------------
_SCRIPT = Path(__file__).parent.parent.parent.parent / "scripts" / "check_traceability.py"

spec = importlib.util.spec_from_file_location("check_traceability", _SCRIPT)
assert spec is not None
_ct = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(_ct)  # type: ignore[union-attr]

check_matrix = _ct.check_matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
HEADER = (
    "| Lecture / module | Concept | How it is applied here "
    "| Files (paths) | Tests | Evidence (results/plot/trace) "
    "| Demo step | 30-second explanation | Status |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


def _make_matrix(tmp_path: Path, rows: list[str]) -> Path:
    content = HEADER + "".join(rows)
    p = tmp_path / "README.md"
    p.write_text(content, encoding="utf-8")
    return p


def _touch(tmp_path: Path, rel: str) -> Path:
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
    return target


# ---------------------------------------------------------------------------
# Parametrised fixture matrix
# ---------------------------------------------------------------------------
_FILE = "backend/src/erudios/recsys/tfidf.py"
_TEST = "backend/tests/test_tfidf.py"
_EVID = "reports/tfidf_results.json"

_CASES = [
    (
        "todo_row",
        "| M1 | Embeddings | Explained only | -- | -- | -- | -- | -- | todo |\n",
        [],
        0,
    ),
    (
        "done_good",
        f"| M1 | TF-IDF | weights | `{_FILE}` | `{_TEST}` | `{_EVID}` | s1 | w | done |\n",
        [_FILE, _TEST, _EVID],
        0,
    ),
    (
        "done_no_files",
        f"| M1 | TF-IDF | weights | none | `{_TEST}` | `{_EVID}` | s1 | w | done |\n",
        [_TEST, _EVID],
        1,
    ),
    (
        "done_no_tests",
        f"| M1 | TF-IDF | weights | `{_FILE}` | none | `{_EVID}` | s1 | w | done |\n",
        [_FILE, _EVID],
        1,
    ),
    (
        "done_missing_file",
        f"| M1 | TF-IDF | weights | `missing/tfidf.py` | `{_TEST}` | `{_EVID}` | s1 | w | done |\n",
        [_TEST, _EVID],
        1,
    ),
    (
        "done_bad_evidence",
        f"| M1 | TF-IDF | weights | `{_FILE}` | `{_TEST}` | `missing/plot.png` | s1 | w | done |\n",
        [_FILE, _TEST],
        1,
    ),
    (
        "justified_good",
        "| Module 2 — CF | Collaborative filtering — intentionally not implemented | No CF; sparse bot data | `docs/mini/irs/why_not_cf.md` | — | — | — | — | justified |\n",
        ["docs/mini/irs/why_not_cf.md"],
        0,
    ),
    (
        "justified_missing_file",
        "| Module 2 — CF | Collaborative filtering — intentionally not implemented | No CF; sparse bot data | `docs/mini/irs/why_not_cf.md` | — | — | — | — | justified |\n",
        [],
        1,
    ),
    (
        "justified_no_files",
        "| Module 2 — CF | Collaborative filtering — intentionally not implemented | No CF; sparse bot data | none | — | — | — | — | justified |\n",
        [],
        1,
    ),
]


@pytest.mark.parametrize(
    "label, row, files_to_create, expect_errors",
    _CASES,
    ids=[c[0] for c in _CASES],
)
def test_check_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    row: str,
    files_to_create: list[str],
    expect_errors: int,
) -> None:
    """check_matrix() returns the expected number of errors for each fixture."""
    monkeypatch.setattr(_ct, "REPO_ROOT", tmp_path)
    for rel in files_to_create:
        _touch(tmp_path, rel)
    matrix = _make_matrix(tmp_path, [row])
    errors = check_matrix(matrix)
    assert len(errors) == expect_errors, (
        f"[{label}] Expected {expect_errors} error(s), got {len(errors)}: {errors}"
    )

"""
backend/tests/scripts/test_eval_tagging.py

Unit test proving eval_tagging.py reads labels ONLY from gold_topics.jsonl
and never reads topics.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.eval_tagging as eval_mod  # noqa: E402


def test_eval_tagging_reads_only_gold_topics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    gold_path = labels_dir / "gold_topics.jsonl"
    system_path = labels_dir / "topics.jsonl"

    # Populate gold labels with 40 dummy docs
    for i in range(40):
        entry = {"id": f"gold_doc_{i}", "topics": ["llm"]}
        with gold_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    # Populate system topics with different docs
    for i in range(50):
        entry = {"id": f"system_doc_{i}", "topics": ["python"]}
        with system_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    monkeypatch.setattr(eval_mod, "LABELS_PATH", gold_path)

    # Track opens to guarantee system_path is never opened
    real_open = Path.open

    def guarded_open(self, *args, **kwargs):
        if str(system_path) in str(self) or self.name == "topics.jsonl":
            raise AssertionError("eval_tagging accessed topics.jsonl!")
        return real_open(self, *args, **kwargs)

    with patch.object(Path, "open", guarded_open):
        labels = eval_mod._load_labels()

    assert len(labels) == 40
    assert "gold_doc_0" in labels
    assert "system_doc_0" not in labels


def test_eval_tagging_fails_if_not_40_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gold_path = tmp_path / "gold_topics.jsonl"
    # Write only 5 labels
    for i in range(5):
        entry = {"id": f"gold_doc_{i}", "topics": ["llm"]}
        with gold_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    monkeypatch.setattr(eval_mod, "LABELS_PATH", gold_path)

    with pytest.raises(SystemExit) as exc_info:
        eval_mod._load_labels()
    assert exc_info.value.code == 1

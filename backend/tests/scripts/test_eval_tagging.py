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


def test_eval_tagging_accepts_empty_topic_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The 40-label requirement counts all labelled docs, including topics: []."""
    gold_path = tmp_path / "gold_topics.jsonl"
    for i in range(35):
        entry = {"id": f"gold_doc_{i}", "topics": ["llm"]}
        with gold_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    # 5 docs with empty topics list
    for i in range(35, 40):
        entry = {"id": f"gold_doc_{i}", "topics": []}
        with gold_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    monkeypatch.setattr(eval_mod, "LABELS_PATH", gold_path)
    labels = eval_mod._load_labels()
    assert len(labels) == 40
    assert labels["gold_doc_35"] == []


def test_micro_f1_empty_gold_correct_rejection() -> None:
    """Empty prediction on empty gold set is a correct rejection (0 TP, 0 FP, 0 FN)."""
    labels = {"doc1": []}
    preds = {"doc1": []}
    f1 = eval_mod._micro_f1(preds, labels)
    assert f1 == 0.0


def test_micro_f1_empty_gold_false_positive() -> None:
    """Non-empty prediction on empty gold set counts as false positives."""
    # doc1 is empty gold, but predicted ['llm', 'rag'] -> 2 FP
    # doc2 has gold ['python'], predicted ['python'] -> 1 TP
    labels = {"doc1": [], "doc2": ["python"]}
    preds = {"doc1": ["llm", "rag"], "doc2": ["python"]}
    # TP=1, FP=2, FN=0 -> Precision = 1/(1+2) = 1/3, Recall = 1/(1+0) = 1.0
    # F1 = 2 * (1/3 * 1) / (1/3 + 1) = (2/3) / (4/3) = 0.5
    f1 = eval_mod._micro_f1(preds, labels)
    assert pytest.approx(f1, 1e-4) == 0.5


def test_run_eval_empty_gold_metrics(tmp_path: Path) -> None:
    """_run_eval properly counts empty_gold_count and empty_gold_tagged_anyway."""
    from datetime import UTC, datetime
    from unittest.mock import MagicMock

    from erudios.corpus.schema import Document

    now = datetime(2024, 1, 1, tzinfo=UTC)
    doc_a = Document.from_text(
        url="https://example.com/a", source="src", doc_type="article",
        title="Doc A", language="en", published_at=now, fetched_at=now, text="word " * 250
    )
    doc_b = Document.from_text(
        url="https://example.com/b", source="src", doc_type="article",
        title="Doc B", language="en", published_at=now, fetched_at=now, text="word " * 250
    )

    corpus = {
        doc_a.id: doc_a.model_dump(),
        doc_b.id: doc_b.model_dump(),
    }
    # doc_a has empty gold, doc_b has empty gold
    labels = {doc_a.id: [], doc_b.id: []}

    # Mock client and tag function: doc_a gets ["llm"] (tagged anyway), doc_b gets [] (correct none)
    def fake_tag(doc, client, prompt_version="v1"):
        if doc.id == doc_a.id:
            return ["llm"]
        return []

    client = MagicMock()
    with patch("erudios.corpus.tagging.tag", side_effect=fake_tag):
        with patch.dict("os.environ", {"EVAL_REQUEST_DELAY": "0"}):
            result = eval_mod._run_eval("v1", corpus, labels, client)

    assert result["empty_gold_count"] == 2
    assert result["empty_gold_tagged_anyway"] == 1

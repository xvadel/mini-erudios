"""
backend/tests/scripts/test_label_gold.py

Unit tests for scripts/label_gold.py:
- Command 'n' / 'none' parsing and writing empty topic lists
- Resuming with 'n' entries (topics: [])
- Skipped docs staying unlabelled and being re-offered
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
scripts_dir = str(PROJECT_ROOT / "scripts")
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

import scripts.label_gold as label_gold  # noqa: E402


def test_parse_input_none() -> None:
    action, indices = label_gold._parse_input("n", 25)
    assert action == "none"
    assert indices == []

    action, indices = label_gold._parse_input("none", 25)
    assert action == "none"
    assert indices == []


def test_parse_input_skip_back_quit() -> None:
    assert label_gold._parse_input("s", 25) == ("skip", None)
    assert label_gold._parse_input("skip", 25) == ("skip", None)
    assert label_gold._parse_input("b", 25) == ("back", None)
    assert label_gold._parse_input("back", 25) == ("back", None)
    assert label_gold._parse_input("q", 25) == ("quit", None)
    assert label_gold._parse_input("quit", 25) == ("quit", None)


def test_parse_input_valid_numbers() -> None:
    action, indices = label_gold._parse_input("1, 5", 25)
    assert action == "label"
    assert indices == [1, 5]


def test_write_label_none_writes_empty_topics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gold_path = tmp_path / "gold_topics.jsonl"
    monkeypatch.setattr(label_gold, "GOLD_LABELS_PATH", gold_path)

    label_gold._write_label("doc_none", [])

    assert gold_path.exists()
    lines = gold_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["id"] == "doc_none"
    assert data["topics"] == []
    assert data["label_source"] == "human"
    assert "labelled_at" in data


def test_resuming_with_none_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gold_path = tmp_path / "gold_topics.jsonl"
    entry1 = {"id": "doc_with_topics", "topics": ["llm"], "label_source": "human"}
    entry2 = {"id": "doc_empty_topics", "topics": [], "label_source": "human"}
    with gold_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(entry1) + "\n")
        f.write(json.dumps(entry2) + "\n")

    monkeypatch.setattr(label_gold, "GOLD_LABELS_PATH", gold_path)
    already_labelled = label_gold._load_already_labelled()

    assert "doc_with_topics" in already_labelled
    assert "doc_empty_topics" in already_labelled


def test_main_session_skip_reoffered_and_none_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test interactive main() flow: doc1 skipped, doc2 labelled 'n', doc1 re-offered and labelled '1'."""
    gold_path = tmp_path / "gold_topics.jsonl"
    sample_path = tmp_path / "gold_sample_ids.json"
    sample_ids = ["doc_1", "doc_2"]
    sample_path.write_text(json.dumps(sample_ids), encoding="utf-8")

    dummy_corpus = {
        "doc_1": {"id": "doc_1", "title": "Doc 1", "source": "src", "text": "word " * 100, "word_count": 100},
        "doc_2": {"id": "doc_2", "title": "Doc 2", "source": "src", "text": "word " * 100, "word_count": 100},
    }
    dummy_taxonomy = [{"slug": "llm", "label": "Large Language Models"}]

    monkeypatch.setattr(label_gold, "GOLD_LABELS_PATH", gold_path)
    monkeypatch.setattr(label_gold, "GOLD_SAMPLE_PATH", sample_path)
    monkeypatch.setattr(label_gold, "_load_corpus", lambda: dummy_corpus)
    monkeypatch.setattr(label_gold, "_load_taxonomy", lambda: dummy_taxonomy)

    # Simulated inputs:
    # 1. doc_1 -> "s" (skip)
    # 2. doc_2 -> "n" (none)
    # 3. doc_1 (re-offered) -> "1" (labelled with topic 1: llm)
    inputs = iter(["s", "n", "1"])
    with patch("builtins.input", lambda prompt="": next(inputs)):
        label_gold.main()

    assert gold_path.exists()
    lines = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    # doc_2 was saved first with []
    assert lines[0]["id"] == "doc_2"
    assert lines[0]["topics"] == []
    # doc_1 was saved upon re-offering with ['llm']
    assert lines[1]["id"] == "doc_1"
    assert lines[1]["topics"] == ["llm"]


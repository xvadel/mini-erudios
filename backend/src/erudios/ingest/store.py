"""
erudios/ingest/store.py

Persist Document objects to data/corpus/<source_slug>.jsonl.

Rules:
  - Dedup by content_hash AND by doc id (seen within the current run AND across
    previous runs).  Both checks are needed: content_hash guards against identical
    text fetched from multiple sources, while id guards against the same URL being
    appended to the same file on a repeated ingest run.
  - One JSONL file per source (slug = source name lowercased, spaces → underscores).
  - Documents are appended; the file is NOT rewritten during a run.
  - Returns True if stored, False if skipped as duplicate.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from erudios.corpus.schema import Document

_CORPUS_ROOT = Path(__file__).parent.parent.parent.parent.parent / "data" / "corpus"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _load_known_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    hashes: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            hashes.add(obj["content_hash"])
        except (json.JSONDecodeError, KeyError):
            pass
    return hashes


def _load_known_ids(path: Path) -> set[str]:
    """Return the set of doc ids already present in *path*."""
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            ids.add(obj["id"])
        except (json.JSONDecodeError, KeyError):
            pass
    return ids


class Corpus:
    """Manages read/write access to the JSONL corpus files."""

    def __init__(self) -> None:
        _CORPUS_ROOT.mkdir(parents=True, exist_ok=True)
        # Global content_hash index across all sources (loaded lazily)
        self._known: set[str] = set()
        # Per-file id index: file path -> set of known ids
        self._known_ids: dict[Path, set[str]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        for jsonl in _CORPUS_ROOT.glob("*.jsonl"):
            self._known.update(_load_known_hashes(jsonl))
            self._known_ids[jsonl] = _load_known_ids(jsonl)
        self._loaded = True

    def is_duplicate(self, doc: Document) -> bool:
        self._ensure_loaded()
        return doc.content_hash in self._known

    def store(self, doc: Document) -> bool:
        """Store *doc* if not a duplicate.  Returns True if stored.

        Deduplication is two-layered:
        1. content_hash — detects identical text from any source/file.
        2. doc id       — detects the same URL being re-appended to the same
                          per-source file on a repeated ingest run.
        """
        self._ensure_loaded()
        if doc.content_hash in self._known:
            return False
        path = _CORPUS_ROOT / f"{_slug(doc.source)}.jsonl"
        # Id-level dedup within the target file
        file_ids = self._known_ids.setdefault(path, _load_known_ids(path))
        if doc.id in file_ids:
            return False
        with path.open("a", encoding="utf-8") as f:
            f.write(doc.model_dump_json() + "\n")
        self._known.add(doc.content_hash)
        file_ids.add(doc.id)
        return True

    def count(self) -> int:
        self._ensure_loaded()
        return len(self._known)

    def count_for_source(self, source_name: str) -> int:
        self._ensure_loaded()
        path = _CORPUS_ROOT / f"{_slug(source_name)}.jsonl"
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

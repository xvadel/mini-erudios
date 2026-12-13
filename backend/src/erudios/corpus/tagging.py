"""
erudios/corpus/tagging.py

LLM-based topic tagging for the mini-erudios corpus.

Public API:
  tag(doc, client, *, prompt_version="v1", temperature=0.0) -> list[str]
  tag_corpus(corpus_dir, client, *, limit=None, prompt_version="v1") -> None

Rules enforced here:
- Document text is truncated to MAX_CHARS (default 4000) before sending to the LLM.
- Document is placed inside <document>…</document> delimiters (untrusted-data boundary).
- LLM response must be valid JSON {"topics": [...]} with values from TAXONOMY.
- Invalid topic slugs are rejected silently (not included in the result).
- Up to MAX_RETRIES retries are attempted on schema / validation failure.
- Returns [] on persistent failure — does not raise in the production path.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, field_validator

from erudios.corpus.schema import Document

if TYPE_CHECKING:
    from erudios.llm.client import LLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Taxonomy loading
# ---------------------------------------------------------------------------

TAXONOMY_PATH = Path(__file__).parent.parent.parent.parent.parent / "data" / "taxonomy.yml"


@lru_cache(maxsize=1)
def load_taxonomy() -> list[str]:
    """Load the closed taxonomy from data/taxonomy.yml. Returns list of topic slugs."""
    with TAXONOMY_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return [entry["slug"] for entry in data["topics"]]


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

PROMPTS_DIR = Path(__file__).parent.parent.parent.parent.parent / "prompts"


def _load_prompt(version: str) -> str:
    """Return the raw prompt template for *version* (e.g. 'v1')."""
    path = PROMPTS_DIR / f"tag_doc.{version}.md"
    return path.read_text(encoding="utf-8")


def _build_messages(doc_text: str, version: str) -> list[dict[str, Any]]:
    """Build the messages list for the LLM call."""
    prompt_template = _load_prompt(version)
    system_content = prompt_template.replace("{{DOCUMENT}}", doc_text)
    return [{"role": "user", "content": system_content}]


# ---------------------------------------------------------------------------
# Pydantic response schema
# ---------------------------------------------------------------------------

MAX_CHARS = 4000
MAX_RETRIES = 2


class TagResponse(BaseModel):
    """Validated LLM response for topic tagging."""

    topics: list[str]

    @field_validator("topics")
    @classmethod
    def validate_topics(cls, v: list[str]) -> list[str]:
        """Filter to only valid taxonomy slugs; reject anything else silently."""
        taxonomy = load_taxonomy()
        valid = [slug for slug in v if slug in taxonomy]
        # Remove duplicates while preserving order
        seen: set[str] = set()
        result: list[str] = []
        for slug in valid:
            if slug not in seen:
                seen.add(slug)
                result.append(slug)
        return result


# ---------------------------------------------------------------------------
# Core tagging function
# ---------------------------------------------------------------------------


def _truncate(text: str, max_chars: int = MAX_CHARS) -> str:
    """Truncate *text* to at most *max_chars* characters."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def tag(
    doc: Document,
    client: LLMClient,
    *,
    prompt_version: str = "v1",
    temperature: float = 0.0,
) -> list[str]:
    """
    Tag *doc* with topics from the closed taxonomy.

    Returns a list of valid topic slugs ([] on persistent failure).
    Never raises in the production code path.
    """
    truncated_text = _truncate(doc.text)
    messages = _build_messages(truncated_text, prompt_version)

    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            raw = client.complete(
                messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            # Extract JSON from the response (the v2 prompt may have prose before the JSON)
            json_obj = _extract_json(raw)
            tag_response = TagResponse.model_validate(json_obj)
            return tag_response.topics
        except Exception as exc:
            last_error = exc
            logger.debug(
                "Tagging attempt %d/%d failed for doc %s: %s",
                attempt + 1,
                MAX_RETRIES + 1,
                doc.id,
                exc,
            )

    logger.warning(
        "Tagging failed after %d attempts for doc %s: %s",
        MAX_RETRIES + 1,
        doc.id,
        last_error,
    )
    return []


def _extract_json(text: str) -> dict[str, Any]:
    """
    Extract a valid JSON object from *text*.

    Handles markdown fences (```json ... ```) as well as chain-of-thought
    prose before or after the JSON payload.
    """
    text = text.strip()

    # If wrapped in markdown code blocks, try the block content first
    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence_matches:
        # Check the last fenced block (v2 prompt finishes with JSON in the final block)
        candidate = fence_matches[-1].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try parsing the whole response directly
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try finding the last { ... } pair
    start = text.rfind("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Fall back to first { to last }
    start = text.find("{")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No valid JSON object found in LLM response: {text!r}")


# ---------------------------------------------------------------------------
# Corpus-level helper
# ---------------------------------------------------------------------------


def tag_corpus(
    corpus_dir: Path,
    client: LLMClient,
    *,
    limit: int | None = None,
    prompt_version: str = "v1",
) -> None:
    """
    Tag all documents in *corpus_dir* in-place, updating the topics field.

    Each ``*.jsonl`` file in *corpus_dir* is read line-by-line; every document
    is tagged and the file is rewritten with updated topics.

    Args:
        corpus_dir: Path to the directory containing ``<source>.jsonl`` files.
        client:     LLM client to use for tagging.
        limit:      If set, process at most this many documents (across all files).
        prompt_version: Which prompt version to use ("v1" or "v2").
    """
    tagged = 0
    for jsonl_path in sorted(corpus_dir.glob("*.jsonl")):
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        for line in lines:
            if not line.strip():
                new_lines.append(line)
                continue
            if limit is not None and tagged >= limit:
                new_lines.append(line)
                continue
            doc = Document.model_validate_json(line)
            topics = tag(doc, client, prompt_version=prompt_version)
            doc = doc.model_copy(update={"topics": topics})
            new_lines.append(doc.model_dump_json())
            tagged += 1
        jsonl_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

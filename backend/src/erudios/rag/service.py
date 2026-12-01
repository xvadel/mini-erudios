"""Conversational Hybrid RAG orchestration, context assembly, and citation validation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from erudios.db import repo
from erudios.llm.client import LLMClient, make_client
from erudios.rag.retriever import RetrievedChunk, retrieve_relevant_chunks

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 3000
MAX_CONTEXT_CHARS = 5500
MAX_USER_MESSAGE_CHARS = 2000


@dataclass(frozen=True)
class SourceCitation:
    """Verified citation referencing a stored library document."""

    document_id: str
    title: str
    url: str
    relevance: float
    topics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RAGResponse:
    """Structured response returned by the conversational RAG service."""

    conversation_id: int
    answer: str
    conversation_title: str = "New Conversation"
    sources: list[SourceCitation] = field(default_factory=list)
    knowledge_usage: Literal["library", "general", "combined"] = "general"
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "conversation_title": self.conversation_title,
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "knowledge_usage": self.knowledge_usage,
            "ok": self.ok,
            "error": self.error,
        }


class _LLMRAGPayload(BaseModel):
    """Pydantic schema for validating structured JSON replies from the LLM."""

    answer: str = Field(..., min_length=1)
    cited_document_ids: list[str] = Field(default_factory=list)
    knowledge_usage: Literal["library", "general", "combined"] = "general"


_SYSTEM_PROMPT = """You are the Mini-erudios Personalized Study Assistant.
Answer the user's question in a clear, helpful conversational tone using two knowledge sources:
1. User Library Context (provided inside <library_context> when available).
2. Your own pretrained general knowledge.

Strict rules:
- Prioritize User Library Context whenever relevant chunks exist.
- If library chunks only partially answer the question, combine them with general knowledge and clearly indicate what comes from the library versus general knowledge.
- If <library_context> says NO_RELEVANT_LIBRARY_SOURCES, answer using general knowledge and explicitly state that no relevant sources were found in the user's library.
- NEVER invent document IDs, titles, URLs, or claim a statement came from a stored document unless the chunk text actually supports it.
- Only include document_id values in cited_document_ids that appear verbatim in <library_context> and actually supported your answer.

Return ONLY a valid JSON object with this exact shape:
{
  "answer": "<markdown or plain text answer>",
  "cited_document_ids": ["<exact document_id from library_context>"],
  "knowledge_usage": "library | general | combined"
}"""


def assemble_context(
    chunks: list[RetrievedChunk],
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """Format retrieved chunks into a bounded structured context block."""
    if not chunks:
        return "<library_context>\nNO_RELEVANT_LIBRARY_SOURCES\n</library_context>"

    parts: list[str] = ["<library_context>"]
    used_chars = len(parts[0]) + len("</library_context>") + 2

    for item in chunks:
        c = item.chunk
        topics_str = ", ".join(c.topics) if c.topics else "none"
        entry = (
            f"<source document_id=\"{c.document_id}\" "
            f"title=\"{c.title}\" "
            f"url=\"{c.url}\" "
            f"topics=\"{topics_str}\" "
            f"relevance=\"{item.relevance:.4f}\">\n"
            f"{c.text}\n"
            f"</source>"
        )
        if used_chars + len(entry) + 1 > max_chars:
            remaining = max_chars - used_chars - 120
            if remaining > 150:
                truncated_text = c.text[:remaining].rstrip() + "..."
                entry = (
                    f"<source document_id=\"{c.document_id}\" "
                    f"title=\"{c.title}\" "
                    f"url=\"{c.url}\" "
                    f"topics=\"{topics_str}\" "
                    f"relevance=\"{item.relevance:.4f}\">\n"
                    f"{truncated_text}\n"
                    f"</source>"
                )
                parts.append(entry)
            break
        parts.append(entry)
        used_chars += len(entry) + 1

    parts.append("</library_context>")
    return "\n".join(parts)


def _trim_history(
    history: list[dict[str, Any]],
    *,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Keep the most recent bounded conversation turns without exceeding limits."""
    recent = history[-max_messages:] if max_messages > 0 else []
    trimmed: list[dict[str, str]] = []
    total_chars = 0

    for msg in reversed(recent):
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "")).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if len(content) > 1200:
            content = content[:1200].rstrip() + "..."
        if total_chars + len(content) > max_chars and trimmed:
            break
        trimmed.append({"role": role, "content": content})
        total_chars += len(content)

    trimmed.reverse()
    return trimmed


def build_rag_messages(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    history: list[dict[str, Any]] | None = None,
    interest_topics: list[str] | None = None,
) -> list[dict[str, str]]:
    """Assemble bounded OpenAI chat messages with system rules, history, and context."""
    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]

    if history:
        messages.extend(_trim_history(history))

    context_block = assemble_context(chunks)
    interests_line = (
        f"User declared/active interests: {', '.join(sorted(interest_topics))}\n"
        if interest_topics
        else ""
    )
    user_payload = (
        f"{interests_line}"
        f"{context_block}\n\n"
        f"<user_question>\n{question.strip()}\n</user_question>"
    )
    messages.append({"role": "user", "content": user_payload})
    return messages


def _extract_json_block(raw: str) -> str:
    """Strip optional markdown code fences around a JSON response."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        return text[brace_start : brace_end + 1]
    return text


def _parse_and_validate_response(
    raw_reply: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, list[SourceCitation], Literal["library", "general", "combined"]]:
    """Validate LLM JSON and cross-check all citations against retrieved chunks."""
    retrieved_by_id: dict[str, RetrievedChunk] = {}
    for rc in chunks:
        did = rc.chunk.document_id
        if did not in retrieved_by_id or rc.relevance > retrieved_by_id[did].relevance:
            retrieved_by_id[did] = rc

    answer_text = ""
    raw_cited_ids: list[str] = []
    usage: Literal["library", "general", "combined"] = "general"

    try:
        parsed_json = json.loads(_extract_json_block(raw_reply))
        payload = _LLMRAGPayload.model_validate(parsed_json)
        answer_text = payload.answer.strip()
        raw_cited_ids = payload.cited_document_ids
        usage = payload.knowledge_usage
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        answer_text = raw_reply.strip() or "I could not generate a structured answer."
        raw_cited_ids = []
        usage = "combined" if retrieved_by_id else "general"

    # When no library sources passed retrieval, enforce strict general-knowledge attribution
    if not retrieved_by_id:
        notice_markers = ("no relevant", "not found", "no library", "no stored")
        lower_ans = answer_text.lower()
        if not any(m in lower_ans for m in notice_markers):
            answer_text = (
                "No relevant sources were found in your stored library; "
                "answering from general knowledge.\n\n" + answer_text
            )
        return answer_text, [], "general"

    # Cross-check cited IDs against retrieved documents; drop any fabricated ID
    valid_sources: list[SourceCitation] = []
    seen_ids: set[str] = set()
    for cid in raw_cited_ids:
        cid_clean = str(cid).strip()
        if cid_clean in retrieved_by_id and cid_clean not in seen_ids:
            seen_ids.add(cid_clean)
            rc = retrieved_by_id[cid_clean]
            valid_sources.append(
                SourceCitation(
                    document_id=rc.chunk.document_id,
                    title=rc.chunk.title or rc.chunk.document_id,
                    url=rc.chunk.url,
                    relevance=rc.relevance,
                    topics=list(rc.chunk.topics),
                )
            )

    if not valid_sources:
        # If the LLM responded in plain prose (fallback parse) and chunks existed,
        # only attach citations if it did NOT explicitly select "general".
        if raw_cited_ids:
            # All cited IDs were fabricated/invalid -> treat as ungrounded general answer
            return answer_text, [], "general"
        if usage == "general":
            return answer_text, [], "general"
        # Plain-text fallback when JSON failed and chunks were provided
        for rc in retrieved_by_id.values():
            valid_sources.append(
                SourceCitation(
                    document_id=rc.chunk.document_id,
                    title=rc.chunk.title or rc.chunk.document_id,
                    url=rc.chunk.url,
                    relevance=rc.relevance,
                    topics=list(rc.chunk.topics),
                )
            )
        valid_sources.sort(key=lambda s: (-s.relevance, s.document_id))
        return answer_text, valid_sources, "combined"

    valid_sources.sort(key=lambda s: (-s.relevance, s.document_id))
    if usage == "general":
        usage = "combined"
    return answer_text, valid_sources, usage


def _friendly_llm_error(exc: Exception) -> str:
    msg = str(exc)
    if "LLM_API_KEY is not set" in msg:
        return (
            "LLM_API_KEY is not configured. Set LLM_API_KEY in your environment "
            "or .env file to enable conversational RAG answers."
        )
    return "The language model is temporarily unavailable. Please try again shortly."


def answer_question(
    user_id: int,
    question: str,
    *,
    conversation_id: int | None = None,
    llm_client: LLMClient | None = None,
    docs: list[dict[str, Any]] | None = None,
    corpus_dir: Path | None = None,
    doc_texts: dict[str, str] | None = None,
    now_iso: str | None = None,
) -> RAGResponse:
    """
    Execute one conversational RAG turn:
    1. Resolve or create a user-scoped conversation.
    2. Load bounded conversation history.
    3. Run personalized chunk retrieval over stored library documents.
    4. Assemble bounded prompt context and call the LLM client.
    5. Validate citations against retrieved chunks and persist both messages.
    """
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question must not be empty.")
    if len(clean_question) > MAX_USER_MESSAGE_CHARS:
        clean_question = clean_question[:MAX_USER_MESSAGE_CHARS]

    conv_id = conversation_id
    conv_title = clean_question[:60] + ("..." if len(clean_question) > 60 else "")
    if conv_id is not None:
        existing = repo.get_conversation(conv_id, user_id)
        if existing is None:
            conv_id = None
        elif existing["title"] and existing["title"] != "New Conversation":
            conv_title = str(existing["title"])

    if conv_id is None:
        conv_id = repo.create_conversation(user_id, title=conv_title, now_iso=now_iso)

    prior_rows = repo.get_conversation_messages(conv_id, user_id, limit=MAX_HISTORY_MESSAGES)
    history = [{"role": r["role"], "content": r["content"]} for r in prior_rows]

    # Update default title when first user message arrives
    if not prior_rows:
        conv_title = clean_question[:60] + ("..." if len(clean_question) > 60 else "")
        repo.update_conversation_title(conv_id, user_id, conv_title, now_iso=now_iso)

    repo.add_chat_message(
        conv_id,
        user_id,
        "user",
        clean_question,
        now_iso=now_iso,
    )

    retrieved = retrieve_relevant_chunks(
        user_id=user_id,
        question=clean_question,
        history=history,
        docs=docs,
        corpus_dir=corpus_dir,
        doc_texts=doc_texts,
    )

    muted = repo.get_muted_topics(user_id)
    user_interests = [
        str(r["topic"])
        for r in repo.get_interests(user_id)
        if r["topic"] and str(r["topic"]) not in muted
    ]

    messages = build_rag_messages(
        clean_question,
        retrieved,
        history=history,
        interest_topics=user_interests,
    )

    try:
        client = llm_client if llm_client is not None else make_client()
        raw_reply = client.complete(messages, temperature=0.2, max_tokens=900)
    except Exception as exc:
        err_msg = _friendly_llm_error(exc)
        repo.add_chat_message(
            conv_id,
            user_id,
            "assistant",
            err_msg,
            sources=[],
            knowledge_usage="general",
            now_iso=now_iso,
        )
        return RAGResponse(
            conversation_id=conv_id,
            conversation_title=conv_title,
            answer=err_msg,
            sources=[],
            knowledge_usage="general",
            retrieved_chunks=retrieved,
            ok=False,
            error=err_msg,
        )

    answer_text, valid_sources, knowledge_usage = _parse_and_validate_response(
        raw_reply,
        retrieved,
    )

    repo.add_chat_message(
        conv_id,
        user_id,
        "assistant",
        answer_text,
        sources=[s.to_dict() for s in valid_sources],
        knowledge_usage=knowledge_usage,
        now_iso=now_iso,
    )

    return RAGResponse(
        conversation_id=conv_id,
        conversation_title=conv_title,
        answer=answer_text,
        sources=valid_sources,
        knowledge_usage=knowledge_usage,
        retrieved_chunks=retrieved,
        ok=True,
        error=None,
    )

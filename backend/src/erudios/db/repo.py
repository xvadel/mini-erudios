"""
erudios/db/repo.py

SQLite repository layer for mini-erudios.

All DB access goes through this module; the rest of the codebase never
imports sqlite3 directly.  A single WAL-mode connection is opened per
process (thread-safe via check_same_thread=False + our own serialisation
via the GIL for single-threaded FastAPI).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_SCHEMA = Path(__file__).parent / "schema.sql"
_DEFAULT_DB = Path(__file__).resolve().parents[4] / "data" / "erudios.db"


def _db_path() -> Path:
    p = os.getenv("DB_PATH")
    return Path(p) if p else _DEFAULT_DB


def _connect() -> sqlite3.Connection:
    db = _db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# Module-level singleton connection (fine for single-process dev server)
_conn: sqlite3.Connection | None = None
_fts5_available: bool = True


def has_fts5() -> bool:
    """Return True if SQLite FTS5 virtual table is enabled and initialized."""
    return _fts5_available


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = _connect()
        _apply_schema(_conn)
    return _conn


def _apply_schema(conn: sqlite3.Connection) -> None:
    global _fts5_available
    conn.executescript(_SCHEMA.read_text(encoding="utf-8"))
    try:
        conn.executescript(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                doc_id UNINDEXED,
                title,
                summary,
                topics_text,
                source,
                content,
                tokenize='unicode61 remove_diacritics 2'
            );
            CREATE TRIGGER IF NOT EXISTS trg_docs_delete_fts
            AFTER DELETE ON docs
            BEGIN
                DELETE FROM docs_fts WHERE doc_id = old.id;
            END;
            """
        )
        _fts5_available = True
    except sqlite3.OperationalError:
        _fts5_available = False
    conn.commit()


def reset_conn() -> None:
    """Close and discard the connection (used in tests)."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


# ---------------------------------------------------------------------------
# User helpers
# ---------------------------------------------------------------------------


def create_user(username: str, password_hash: str, *, is_simulated: bool = False) -> int:
    """Insert a user and return the new id.  Raises sqlite3.IntegrityError on duplicate."""
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO users (username, password_hash, is_simulated) VALUES (?, ?, ?)",
        (username, password_hash, 1 if is_simulated else 0),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_user_by_username(username: str) -> sqlite3.Row | None:
    return get_conn().execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()


def get_user_by_id(user_id: int) -> sqlite3.Row | None:
    return get_conn().execute(
        "SELECT * FROM users WHERE id = ?", (user_id,)
    ).fetchone()


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

SESSION_TTL_HOURS = 72


def create_session(user_id: int) -> str:
    """Create a session and return the opaque token."""
    token = uuid.uuid4().hex
    expires = (datetime.now(UTC) + timedelta(hours=SESSION_TTL_HOURS)).isoformat()
    get_conn().execute(
        "INSERT INTO sessions (session_token, user_id, expires_at) VALUES (?, ?, ?)",
        (token, user_id, expires),
    )
    get_conn().commit()
    return token


def get_session(token: str) -> sqlite3.Row | None:
    """Return session row if valid and not expired."""
    now = datetime.now(UTC).isoformat()
    return get_conn().execute(
        "SELECT * FROM sessions WHERE session_token = ? AND expires_at > ?",
        (token, now),
    ).fetchone()


def delete_session(token: str) -> None:
    get_conn().execute("DELETE FROM sessions WHERE session_token = ?", (token,))
    get_conn().commit()


def delete_expired_sessions() -> int:
    now = datetime.now(UTC).isoformat()
    cur = get_conn().execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
    get_conn().commit()
    return cur.rowcount


# ---------------------------------------------------------------------------
# Doc index helpers
# ---------------------------------------------------------------------------


def upsert_doc(doc: dict[str, Any]) -> None:
    """Insert or update a document and keep doc_contents + docs_fts synchronized."""
    conn = get_conn()
    topics = doc.get("topics", [])
    topics_json = json.dumps(topics) if isinstance(topics, list) else str(topics)
    conn.execute(
        """
        INSERT INTO docs
            (id, url, title, source, type, language, published_at, fetched_at, word_count, topics)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            url = excluded.url,
            title = CASE WHEN excluded.title != '' THEN excluded.title ELSE docs.title END,
            source = CASE WHEN excluded.source != '' THEN excluded.source ELSE docs.source END,
            type = excluded.type,
            language = excluded.language,
            published_at = COALESCE(excluded.published_at, docs.published_at),
            fetched_at = CASE WHEN excluded.fetched_at != '' THEN excluded.fetched_at ELSE docs.fetched_at END,
            word_count = CASE WHEN excluded.word_count > 0 THEN excluded.word_count ELSE docs.word_count END,
            topics = CASE
                WHEN excluded.topics != '[]' OR docs.topics = '' THEN excluded.topics
                ELSE docs.topics
            END
        """,
        (
            doc["id"],
            doc["url"],
            doc.get("title", ""),
            doc.get("source", ""),
            doc.get("type", "article"),
            doc.get("language", "en"),
            doc.get("published_at"),
            doc.get("fetched_at", ""),
            doc.get("word_count", 0),
            topics_json,
        ),
    )

    raw_text = doc.get("text")
    raw_summary = doc.get("summary")
    if raw_text is not None or raw_summary is not None:
        text_val = str(raw_text or "")
        summary_val = str(raw_summary or "")
        if not summary_val and text_val:
            summary_val = text_val[:400].strip()
        conn.execute(
            """
            INSERT INTO doc_contents (doc_id, summary, content)
            VALUES (?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE doc_contents.summary END,
                content = CASE WHEN excluded.content != '' THEN excluded.content ELSE doc_contents.content END
            """,
            (doc["id"], summary_val, text_val),
        )

    sync_doc_fts(doc["id"], commit=False)
    conn.commit()


def get_doc_content(doc_id: str) -> sqlite3.Row | None:
    """Return stored summary and full text content for *doc_id*, if present."""
    return get_conn().execute(
        "SELECT doc_id, summary, content FROM doc_contents WHERE doc_id = ?",
        (doc_id,),
    ).fetchone()


def delete_doc(doc_id: str) -> None:
    """Delete a document and clean up dependent content & FTS index entries."""
    conn = get_conn()
    conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
    if _fts5_available:
        conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (doc_id,))
    conn.commit()


def sync_doc_fts(doc_id: str, *, commit: bool = True) -> None:
    """Synchronize a single document's searchable fields into docs_fts."""
    if not _fts5_available:
        return
    conn = get_conn()
    row = conn.execute(
        """
        SELECT d.id, d.title, d.source, d.topics,
               COALESCE(c.summary, '') AS summary,
               COALESCE(c.content, '') AS content
        FROM docs d
        LEFT JOIN doc_contents c ON c.doc_id = d.id
        WHERE d.id = ?
        """,
        (doc_id,),
    ).fetchone()
    conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (doc_id,))
    if row is not None:
        topics_text = ""
        try:
            tlist = json.loads(row["topics"]) if row["topics"] else []
            if isinstance(tlist, list):
                topics_text = " ".join(str(t).replace("-", " ") + " " + str(t) for t in tlist)
        except Exception:
            topics_text = str(row["topics"] or "")
        conn.execute(
            """
            INSERT INTO docs_fts (doc_id, title, summary, topics_text, source, content)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["title"] or "",
                row["summary"] or "",
                topics_text.strip(),
                row["source"] or "",
                row["content"] or "",
            ),
        )
    if commit:
        conn.commit()


def rebuild_fts_index(corpus_dir: Path | None = None) -> int:
    """Safely clear and rebuild docs_fts across all stored documents."""
    conn = get_conn()
    if corpus_dir is not None and corpus_dir.exists():
        for path in sorted(corpus_dir.glob("*.jsonl")):
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    did = str(d.get("id", "")).strip()
                    txt = str(d.get("text", "") or "")
                    summary = str(d.get("summary", "") or (txt[:400].strip() if txt else ""))
                    if did and (txt or summary):
                        conn.execute(
                            """
                            INSERT INTO doc_contents (doc_id, summary, content)
                            SELECT id, ?, ? FROM docs WHERE id = ?
                            ON CONFLICT(doc_id) DO UPDATE SET
                                summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE doc_contents.summary END,
                                content = CASE WHEN excluded.content != '' THEN excluded.content ELSE doc_contents.content END
                            """,
                            (summary, txt, did),
                        )
            except Exception:
                continue

    if not _fts5_available:
        conn.commit()
        return count_docs()

    conn.execute("DELETE FROM docs_fts")
    rows = conn.execute(
        """
        SELECT d.id, d.title, d.source, d.topics,
               COALESCE(c.summary, '') AS summary,
               COALESCE(c.content, '') AS content
        FROM docs d
        LEFT JOIN doc_contents c ON c.doc_id = d.id
        """
    ).fetchall()
    for row in rows:
        topics_text = ""
        try:
            tlist = json.loads(row["topics"]) if row["topics"] else []
            if isinstance(tlist, list):
                topics_text = " ".join(str(t).replace("-", " ") + " " + str(t) for t in tlist)
        except Exception:
            topics_text = str(row["topics"] or "")
        conn.execute(
            """
            INSERT INTO docs_fts (doc_id, title, summary, topics_text, source, content)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["title"] or "",
                row["summary"] or "",
                topics_text.strip(),
                row["source"] or "",
                row["content"] or "",
            ),
        )
    conn.commit()
    return len(rows)


def fts_doc_count() -> int:
    """Return number of rows currently indexed in docs_fts."""
    if not _fts5_available:
        return 0
    row = get_conn().execute("SELECT COUNT(*) FROM docs_fts").fetchone()
    return int(row[0]) if row else 0


def get_doc(doc_id: str) -> sqlite3.Row | None:
    return get_conn().execute("SELECT * FROM docs WHERE id = ?", (doc_id,)).fetchone()


def list_docs(
    *,
    limit: int = 50,
    offset: int = 0,
    order_by: str = "published_at DESC",
) -> list[sqlite3.Row]:
    # Allowlist to avoid SQL injection from order_by
    _allowed_order = {
        "published_at DESC", "published_at ASC",
        "fetched_at DESC", "fetched_at ASC",
        "word_count DESC",
    }
    if order_by not in _allowed_order:
        order_by = "published_at DESC"
    return get_conn().execute(
        f"SELECT * FROM docs ORDER BY {order_by}, id ASC LIMIT ? OFFSET ?",  # noqa: S608
        (limit, offset),
    ).fetchall()


def count_docs() -> int:
    row = get_conn().execute("SELECT COUNT(*) FROM docs").fetchone()
    return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# Event helpers
# ---------------------------------------------------------------------------


def log_event(
    *,
    user_id: int,
    doc_id: str,
    event_type: str,
    ts: str,
    dwell_seconds: float | None = None,
    value: int | None = None,
    rank_position: int | None = None,
    shelf: str | None = None,
    request_id: str | None = None,
) -> int:
    cur = get_conn().execute(
        """
        INSERT INTO events
            (user_id, doc_id, type, ts, dwell_seconds, value, rank_position, shelf, request_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (user_id, doc_id, event_type, ts, dwell_seconds, value, rank_position, shelf, request_id),
    )
    get_conn().commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_user_events(user_id: int, *, limit: int = 500) -> list[sqlite3.Row]:
    return get_conn().execute(
        "SELECT * FROM events WHERE user_id = ? ORDER BY ts DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()


def get_latest_rating(user_id: int, doc_id: str) -> int | None:
    """Return the latest rating value (1–5) for a user/doc pair, or None."""
    row = get_conn().execute(
        """
        SELECT value FROM events
        WHERE user_id = ? AND doc_id = ? AND type = 'rate' AND value IS NOT NULL
        ORDER BY ts DESC LIMIT 1
        """,
        (user_id, doc_id),
    ).fetchone()
    return int(row["value"]) if row else None


# ---------------------------------------------------------------------------
# Saved helpers
# ---------------------------------------------------------------------------


def save_doc(user_id: int, doc_id: str) -> None:
    get_conn().execute(
        "INSERT OR IGNORE INTO saved (user_id, doc_id) VALUES (?, ?)",
        (user_id, doc_id),
    )
    get_conn().commit()


def unsave_doc(user_id: int, doc_id: str) -> None:
    get_conn().execute(
        "DELETE FROM saved WHERE user_id = ? AND doc_id = ?",
        (user_id, doc_id),
    )
    get_conn().commit()


def get_saved_docs(user_id: int) -> list[sqlite3.Row]:
    return get_conn().execute(
        """
        SELECT d.*, s.saved_at
        FROM saved s
        JOIN docs d ON d.id = s.doc_id
        WHERE s.user_id = ?
        ORDER BY s.saved_at DESC
        """,
        (user_id,),
    ).fetchall()


def is_saved(user_id: int, doc_id: str) -> bool:
    row = get_conn().execute(
        "SELECT 1 FROM saved WHERE user_id = ? AND doc_id = ?",
        (user_id, doc_id),
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Interest helpers
# ---------------------------------------------------------------------------


def set_interests(user_id: int, topics: list[str], *, source: str = "onboarding") -> None:
    """Replace a user's interests for the given source."""
    conn = get_conn()
    conn.execute(
        "DELETE FROM interests WHERE user_id = ? AND source = ?",
        (user_id, source),
    )
    for topic in topics:
        conn.execute(
            """
            INSERT OR REPLACE INTO interests (user_id, topic, source)
            VALUES (?, ?, ?)
            """,
            (user_id, topic, source),
        )
    conn.commit()


def get_interests(user_id: int) -> list[sqlite3.Row]:
    return get_conn().execute(
        "SELECT * FROM interests WHERE user_id = ? ORDER BY weight DESC",
        (user_id,),
    ).fetchall()


# ---------------------------------------------------------------------------
# User meta helpers (level, languages; from onboarding)
# ---------------------------------------------------------------------------


def set_user_meta(user_id: int, key: str, value: str) -> None:
    """Upsert a meta preference (e.g. level, languages) for a user."""
    get_conn().execute(
        """
        INSERT OR REPLACE INTO user_meta (user_id, key, value)
        VALUES (?, ?, ?)
        """,
        (user_id, key, value),
    )
    get_conn().commit()


def get_user_meta(user_id: int, key: str) -> str | None:
    """Return the meta value for the given key, or None if not set."""
    row = get_conn().execute(
        "SELECT value FROM user_meta WHERE user_id = ? AND key = ?",
        (user_id, key),
    ).fetchone()
    return row["value"] if row else None


# ---------------------------------------------------------------------------
# Muted topics helpers (scrutable profile silencing)
# ---------------------------------------------------------------------------


def mute_topic(user_id: int, topic: str) -> None:
    """Mute a topic for a user so related content is suppressed."""
    get_conn().execute(
        """
        INSERT OR IGNORE INTO muted_topics (user_id, topic)
        VALUES (?, ?)
        """,
        (user_id, topic.strip()),
    )
    get_conn().commit()


def unmute_topic(user_id: int, topic: str) -> None:
    """Unmute a previously muted topic for a user."""
    get_conn().execute(
        "DELETE FROM muted_topics WHERE user_id = ? AND topic = ?",
        (user_id, topic.strip()),
    )
    get_conn().commit()


def get_muted_topics(user_id: int) -> set[str]:
    """Return the set of topic slugs muted by user_id."""
    rows = get_conn().execute(
        "SELECT topic FROM muted_topics WHERE user_id = ?",
        (user_id,),
    ).fetchall()
    return {r["topic"] for r in rows}


# ---------------------------------------------------------------------------
# Conversational RAG Chat helpers
# ---------------------------------------------------------------------------


def create_conversation(
    user_id: int,
    title: str = "New Conversation",
    *,
    now_iso: str | None = None,
) -> int:
    """Create a new chat conversation scoped to *user_id* and return its ID."""
    ts = now_iso or datetime.now(UTC).isoformat()
    conn = get_conn()
    cur = conn.execute(
        """
        INSERT INTO chat_conversations (user_id, title, created_at, updated_at)
        VALUES (?, ?, ?, ?)
        """,
        (user_id, title[:120] or "New Conversation", ts, ts),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_conversation(conversation_id: int, user_id: int) -> sqlite3.Row | None:
    """Return conversation row only if it belongs to *user_id*."""
    return get_conn().execute(
        "SELECT * FROM chat_conversations WHERE id = ? AND user_id = ?",
        (conversation_id, user_id),
    ).fetchone()


def list_conversations(user_id: int, *, limit: int = 30) -> list[sqlite3.Row]:
    """Return recent conversations belonging to *user_id* with message counts."""
    return get_conn().execute(
        """
        SELECT c.*,
               COUNT(m.id) AS message_count,
               COALESCE((
                   SELECT content FROM chat_messages m2
                   WHERE m2.conversation_id = c.id AND m2.user_id = c.user_id
                   ORDER BY m2.id DESC LIMIT 1
               ), '') AS last_message
        FROM chat_conversations c
        LEFT JOIN chat_messages m ON m.conversation_id = c.id AND m.user_id = c.user_id
        WHERE c.user_id = ?
        GROUP BY c.id
        ORDER BY c.updated_at DESC, c.id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()


def update_conversation_title(
    conversation_id: int,
    user_id: int,
    title: str,
    *,
    now_iso: str | None = None,
) -> None:
    """Update a conversation's title and updated_at timestamp."""
    ts = now_iso or datetime.now(UTC).isoformat()
    conn = get_conn()
    conn.execute(
        """
        UPDATE chat_conversations
        SET title = ?, updated_at = ?
        WHERE id = ? AND user_id = ?
        """,
        (title[:120] or "New Conversation", ts, conversation_id, user_id),
    )
    conn.commit()


def add_chat_message(
    conversation_id: int,
    user_id: int,
    role: str,
    content: str,
    *,
    sources: list[dict[str, Any]] | None = None,
    knowledge_usage: str = "",
    now_iso: str | None = None,
) -> int:
    """Append a message to a user's conversation and touch updated_at."""
    conv = get_conversation(conversation_id, user_id)
    if conv is None:
        raise ValueError(f"Conversation {conversation_id} not found for user {user_id}")
    ts = now_iso or datetime.now(UTC).isoformat()
    sources_json = json.dumps(sources or [], ensure_ascii=False)
    conn = get_conn()
    cur = conn.execute(
        """
        INSERT INTO chat_messages
            (conversation_id, user_id, role, content, sources_json, knowledge_usage, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (conversation_id, user_id, role, content, sources_json, knowledge_usage, ts),
    )
    conn.execute(
        "UPDATE chat_conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
        (ts, conversation_id, user_id),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_conversation_messages(
    conversation_id: int,
    user_id: int,
    *,
    limit: int = 50,
) -> list[sqlite3.Row]:
    """Return chronological messages for *conversation_id* scoped strictly to *user_id*."""
    rows = get_conn().execute(
        """
        SELECT * FROM (
            SELECT * FROM chat_messages
            WHERE conversation_id = ? AND user_id = ?
            ORDER BY id DESC
            LIMIT ?
        )
        ORDER BY id ASC
        """,
        (conversation_id, user_id, limit),
    ).fetchall()
    return rows



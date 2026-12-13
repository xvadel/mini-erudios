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


def _migrate_research_uploads(conn: sqlite3.Connection) -> None:
    """Safely add M2 analysis columns to existing research_uploads tables."""
    cols = {
        row[1]
        for row in conn.execute("PRAGMA table_info(research_uploads)").fetchall()
    }
    additions = [
        ("analysis_json", "TEXT"),
        ("analysis_error", "TEXT"),
        ("analysis_model", "TEXT"),
        ("analyzed_at", "TEXT"),
        ("selected_topics_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("discovery_objective", "TEXT"),
        ("discovery_queries_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("discovery_instructions", "TEXT"),
        ("conversation_id", "INTEGER REFERENCES chat_conversations(id) ON DELETE SET NULL"),
    ]
    for col_name, col_def in additions:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE research_uploads ADD COLUMN {col_name} {col_def}")  # noqa: S608


def _apply_schema(conn: sqlite3.Connection) -> None:
    global _fts5_available
    conn.executescript(_SCHEMA.read_text(encoding="utf-8"))
    _migrate_research_uploads(conn)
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


def doc_visibility_sql(alias: str = "d", user_id: int | None = None) -> tuple[str, tuple[Any, ...]]:
    """Return SQL predicate + params restricting docs to public items or user_id's private docs."""
    public_pred = (
        f"NOT EXISTS (SELECT 1 FROM research_uploads ru WHERE ru.doc_id = {alias}.id)"
        f" AND NOT EXISTS (SELECT 1 FROM research_discovery_sources rds WHERE rds.saved_doc_id = {alias}.id)"
        f" AND NOT EXISTS (SELECT 1 FROM research_session_sources rss WHERE rss.saved_doc_id = {alias}.id)"
    )
    if user_id is None:
        return (f"({public_pred})", ())
    return (
        f"(({public_pred})"
        f" OR EXISTS (SELECT 1 FROM research_uploads ru WHERE ru.doc_id = {alias}.id AND ru.user_id = ?)"
        f" OR EXISTS (SELECT 1 FROM research_discovery_sources rds WHERE rds.saved_doc_id = {alias}.id AND rds.user_id = ?)"
        f" OR EXISTS (SELECT 1 FROM research_session_sources rss WHERE rss.saved_doc_id = {alias}.id AND rss.user_id = ?))",
        (user_id, user_id, user_id),
    )


def get_hidden_doc_ids(user_id: int | None = None) -> set[str]:
    """Return doc_ids of private uploads and saved discovery sources not visible to user_id."""
    conn = get_conn()
    hidden: set[str] = set()
    tables = (
        ("research_uploads", "doc_id"),
        ("research_discovery_sources", "saved_doc_id"),
        ("research_session_sources", "saved_doc_id"),
    )
    if user_id is None:
        for tbl, col in tables:
            rows = conn.execute(f"SELECT {col} FROM {tbl} WHERE {col} IS NOT NULL").fetchall()  # noqa: S608
            hidden.update(str(r[0]) for r in rows)
    else:
        for tbl, col in tables:
            rows = conn.execute(
                f"SELECT {col} FROM {tbl} WHERE {col} IS NOT NULL AND user_id != ?",  # noqa: S608
                (user_id,),
            ).fetchall()
            hidden.update(str(r[0]) for r in rows)
    return hidden


def list_docs(
    *,
    limit: int = 50,
    offset: int = 0,
    order_by: str = "published_at DESC",
    user_id: int | None = None,
) -> list[sqlite3.Row]:
    # Allowlist to avoid SQL injection from order_by
    _allowed_order = {
        "published_at DESC", "published_at ASC",
        "fetched_at DESC", "fetched_at ASC",
        "word_count DESC",
    }
    if order_by not in _allowed_order:
        order_by = "published_at DESC"
    vis_sql, vis_params = doc_visibility_sql("docs", user_id)
    return get_conn().execute(
        f"SELECT * FROM docs WHERE {vis_sql} ORDER BY {order_by}, id ASC LIMIT ? OFFSET ?",  # noqa: S608
        (*vis_params, limit, offset),
    ).fetchall()


def count_docs() -> int:
    row = get_conn().execute("SELECT COUNT(*) FROM docs").fetchone()
    return int(row[0]) if row else 0


def list_docs_with_contents(
    *,
    user_id: int | None = None,
    limit: int = 5000,
) -> list[sqlite3.Row]:
    """Return docs joined with doc_contents, isolating private uploads and discovery sources."""
    conn = get_conn()
    vis_sql, vis_params = doc_visibility_sql("d", user_id)
    return conn.execute(
        f"""
        SELECT d.*, COALESCE(c.summary, '') AS summary, COALESCE(c.content, '') AS content
        FROM docs d
        LEFT JOIN doc_contents c ON c.doc_id = d.id
        WHERE {vis_sql}
        ORDER BY d.published_at DESC, d.id ASC
        LIMIT ?
        """,  # noqa: S608
        (*vis_params, limit),
    ).fetchall()


def can_user_access_doc(user_id: int, doc_id: str) -> bool:
    """Return True if doc is public or owned by user_id (upload or saved discovery source)."""
    conn = get_conn()
    is_private = conn.execute(
        """
        SELECT 1 FROM research_uploads WHERE doc_id = ?
        UNION ALL
        SELECT 1 FROM research_discovery_sources WHERE saved_doc_id = ?
        UNION ALL
        SELECT 1 FROM research_session_sources WHERE saved_doc_id = ?
        LIMIT 1
        """,
        (doc_id, doc_id, doc_id),
    ).fetchone()
    if is_private is None:
        return True
    owned = conn.execute(
        """
        SELECT 1 FROM research_uploads WHERE doc_id = ? AND user_id = ?
        UNION ALL
        SELECT 1 FROM research_discovery_sources WHERE saved_doc_id = ? AND user_id = ?
        UNION ALL
        SELECT 1 FROM research_session_sources WHERE saved_doc_id = ? AND user_id = ?
        LIMIT 1
        """,
        (doc_id, user_id, doc_id, user_id, doc_id, user_id),
    ).fetchone()
    return owned is not None


def get_research_upload_by_hash(user_id: int, content_hash: str) -> sqlite3.Row | None:
    """Return existing upload record for (user_id, content_hash), if any."""
    return get_conn().execute(
        "SELECT * FROM research_uploads WHERE user_id = ? AND content_hash = ?",
        (user_id, content_hash),
    ).fetchone()


def create_research_upload(
    *,
    user_id: int,
    doc_id: str,
    original_name: str,
    file_ext: str,
    file_size_bytes: int,
    content_hash: str,
    storage_path: str,
    page_count: int | None = None,
    status: str = "extracted",
    created_at: str | None = None,
) -> int:
    """Persist metadata for a user-uploaded research document."""
    ts = created_at or datetime.now(UTC).isoformat()
    conn = get_conn()
    cur = conn.execute(
        """
        INSERT INTO research_uploads
            (user_id, doc_id, original_name, file_ext, file_size_bytes,
             content_hash, storage_path, page_count, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            doc_id,
            original_name,
            file_ext,
            file_size_bytes,
            content_hash,
            storage_path,
            page_count,
            status,
            ts,
        ),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def list_user_uploads(user_id: int, *, limit: int = 50) -> list[sqlite3.Row]:
    """Return uploaded research documents belonging strictly to user_id."""
    return get_conn().execute(
        """
        SELECT ru.*, d.title, d.word_count
        FROM research_uploads ru
        JOIN docs d ON d.id = ru.doc_id
        WHERE ru.user_id = ?
        ORDER BY ru.created_at DESC, ru.id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()


def get_research_upload_for_doc(user_id: int, doc_id: str) -> sqlite3.Row | None:
    """Return research_uploads row (plus doc title/word_count) owned by user_id."""
    return get_conn().execute(
        """
        SELECT ru.*, d.title, d.word_count
        FROM research_uploads ru
        JOIN docs d ON d.id = ru.doc_id
        WHERE ru.user_id = ? AND ru.doc_id = ?
        LIMIT 1
        """,
        (user_id, doc_id),
    ).fetchone()


def set_research_upload_conversation(
    user_id: int,
    doc_id: str,
    conversation_id: int | None,
) -> None:
    """Associate an uploaded research document with a chat conversation owned by user_id."""
    if conversation_id is not None and get_conversation(conversation_id, user_id) is None:
        return
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_uploads
        SET conversation_id = ?
        WHERE user_id = ? AND doc_id = ?
        """,
        (conversation_id, user_id, doc_id),
    )
    conn.commit()


def update_research_analysis_status(
    user_id: int,
    doc_id: str,
    status: str,
    *,
    error: str | None = None,
) -> None:
    """Update lifecycle status (uploaded|extracted|analyzing|analyzed|failed) for an upload."""
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_uploads
        SET status = ?, analysis_error = ?
        WHERE user_id = ? AND doc_id = ?
        """,
        (status, error, user_id, doc_id),
    )
    conn.commit()


def save_research_analysis(
    user_id: int,
    doc_id: str,
    analysis_json: str,
    *,
    model: str,
    analyzed_at: str | None = None,
) -> None:
    """Persist validated analysis JSON and mark upload as analyzed."""
    ts = analyzed_at or datetime.now(UTC).isoformat()
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_uploads
        SET status = 'analyzed',
            analysis_json = ?,
            analysis_error = NULL,
            analysis_model = ?,
            analyzed_at = ?
        WHERE user_id = ? AND doc_id = ?
        """,
        (analysis_json, model, ts, user_id, doc_id),
    )
    conn.commit()


def save_research_selected_topics(
    user_id: int,
    doc_id: str,
    topics: list[str],
) -> bool:
    """Persist user-selected topics for an owned research upload. Returns True if updated."""
    conn = get_conn()
    cur = conn.execute(
        """
        UPDATE research_uploads
        SET selected_topics_json = ?
        WHERE user_id = ? AND doc_id = ?
        """,
        (json.dumps(topics, ensure_ascii=False), user_id, doc_id),
    )
    conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Research discovery query & source persistence (M3)
# ---------------------------------------------------------------------------


def save_research_discovery_queries(
    user_id: int,
    doc_id: str,
    *,
    objective: str,
    queries: list[dict[str, Any]],
    instructions: str = "",
) -> bool:
    """Persist generated search queries and objective on an owned research upload."""
    conn = get_conn()
    cur = conn.execute(
        """
        UPDATE research_uploads
        SET discovery_objective = ?,
            discovery_queries_json = ?,
            discovery_instructions = ?
        WHERE user_id = ? AND doc_id = ?
        """,
        (objective, json.dumps(queries, ensure_ascii=False), instructions, user_id, doc_id),
    )
    conn.commit()
    return cur.rowcount > 0


def upsert_discovery_source(
    *,
    user_id: int,
    origin_doc_id: str,
    topic_name: str,
    url: str,
    title: str,
    domain: str = "",
    source_type: str = "other",
    published_at: str | None = None,
    updated_at: str | None = None,
    description: str = "",
    relevance_reason: str = "",
    extraction_status: str = "found",
    extraction_error: str | None = None,
    extracted_text: str = "",
    word_count: int = 0,
    content_hash: str = "",
    created_at: str | None = None,
) -> int:
    """Insert or refresh a discovered external source scoped to (user_id, origin_doc_id, url)."""
    ts = created_at or datetime.now(UTC).isoformat()
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO research_discovery_sources (
            user_id, origin_doc_id, topic_name, url, title, domain, source_type,
            published_at, updated_at, description, relevance_reason,
            extraction_status, extraction_error, extracted_text, word_count,
            content_hash, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id, origin_doc_id, url) DO UPDATE SET
            topic_name        = excluded.topic_name,
            title             = CASE WHEN excluded.title != '' THEN excluded.title ELSE research_discovery_sources.title END,
            domain            = excluded.domain,
            source_type       = excluded.source_type,
            published_at      = COALESCE(excluded.published_at, research_discovery_sources.published_at),
            updated_at        = COALESCE(excluded.updated_at, research_discovery_sources.updated_at),
            description       = excluded.description,
            relevance_reason  = excluded.relevance_reason,
            extraction_status = excluded.extraction_status,
            extraction_error  = excluded.extraction_error,
            extracted_text    = CASE WHEN excluded.extracted_text != '' THEN excluded.extracted_text ELSE research_discovery_sources.extracted_text END,
            word_count        = CASE WHEN excluded.word_count > 0 THEN excluded.word_count ELSE research_discovery_sources.word_count END,
            content_hash      = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE research_discovery_sources.content_hash END
        """,
        (
            user_id,
            origin_doc_id,
            topic_name,
            url,
            title,
            domain,
            source_type,
            published_at,
            updated_at,
            description,
            relevance_reason,
            extraction_status,
            extraction_error,
            extracted_text,
            word_count,
            content_hash,
            ts,
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM research_discovery_sources WHERE user_id = ? AND origin_doc_id = ? AND url = ?",
        (user_id, origin_doc_id, url),
    ).fetchone()
    return int(row["id"]) if row else 0


def list_discovery_sources(
    user_id: int,
    origin_doc_id: str,
    *,
    limit: int = 40,
) -> list[sqlite3.Row]:
    """Return discovered sources (without full extracted_text blob) for an owned upload."""
    return get_conn().execute(
        """
        SELECT id, user_id, origin_doc_id, topic_name, url, title, domain, source_type,
               published_at, updated_at, description, relevance_reason,
               extraction_status, extraction_error, word_count, content_hash,
               saved_doc_id, save_status, created_at
        FROM research_discovery_sources
        WHERE user_id = ? AND origin_doc_id = ?
        ORDER BY
            CASE save_status WHEN 'saved' THEN 0 ELSE 1 END,
            CASE extraction_status WHEN 'extracted' THEN 0 WHEN 'found' THEN 1 ELSE 2 END,
            id ASC
        LIMIT ?
        """,
        (user_id, origin_doc_id, limit),
    ).fetchall()


def get_discovery_source(user_id: int, source_id: int) -> sqlite3.Row | None:
    """Return a single discovered source strictly owned by user_id."""
    return get_conn().execute(
        "SELECT * FROM research_discovery_sources WHERE user_id = ? AND id = ? LIMIT 1",
        (user_id, source_id),
    ).fetchone()


def mark_discovery_source_saved(user_id: int, source_id: int, saved_doc_id: str) -> None:
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_discovery_sources
        SET saved_doc_id = ?, save_status = 'saved', extraction_error = NULL
        WHERE user_id = ? AND id = ?
        """,
        (saved_doc_id, user_id, source_id),
    )
    conn.commit()


def mark_discovery_source_save_failed(user_id: int, source_id: int, error: str) -> None:
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_discovery_sources
        SET save_status = 'failed', extraction_error = ?
        WHERE user_id = ? AND id = ?
        """,
        (error[:400], user_id, source_id),
    )
    conn.commit()


def get_research_session_doc_scopes(
    user_id: int,
    origin_doc_id: str,
) -> tuple[str | None, set[str]]:
    """Return (origin_doc_id if owned else None, set of saved discovered doc_ids for user)."""
    upload = get_research_upload_for_doc(user_id, origin_doc_id)
    if upload is None:
        return None, set()
    rows = get_conn().execute(
        """
        SELECT saved_doc_id FROM research_discovery_sources
        WHERE user_id = ? AND origin_doc_id = ? AND save_status = 'saved' AND saved_doc_id IS NOT NULL
        """,
        (user_id, origin_doc_id),
    ).fetchall()
    return origin_doc_id, {str(r["saved_doc_id"]) for r in rows}


# ---------------------------------------------------------------------------
# User Library listing & safe deletion (M5)
# ---------------------------------------------------------------------------


def list_user_library_items(user_id: int) -> list[dict[str, Any]]:
    """Return all user-owned Library items (uploads + saved discovered sources)."""
    conn = get_conn()
    items: list[dict[str, Any]] = []

    upload_rows = conn.execute(
        """
        SELECT ru.*, d.title, d.type AS doc_type, d.source, d.published_at,
               d.word_count, d.topics
        FROM research_uploads ru
        JOIN docs d ON d.id = ru.doc_id
        WHERE ru.user_id = ?
        ORDER BY ru.created_at DESC, ru.id DESC
        """,
        (user_id,),
    ).fetchall()
    for r in upload_rows:
        d = dict(r)
        selected_topics: list[str] = []
        try:
            parsed = json.loads(d.get("selected_topics_json") or "[]")
            if isinstance(parsed, list):
                selected_topics = [str(t) for t in parsed]
        except Exception:
            selected_topics = []
        has_analysis = bool(d.get("analysis_json"))
        items.append(
            {
                "doc_id": str(d["doc_id"]),
                "origin_kind": "upload",
                "provenance": "Uploaded Document",
                "title": str(d.get("title") or d.get("original_name") or d["doc_id"]),
                "doc_type": str(d.get("file_ext") or d.get("doc_type") or "").lstrip(".").upper() or "FILE",
                "source": str(d.get("source") or "Research Upload"),
                "date": str(d.get("created_at") or "")[:10],
                "file_size_bytes": int(d.get("file_size_bytes") or 0),
                "page_count": d.get("page_count"),
                "word_count": int(d.get("word_count") or 0),
                "analysis_status": str(d.get("status") or "extracted"),
                "has_analysis": has_analysis,
                "topics": selected_topics,
                "original_name": str(d.get("original_name") or ""),
                "external_url": None,
                "created_at": str(d.get("created_at") or ""),
            }
        )

    disc_rows = conn.execute(
        """
        SELECT rds.*, d.title AS doc_title, d.source AS doc_source, d.type AS doc_type,
               d.published_at AS doc_published_at, d.word_count AS doc_word_count,
               origin_d.title AS origin_title
        FROM research_discovery_sources rds
        JOIN docs d ON d.id = rds.saved_doc_id
        LEFT JOIN docs origin_d ON origin_d.id = rds.origin_doc_id
        WHERE rds.user_id = ? AND rds.save_status = 'saved' AND rds.saved_doc_id IS NOT NULL
        ORDER BY rds.created_at DESC, rds.id DESC
        """,
        (user_id,),
    ).fetchall()
    for r in disc_rows:
        d = dict(r)
        items.append(
            {
                "doc_id": str(d["saved_doc_id"]),
                "origin_kind": "discovered",
                "provenance": (
                    f"Discovered from: {d['origin_title']}"
                    if d.get("origin_title")
                    else "Discovered Research Source"
                ),
                "title": str(d.get("doc_title") or d.get("title") or d["saved_doc_id"]),
                "doc_type": str(d.get("source_type") or d.get("doc_type") or "article").replace("_", " "),
                "source": str(d.get("domain") or d.get("doc_source") or "External Web"),
                "date": str(d.get("published_at") or d.get("created_at") or "")[:10],
                "file_size_bytes": None,
                "page_count": None,
                "word_count": int(d.get("doc_word_count") or d.get("word_count") or 0),
                "analysis_status": "saved_source",
                "has_analysis": False,
                "topics": [str(d["topic_name"])] if d.get("topic_name") else [],
                "original_name": "",
                "external_url": str(d.get("url") or "") or None,
                "created_at": str(d.get("created_at") or ""),
            }
        )

    sess_rows = conn.execute(
        """
        SELECT rss.*, rs.main_topic, rs.research_question,
               d.title AS doc_title, d.source AS doc_source, d.word_count AS doc_word_count
        FROM research_session_sources rss
        JOIN research_sessions rs ON rs.id = rss.session_id
        JOIN docs d ON d.id = rss.saved_doc_id
        WHERE rss.user_id = ? AND rss.save_status = 'saved' AND rss.saved_doc_id IS NOT NULL
        ORDER BY rss.retrieved_at DESC, rss.id DESC
        """,
        (user_id,),
    ).fetchall()
    seen_doc_ids = {it["doc_id"] for it in items}
    for r in sess_rows:
        d = dict(r)
        did = str(d["saved_doc_id"])
        if did in seen_doc_ids:
            continue
        seen_doc_ids.add(did)
        topics_list: list[str] = []
        try:
            parsed_t = json.loads(d.get("related_topics_json") or "[]")
            if isinstance(parsed_t, list):
                topics_list = [str(t) for t in parsed_t]
        except Exception:
            topics_list = []
        if not topics_list and d.get("main_topic"):
            topics_list = [str(d["main_topic"])]
        items.append(
            {
                "doc_id": did,
                "origin_kind": "discovered",
                "provenance": f"Research ({d.get('provider') or 'academic'}): {d.get('main_topic') or d.get('research_question') or 'Session'}",
                "title": str(d.get("doc_title") or d.get("title") or did),
                "doc_type": str(d.get("source_type") or "unknown").replace("_", " "),
                "source": str(d.get("venue") or d.get("doc_source") or d.get("provider") or "Research"),
                "date": str(d.get("published_at") or d.get("year") or d.get("retrieved_at") or "")[:10],
                "file_size_bytes": None,
                "page_count": None,
                "word_count": int(d.get("doc_word_count") or 0),
                "analysis_status": "saved_source",
                "has_analysis": False,
                "topics": topics_list,
                "original_name": "",
                "external_url": str(d.get("url") or "") or None,
                "created_at": str(d.get("retrieved_at") or ""),
            }
        )

    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items


def delete_user_library_doc(user_id: int, doc_id: str) -> tuple[bool, str | None, str | None]:
    """
    Safely delete a user-owned document (upload or saved discovered source).

    Returns (deleted: bool, storage_path_to_unlink: str | None, error: str | None).
    Never deletes canonical/public corpus docs or docs owned by another user.
    """
    conn = get_conn()
    upload_row = conn.execute(
        "SELECT id, storage_path FROM research_uploads WHERE user_id = ? AND doc_id = ? LIMIT 1",
        (user_id, doc_id),
    ).fetchone()
    disc_row = conn.execute(
        "SELECT id FROM research_discovery_sources WHERE user_id = ? AND saved_doc_id = ? LIMIT 1",
        (user_id, doc_id),
    ).fetchone()
    sess_row = conn.execute(
        "SELECT id FROM research_session_sources WHERE user_id = ? AND saved_doc_id = ? LIMIT 1",
        (user_id, doc_id),
    ).fetchone()

    if upload_row is None and disc_row is None and sess_row is None:
        return False, None, "Document not found in your personal library."

    storage_path = str(upload_row["storage_path"]) if upload_row is not None else None

    try:
        conn.execute("DELETE FROM events WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM saved WHERE doc_id = ?", (doc_id,))
        if upload_row is not None:
            conn.execute(
                "DELETE FROM research_discovery_sources WHERE user_id = ? AND origin_doc_id = ?",
                (user_id, doc_id),
            )
            conn.execute(
                "DELETE FROM research_uploads WHERE user_id = ? AND doc_id = ?",
                (user_id, doc_id),
            )
        if disc_row is not None:
            conn.execute(
                "DELETE FROM research_discovery_sources WHERE user_id = ? AND saved_doc_id = ?",
                (user_id, doc_id),
            )
        if sess_row is not None:
            conn.execute(
                "DELETE FROM research_session_sources WHERE user_id = ? AND saved_doc_id = ?",
                (user_id, doc_id),
            )
        conn.execute("DELETE FROM doc_contents WHERE doc_id = ?", (doc_id,))
        if _fts5_available:
            conn.execute("DELETE FROM docs_fts WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
        conn.commit()
    except Exception as exc:
        conn.rollback()
        return False, None, f"Failed to delete document records: {exc}"

    return True, storage_path, None


# ---------------------------------------------------------------------------
# Dynamic Research Session & Academic Source helpers (M6)
# ---------------------------------------------------------------------------


def create_research_session(
    *,
    user_id: int,
    research_question: str,
    main_topic: str,
    dynamic_topics: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    provider_status: dict[str, Any],
    scholar_url: str,
    origin_doc_id: str | None = None,
    created_at: str | None = None,
) -> int:
    ts = created_at or datetime.now(UTC).isoformat()
    conn = get_conn()
    cur = conn.execute(
        """
        INSERT INTO research_sessions (
            user_id, origin_doc_id, research_question, main_topic,
            dynamic_topics_json, queries_json, provider_status_json, scholar_url, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            origin_doc_id,
            research_question[:300],
            main_topic[:140],
            json.dumps(dynamic_topics, ensure_ascii=False),
            json.dumps(queries, ensure_ascii=False),
            json.dumps(provider_status, ensure_ascii=False),
            scholar_url,
            ts,
        ),
    )
    conn.commit()
    return cur.lastrowid  # type: ignore[return-value]


def get_research_session(user_id: int, session_id: int) -> sqlite3.Row | None:
    return get_conn().execute(
        "SELECT * FROM research_sessions WHERE user_id = ? AND id = ? LIMIT 1",
        (user_id, session_id),
    ).fetchone()


def list_research_sessions(user_id: int, *, limit: int = 10) -> list[sqlite3.Row]:
    return get_conn().execute(
        "SELECT * FROM research_sessions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()


def insert_research_session_sources(
    session_id: int,
    user_id: int,
    sources: list[dict[str, Any]],
) -> None:
    conn = get_conn()
    for src in sources:
        conn.execute(
            """
            INSERT OR IGNORE INTO research_session_sources (
                session_id, user_id, provider, providers_json, title, url,
                authors_json, abstract, year, published_at, venue, doi,
                open_access_url, is_open_access, source_type, peer_review_status,
                citation_count, related_topics_json, relevance_score, extracted_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                user_id,
                str(src.get("provider") or "unknown"),
                json.dumps(src.get("providers") or [], ensure_ascii=False),
                str(src.get("title") or ""),
                str(src.get("url") or ""),
                json.dumps(src.get("authors") or [], ensure_ascii=False),
                str(src.get("abstract") or ""),
                src.get("year"),
                src.get("published_at"),
                str(src.get("venue") or ""),
                src.get("doi"),
                src.get("open_access_url"),
                1 if src.get("is_open_access") else 0,
                str(src.get("source_type") or "unknown"),
                str(src.get("peer_review_status") or "unknown"),
                src.get("citation_count"),
                json.dumps(src.get("related_topics") or [], ensure_ascii=False),
                float(src.get("relevance_score") or 0.0),
                str(src.get("extracted_text") or ""),
            ),
        )
    conn.commit()


def list_research_session_sources(user_id: int, session_id: int) -> list[sqlite3.Row]:
    return get_conn().execute(
        """
        SELECT id, session_id, user_id, provider, providers_json, title, url,
               authors_json, abstract, year, published_at, venue, doi,
               open_access_url, is_open_access, source_type, peer_review_status,
               citation_count, related_topics_json, relevance_score,
               saved_doc_id, save_status, retrieved_at
        FROM research_session_sources
        WHERE user_id = ? AND session_id = ?
        ORDER BY
            CASE save_status WHEN 'saved' THEN 0 ELSE 1 END,
            relevance_score DESC,
            id ASC
        """,
        (user_id, session_id),
    ).fetchall()


def get_research_session_source(user_id: int, source_id: int) -> sqlite3.Row | None:
    return get_conn().execute(
        "SELECT * FROM research_session_sources WHERE user_id = ? AND id = ? LIMIT 1",
        (user_id, source_id),
    ).fetchone()


def mark_research_session_source_saved(user_id: int, source_id: int, saved_doc_id: str) -> None:
    conn = get_conn()
    conn.execute(
        """
        UPDATE research_session_sources
        SET saved_doc_id = ?, save_status = 'saved'
        WHERE user_id = ? AND id = ?
        """,
        (saved_doc_id, user_id, source_id),
    )
    conn.commit()


def get_unified_session_doc_scopes(
    user_id: int,
    session_id: int,
) -> tuple[str | None, set[str], set[str]]:
    """Return (origin_doc_id, academic_doc_ids, web_doc_ids) for an owned M6 research session."""
    sess = get_research_session(user_id, session_id)
    if sess is None:
        return None, set(), set()
    origin_doc_id = str(sess["origin_doc_id"]) if sess["origin_doc_id"] else None
    rows = get_conn().execute(
        """
        SELECT saved_doc_id, source_type, provider
        FROM research_session_sources
        WHERE user_id = ? AND session_id = ? AND save_status = 'saved' AND saved_doc_id IS NOT NULL
        """,
        (user_id, session_id),
    ).fetchall()
    academic_ids: set[str] = set()
    web_ids: set[str] = set()
    for r in rows:
        did = str(r["saved_doc_id"])
        stype = str(r["source_type"] or "")
        prov = str(r["provider"] or "")
        if stype in {"journal_article", "conference_paper", "preprint", "book_chapter"} or prov in {
            "semantic_scholar",
            "openalex",
            "crossref",
            "arxiv",
        }:
            academic_ids.add(did)
        else:
            web_ids.add(did)
    return origin_doc_id, academic_ids, web_ids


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
        ORDER BY ts DESC, id DESC LIMIT 1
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


def add_onboarding_interest(user_id: int, topic: str) -> None:
    """Add a selected onboarding interest without discarding inferred interests."""
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO interests (user_id, topic, source, weight)
        VALUES (?, ?, 'onboarding', 1.0)
        ON CONFLICT(user_id, topic) DO UPDATE SET
            source = 'onboarding',
            updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        """,
        (user_id, topic.strip()),
    )
    conn.commit()


def remove_onboarding_interest(user_id: int, topic: str) -> bool:
    """Remove an onboarding-selected interest for user_id. Returns True if deleted."""
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM interests WHERE user_id = ? AND topic = ? AND source = 'onboarding'",
        (user_id, topic.strip()),
    )
    conn.commit()
    return cur.rowcount > 0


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
) -> bool:
    """Update a conversation's title and updated_at timestamp. Returns True if updated."""
    ts = now_iso or datetime.now(UTC).isoformat()
    conn = get_conn()
    cur = conn.execute(
        """
        UPDATE chat_conversations
        SET title = ?, updated_at = ?
        WHERE id = ? AND user_id = ?
        """,
        (title[:120] or "New Conversation", ts, conversation_id, user_id),
    )
    conn.commit()
    return cur.rowcount > 0


def delete_conversation(conversation_id: int, user_id: int) -> bool:
    """Delete a conversation (and cascading messages) strictly owned by user_id."""
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM chat_conversations WHERE id = ? AND user_id = ?",
        (conversation_id, user_id),
    )
    conn.commit()
    return cur.rowcount > 0


def clear_conversations(user_id: int) -> int:
    """Delete all conversations (and cascading messages) owned by user_id."""
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM chat_conversations WHERE user_id = ?",
        (user_id,),
    )
    conn.commit()
    return cur.rowcount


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



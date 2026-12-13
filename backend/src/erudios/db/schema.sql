-- erudios/db/schema.sql
-- SQLite schema for mini-erudios (M3)
-- Applied by repo.py on first connection via CREATE TABLE IF NOT EXISTS.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- -------------------------------------------------------------------------
-- Users
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    NOT NULL UNIQUE,
    password_hash   TEXT    NOT NULL,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    is_simulated    INTEGER NOT NULL DEFAULT 0  -- 1 for bot accounts
);

-- -------------------------------------------------------------------------
-- Sessions (server-side; cookie holds only session_token)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sessions (
    session_token   TEXT    PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    expires_at      TEXT    NOT NULL
);

-- -------------------------------------------------------------------------
-- Document index (mirror of corpus metadata; no full text stored here)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS docs (
    id              TEXT    PRIMARY KEY,  -- sha1(canonical_url)
    url             TEXT    NOT NULL,
    title           TEXT    NOT NULL DEFAULT '',
    source          TEXT    NOT NULL DEFAULT '',
    type            TEXT    NOT NULL DEFAULT 'article',  -- article|docs|repo
    language        TEXT    NOT NULL DEFAULT 'en',
    published_at    TEXT,                -- ISO-8601 or NULL
    fetched_at      TEXT    NOT NULL,
    word_count      INTEGER NOT NULL DEFAULT 0,
    topics          TEXT    NOT NULL DEFAULT '[]'  -- JSON array of topic slugs
);

-- -------------------------------------------------------------------------
-- Events
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    doc_id          TEXT    NOT NULL REFERENCES docs(id),
    type            TEXT    NOT NULL,  -- impression|open|read|save|dismiss|rate
    ts              TEXT    NOT NULL,  -- ISO-8601 UTC
    dwell_seconds   REAL,              -- NULL for non-read events
    value           INTEGER,           -- for rate events: 1–5; NULL otherwise
    rank_position   INTEGER,           -- position in feed (1-based), NULL for direct actions
    shelf           TEXT,              -- feed shelf name (e.g. "recency", "explore")
    request_id      TEXT               -- groups events from same feed render
);

CREATE INDEX IF NOT EXISTS idx_events_user_doc ON events(user_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_events_ts        ON events(ts);

-- -------------------------------------------------------------------------
-- User meta-preferences (level, languages; from onboarding)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS user_meta (
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key             TEXT    NOT NULL,   -- e.g. "level", "languages"
    value           TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, key)
);

-- -------------------------------------------------------------------------
-- Saved docs
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS saved (
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    doc_id          TEXT    NOT NULL REFERENCES docs(id),
    saved_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, doc_id)
);

-- -------------------------------------------------------------------------
-- User interests (from onboarding + inferred; scrutable profile)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS interests (
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    topic           TEXT    NOT NULL,  -- taxonomy slug
    source          TEXT    NOT NULL DEFAULT 'onboarding',  -- onboarding|inferred
    weight          REAL    NOT NULL DEFAULT 1.0,
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, topic)
);

-- -------------------------------------------------------------------------
-- Muted topics (scrutable profile silencing)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS muted_topics (
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    topic           TEXT    NOT NULL,
    muted_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, topic)
);

-- -------------------------------------------------------------------------
-- Conversational RAG Chat sessions & messages
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chat_conversations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title           TEXT    NOT NULL DEFAULT 'New Conversation',
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role            TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
    content         TEXT    NOT NULL,
    sources_json    TEXT    NOT NULL DEFAULT '[]',
    knowledge_usage TEXT    NOT NULL DEFAULT '',
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_chat_conv_user ON chat_conversations(user_id, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_chat_msg_conv  ON chat_messages(conversation_id, id ASC);

-- -------------------------------------------------------------------------
-- Full-text content cache & FTS5 search index
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS doc_contents (
    doc_id          TEXT    PRIMARY KEY REFERENCES docs(id) ON DELETE CASCADE,
    summary         TEXT    NOT NULL DEFAULT '',
    content         TEXT    NOT NULL DEFAULT ''
);

-- -------------------------------------------------------------------------
-- User-uploaded research documents (PDF, DOCX, Markdown)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS research_uploads (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id                 INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    doc_id                  TEXT    NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
    original_name           TEXT    NOT NULL,
    file_ext                TEXT    NOT NULL,
    file_size_bytes         INTEGER NOT NULL,
    content_hash            TEXT    NOT NULL,
    storage_path            TEXT    NOT NULL,
    page_count              INTEGER,
    status                  TEXT    NOT NULL DEFAULT 'extracted',
    analysis_json           TEXT,
    analysis_error          TEXT,
    analysis_model          TEXT,
    analyzed_at             TEXT,
    selected_topics_json    TEXT    NOT NULL DEFAULT '[]',
    discovery_objective     TEXT,
    discovery_queries_json  TEXT    NOT NULL DEFAULT '[]',
    discovery_instructions  TEXT,
    conversation_id         INTEGER REFERENCES chat_conversations(id) ON DELETE SET NULL,
    created_at              TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(user_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_research_uploads_user ON research_uploads(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_uploads_doc  ON research_uploads(doc_id);

-- -------------------------------------------------------------------------
-- Discovered external research sources scoped to user + origin uploaded doc
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS research_discovery_sources (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    origin_doc_id     TEXT    NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
    topic_name        TEXT    NOT NULL,
    url               TEXT    NOT NULL,
    title             TEXT    NOT NULL,
    domain            TEXT    NOT NULL DEFAULT '',
    source_type       TEXT    NOT NULL DEFAULT 'other',
    published_at      TEXT,
    updated_at        TEXT,
    description       TEXT    NOT NULL DEFAULT '',
    relevance_reason  TEXT    NOT NULL DEFAULT '',
    extraction_status TEXT    NOT NULL DEFAULT 'found',
    extraction_error  TEXT,
    extracted_text    TEXT    NOT NULL DEFAULT '',
    word_count        INTEGER NOT NULL DEFAULT 0,
    content_hash      TEXT    NOT NULL DEFAULT '',
    saved_doc_id      TEXT    REFERENCES docs(id) ON DELETE SET NULL,
    save_status       TEXT    NOT NULL DEFAULT 'unsaved',
    created_at        TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(user_id, origin_doc_id, url)
);

CREATE INDEX IF NOT EXISTS idx_research_disc_user_origin ON research_discovery_sources(user_id, origin_doc_id);
CREATE INDEX IF NOT EXISTS idx_research_disc_saved_doc   ON research_discovery_sources(saved_doc_id);

-- -------------------------------------------------------------------------
-- Dynamic Research Sessions & Unified Academic/Web Results (M6)
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS research_sessions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id            INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    origin_doc_id      TEXT    REFERENCES docs(id) ON DELETE SET NULL,
    research_question  TEXT    NOT NULL,
    main_topic         TEXT    NOT NULL DEFAULT '',
    dynamic_topics_json TEXT   NOT NULL DEFAULT '[]',
    queries_json       TEXT    NOT NULL DEFAULT '[]',
    provider_status_json TEXT  NOT NULL DEFAULT '{}',
    scholar_url        TEXT    NOT NULL DEFAULT '',
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS research_session_sources (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         INTEGER NOT NULL REFERENCES research_sessions(id) ON DELETE CASCADE,
    user_id            INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    provider           TEXT    NOT NULL,
    providers_json     TEXT    NOT NULL DEFAULT '[]',
    title              TEXT    NOT NULL,
    url                TEXT    NOT NULL,
    authors_json       TEXT    NOT NULL DEFAULT '[]',
    abstract           TEXT    NOT NULL DEFAULT '',
    year               INTEGER,
    published_at       TEXT,
    venue              TEXT    NOT NULL DEFAULT '',
    doi                TEXT,
    open_access_url    TEXT,
    is_open_access     INTEGER NOT NULL DEFAULT 0,
    source_type        TEXT    NOT NULL DEFAULT 'unknown',
    peer_review_status TEXT    NOT NULL DEFAULT 'unknown',
    citation_count     INTEGER,
    related_topics_json TEXT   NOT NULL DEFAULT '[]',
    relevance_score    REAL    NOT NULL DEFAULT 0.0,
    extracted_text     TEXT    NOT NULL DEFAULT '',
    saved_doc_id       TEXT    REFERENCES docs(id) ON DELETE SET NULL,
    save_status        TEXT    NOT NULL DEFAULT 'unsaved',
    retrieved_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(session_id, url)
);

CREATE INDEX IF NOT EXISTS idx_rsess_user ON research_sessions(user_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_rssrc_session ON research_session_sources(session_id, relevance_score DESC);
CREATE INDEX IF NOT EXISTS idx_rssrc_saved_doc ON research_session_sources(saved_doc_id);




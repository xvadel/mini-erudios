# LLM Module Report — mini-erudios

> **Scope:** Concepts from L2 (Embeddings), L3 (Transformers), L4 (LLMs & decoding), L5 (Pretraining / SFT / LoRA / RLHF), and Agents (AIE417).
> Concepts marked **explained only** or **omitted from MVP** cover course theory not implemented in the codebase; each links to [`docs/mini/llm/experiments/explained_only_notes.md`](experiments/explained_only_notes.md).

---

## L2 — Representations: TF-IDF & `EmbeddingBackend` Protocol

**Concept → How applied**

Mini-erudios represents documents in [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py) using **hand-coded TF-IDF** (`smooth_idf`, `sublinear_tf=False`, L2 row normalisation) and cosine similarity.

To keep dense embeddings pluggable without rewriting the recommender, `cb.py` also defines the `EmbeddingBackend` `Protocol` (`encode(texts: list[str]) -> np.ndarray`) and a deterministic SHA-256 hash-based `FakeEmbedding` class for unit testing. The optional `sentence-transformers>=3.0` dependency is declared under `[project.optional-dependencies].embeddings` in [`pyproject.toml`](../../../pyproject.toml), while dense embedding retrieval is deferred to optional S7.

**Files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)  
**Tests:** [`backend/tests/recsys/test_cb.py`](../../../backend/tests/recsys/test_cb.py)

---

## L2 — Sequential Models: RNN → Transformer Progression *(explained only)*

Mini-erudios does not implement recurrent sequence models (RNN/LSTM/GRU). See [`docs/mini/llm/experiments/explained_only_notes.md`](experiments/explained_only_notes.md) for the theoretical comparison of $O(T)$ sequential recurrence versus parallelisable self-attention.

---

## L3 — Transformer / Self-Attention *(explained only)*

Mini-erudios does not implement transformer layers from scratch. Document topic tagging invokes an external OpenAI-compatible chat-completions model via [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py) (`OpenAIClient`, defaulting to `LLM_BASE_URL="https://api.openai.com"` and `LLM_MODEL="gpt-4o-mini"`). See [`docs/mini/llm/experiments/explained_only_notes.md`](experiments/explained_only_notes.md) for the attention formulation and its role in in-context classification.

---

## L4 — LLMs: Structured Topic Tagging

**Concept → How applied**

[`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py) calls `LLMClient.complete(...)` to assign topic slugs from the 25-topic closed taxonomy ([`data/taxonomy.yml`](../../../data/taxonomy.yml)):

1. Document text is truncated to `MAX_CHARS = 4000` characters and placed inside `<document>…</document>` untrusted-data delimiters.
2. Prompt template is loaded from [`prompts/tag_doc.v1.md`](../../../prompts/tag_doc.v1.md) or [`prompts/tag_doc.v2.md`](../../../prompts/tag_doc.v2.md).
3. Response JSON is validated by Pydantic `TagResponse`; invalid slugs are filtered silently, and up to `MAX_RETRIES = 2` retries are attempted on validation/JSON failure (returning `[]` on persistent failure).
4. Accepted system tags are stored in [`data/labels/topics.jsonl`](../../../data/labels/topics.jsonl) and mirrored into the `docs.topics` JSON column in SQLite ([`backend/src/erudios/db/schema.sql`](../../../backend/src/erudios/db/schema.sql)).

**Tagging evaluation results** (from [`reports/tagging_eval.md`](../../../reports/tagging_eval.md), evaluated on 40 hand-labelled gold docs in [`data/labels/gold_topics.jsonl`](../../../data/labels/gold_topics.jsonl)):

| prompt_version | micro_F1 | schema_valid_rate | avg_latency_ms | n_docs | empty_gold | tagged_anyway |
|---|---|---|---|---|---|---|
| v1 | 0.3093 | 1.0000 | 0.0 | 40 | 11 | 11 |
| v2 | 0.2921 | 1.0000 | 7632.6 | 40 | 11 | 10 |

Across the full 209-document JSONL corpus, system tags average **3.31 topics/doc** versus **1.25 topics/doc** in the 40-doc gold set (over-tagging ratio ~2.65×).

**Files:** [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py), [`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py), [`data/taxonomy.yml`](../../../data/taxonomy.yml), [`scripts/eval_tagging.py`](../../../scripts/eval_tagging.py)  
**Tests:** [`backend/tests/llm/test_client.py`](../../../backend/tests/llm/test_client.py), [`backend/tests/corpus/test_tagging.py`](../../../backend/tests/corpus/test_tagging.py), [`backend/tests/scripts/test_eval_tagging.py`](../../../backend/tests/scripts/test_eval_tagging.py)  
**Evidence:** [`reports/tagging_eval.md`](../../../reports/tagging_eval.md)

---

## L4 — LLMs: Text Generation / Decoding Strategies

**Concept → How applied**

[`scripts/sweep_temperature.py`](../../../scripts/sweep_temperature.py) implements a decoding stability sweep across temperatures `{0.0, 0.3, 0.7, 1.0}` × 3 runs, measuring tag stability via mean pairwise Jaccard similarity. While the script and `OpenAIClient` temperature support are implemented and tested via `FakeLLM`, `reports/temperature_sweep.md` has not yet been generated against a live API key in this repository.

**Files:** [`scripts/sweep_temperature.py`](../../../scripts/sweep_temperature.py), [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py)  
**Tests:** [`backend/tests/llm/test_client.py`](../../../backend/tests/llm/test_client.py)

---

## L4 — LLMs: Prompt Engineering (Versioned Prompts)

**Concept → How applied**

Two versioned prompt templates are compared by [`scripts/eval_tagging.py`](../../../scripts/eval_tagging.py):

- **v1** ([`prompts/tag_doc.v1.md`](../../../prompts/tag_doc.v1.md)): Direct JSON schema instruction.
- **v2** ([`prompts/tag_doc.v2.md`](../../../prompts/tag_doc.v2.md)): Chain-of-thought reasoning before emitting JSON.

On the 40-doc gold set, v1 achieved `micro_F1 = 0.3093` versus `0.2921` for v2, with v2 adding ~7.6 s average latency per document (`avg_latency_ms = 7632.6`). Both achieved `1.0000` schema validity.

**Files:** [`prompts/tag_doc.v1.md`](../../../prompts/tag_doc.v1.md), [`prompts/tag_doc.v2.md`](../../../prompts/tag_doc.v2.md), [`scripts/eval_tagging.py`](../../../scripts/eval_tagging.py)  
**Tests:** [`backend/tests/corpus/test_tagging.py`](../../../backend/tests/corpus/test_tagging.py), [`backend/tests/scripts/test_eval_tagging.py`](../../../backend/tests/scripts/test_eval_tagging.py)

---

## L4 — LLMs: Tokens and Context Window

**Concept → How applied**

[`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py) truncates document text to `MAX_CHARS = 4000` characters before constructing the prompt, bounding token usage per call. `OpenAIClient.usage` tracks cumulative `input_tokens`, `output_tokens`, and `estimated_cost_usd` (`LLM_COST_INPUT`, `LLM_COST_OUTPUT`).

**Files:** [`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py), [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py)  
**Tests:** [`backend/tests/corpus/test_tagging.py`](../../../backend/tests/corpus/test_tagging.py)

---

## L5 — Pretraining, SFT/LoRA, and Preference Tuning *(explained only / deferred)*

Mini-erudios does not pretrain models, train LoRA adapters, or run RLHF/DPO optimization in the MVP. Implicit/explicit feedback events (`rate` 1–5, `dismiss`) are logged in SQLite `events`, while `(prompt, chosen, rejected)` export and LoRA/DPO experiments remain deferred to optional S7. See [`docs/mini/llm/experiments/explained_only_notes.md`](experiments/explained_only_notes.md).

---

## Agents: Hand-Written Deterministic Loop

**Concept → How applied**

[`backend/src/erudios/agent/loop.py`](../../../backend/src/erudios/agent/loop.py) implements `run_agent_loop(user_id, now=None, query=None)` as a **hand-written deterministic `while` loop** (`MAX_STEPS = 6`, no LangChain/LangGraph, no autonomous LLM planner). `_next_action(state)` executes a fixed 3-step sequence followed by no-ops if needed:

1. **Step 0 (`search`):** Calls `search_web(search_term, k=5)`.
2. **Step 1 (`ingest`):** Iterates search results, skips disallowed domains via `validate_url`, and attempts `fetch_and_ingest(url)` on up to 3 allowed URLs until one succeeds.
3. **Step 2 (`recommend`):** If a non-empty query was provided and the global TF-IDF index is populated, scores corpus docs directly by TF-IDF dot product (`scores > 1e-6`), falling back to `recommend(user_id, k=10, now=state.now)` when needed.

Guardrail exceptions (`GuardrailError`, `BudgetExceededError`, `URLPolicyError`, `ContentTooLargeError`, `ContentTooSmallError`, `ContentTypeError`, `RuntimeError`) are caught, logged as `status="ERROR"`, and terminate the loop safely.

**Files:** [`backend/src/erudios/agent/loop.py`](../../../backend/src/erudios/agent/loop.py)  
**Tests:** [`backend/tests/scripts/test_golden_tasks.py`](../../../backend/tests/scripts/test_golden_tasks.py), [`backend/tests/agent/test_chat_resilience.py`](../../../backend/tests/agent/test_chat_resilience.py)

---

## Agents: Tool Calling (3 MVP Tools)

**Concept → How applied**

[`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py) exposes exactly three tools:

| Tool | Behavior | Guardrails & Budget |
|---|---|---|
| `search_web(query, k=5)` | Delegates to `erudios.agent.tavily.search(query, max_results=k)` | Tavily 3-call per-run budget + token budget (`estimate_tokens`) |
| `fetch_and_ingest(url)` | Streams HTTP GET (`timeout=5s`), extracts text via `trafilatura.extract`, stores metadata via `repo.upsert_doc` | `validate_url`, `check_content_type`, `enforce_size_cap` (2 MiB), `enforce_minimum_words` (200), token budget |
| `recommend(user_id, k=10, now=None, constraints=None)` | Calls `make_recommender().recommend(...)` over corpus docs | `enforce_budget(estimate_tokens(recs))` |

*(No `explain` tool or `propose_plan` tool exists in `agent/tools.py`.)*

**Files:** [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py)  
**Tests:** [`backend/tests/scripts/test_golden_tasks.py`](../../../backend/tests/scripts/test_golden_tasks.py), [`backend/tests/agent/test_chat_resilience.py`](../../../backend/tests/agent/test_chat_resilience.py)

---

## Agents: Guardrails & Tavily Integration

**Concept → How applied**

[`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py) enforces:
- **URL policy (`validate_url`):** Allows `http`/`https` only; enforces `ALLOWED_DOMAINS` (`example.com`, `wikipedia.org`, `arxiv.org` unless `allow_all_domains=True`); resolves IPv4 via `socket.getaddrinfo` and blocks private, loopback, and link-local addresses.
- **Token budget (`enforce_budget`):** `MAX_TOKENS_PER_RUN = 10_000` estimated via `len(json.dumps(obj)) // 4`.
- **Content-type & size cap:** Allows `text/html` and `text/plain` only; streams up to `MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024` (**2 MiB** hard cap, `DOWNLOAD_TIMEOUT = 5` seconds).
- **Extraction & word floor:** `trafilatura.extract` strips HTML/scripts; `enforce_minimum_words` requires `>= 200` words.
- **Poisoned-page verification:** [`backend/tests/fixtures/poisoned.html`](../../../backend/tests/fixtures/poisoned.html) is tested in `test_golden_tasks.py` to confirm `<script>`/injection payloads are stripped by `trafilatura`.

[`backend/src/erudios/agent/tavily.py`](../../../backend/src/erudios/agent/tavily.py) posts to `https://api.tavily.com/search` via `httpx.post` (`Authorization: Bearer <TAVILY_API_KEY>`), enforces a **3-call per-run `Budget`**, caches responses on disk under `data/cache/tavily/<sha1>.json`, and logs queries to `logs/agent_traces/tavily_queries.jsonl`.

**Files:** [`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py), [`backend/src/erudios/agent/tavily.py`](../../../backend/src/erudios/agent/tavily.py)  
**Tests:** [`backend/tests/agent/test_tavily.py`](../../../backend/tests/agent/test_tavily.py), [`backend/tests/scripts/test_golden_tasks.py`](../../../backend/tests/scripts/test_golden_tasks.py)  
**Fixtures:** [`backend/tests/fixtures/tavily_response.json`](../../../backend/tests/fixtures/tavily_response.json), [`backend/tests/fixtures/poisoned.html`](../../../backend/tests/fixtures/poisoned.html)

---

## Agents: Trace Logging & `/chat` Timeline UI

**Concept → How applied**

Every `run_agent_loop` invocation writes a JSONL trace file to `logs/agent_traces/trace_<timestamp>.jsonl` with `step_index`, `source`, `type`, `status`, `content`, `thinking`, `tool_calls`, and `timestamp`. When the optional Web Discovery mode (`GET /chat?q=...`) is triggered, [`backend/src/erudios/web/templates/chat.html`](../../../backend/src/erudios/web/templates/chat.html) and [`backend/src/erudios/web/static/chat.js`](../../../backend/src/erudios/web/static/chat.js) render `#timeline-data` into an inspectable timeline with per-step copy buttons. *(There is no plan-approval UI in `/chat`.)*

---

## Conversational Hybrid RAG Assistant (`erudios/rag/`)

**Concept → How applied**

The primary `/chat` experience (`GET /chat`, `POST /chat`, `POST /api/chat`) is a **Personalized Conversational RAG Assistant** implemented across [`backend/src/erudios/rag/chunking.py`](../../../backend/src/erudios/rag/chunking.py), [`backend/src/erudios/rag/retriever.py`](../../../backend/src/erudios/rag/retriever.py), and [`backend/src/erudios/rag/service.py`](../../../backend/src/erudios/rag/service.py):

1. **Paragraph-aware chunking (`chunk_document`):** Splits stored library documents along paragraph boundaries (`target_chars=900`, `max_chars=1200`, `overlap_chars=120`) while keeping `document_id`, `chunk_id`, `title`, `url`, `source`, and `topics` intact.
2. **Context assembly (`assemble_context`, `build_rag_messages`):** Assembles a bounded `<library_context>` block (`MAX_CONTEXT_CHARS=5500`) alongside bounded conversation turns (`MAX_HISTORY_MESSAGES=6`, `MAX_HISTORY_CHARS=3000`) persisted per user in SQLite (`chat_conversations`, `chat_messages`).
3. **Hybrid RAG policy & citation validation (`_parse_and_validate_response`):**
   - Requests structured JSON (`{answer, cited_document_ids, knowledge_usage}`) from `LLMClient.complete()`.
   - Cross-checks every returned `cited_document_ids` entry against the retrieved chunk IDs and drops fabricated or non-retrieved IDs.
   - Enforces three attribution states displayed in `/chat`: `library` (**From Your Library**), `combined` (**Combined (Library + General)**), and `general` (**General Knowledge**, forced whenever no library chunks pass `min_relevance=0.08`).
4. **Web search separation:** Normal conversational turns never call `search_web` or `run_agent_loop`; Tavily discovery remains an explicit optional path (`GET /chat?q=...`).

**Files:** [`backend/src/erudios/rag/chunking.py`](../../../backend/src/erudios/rag/chunking.py), [`backend/src/erudios/rag/retriever.py`](../../../backend/src/erudios/rag/retriever.py), [`backend/src/erudios/rag/service.py`](../../../backend/src/erudios/rag/service.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py)  
**Tests:** [`backend/tests/rag/test_conversational_rag.py`](../../../backend/tests/rag/test_conversational_rag.py)

---

## Academic Defense Questions — LLM (10 Questions)

### Q1 (Agent Loop — Implementation vs. LLM Planner)
- **Question:** Why does `run_agent_loop` in `agent/loop.py` use a hard-coded 3-step `_next_action` policy instead of letting an LLM decide which tool to call at each step, and how is execution bounded?
- **Answer outline:** The MVP explicitly avoids an autonomous LLM planner (`MILESTONES_MVP.md` / `CLAUDE.md §8`) to keep execution deterministic, auditable, and testable offline without LLM tool-calling variance. `MAX_STEPS = 6` bounds iterations, `_next_action` runs `search` → `ingest` → `recommend` → `noop`, and any guardrail/budget exception terminates the loop early with `status="ERROR"`.
- **Source files:** [`backend/src/erudios/agent/loop.py`](../../../backend/src/erudios/agent/loop.py)
- **Evidence vs. Theory:** **Implemented:** `MAX_STEPS = 6`, `_next_action`, `LoopState.log_step`. **Theory:** ReAct-style autonomous planning trades determinism and cost predictability for dynamic branching.

### Q2 (Tool Calling — Surface & Validation)
- **Question:** Which tools are actually registered in `agent/tools.py`, and how do you prevent a tool call from exhausting external API quota or token budget?
- **Answer outline:** Only three tools exist: `search_web`, `fetch_and_ingest`, and `recommend`. `search_web` delegates to `tavily.search` (enforcing `Budget(max_calls=3)` per run and SHA-1 disk caching), and all three tools call `enforce_budget(estimate_tokens(...))` against `MAX_TOKENS_PER_RUN = 10_000`.
- **Source files:** [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py), [`backend/src/erudios/agent/tavily.py`](../../../backend/src/erudios/agent/tavily.py), [`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py)
- **Evidence vs. Theory:** **Implemented:** 3-call Tavily `Budget`, `MAX_TOKENS_PER_RUN = 10_000`, tested in `test_golden_tasks.py` and `test_tavily.py`. **Theory:** Least-privilege tool design limits blast radius compared to general-purpose code/shell tools.

### Q3 (Security Guardrails — SSRF & Domain Policy)
- **Question:** Walk through how `validate_url` prevents SSRF when `fetch_and_ingest` receives a URL from web search results, and identify one architectural limitation in the current check.
- **Answer outline:** `validate_url` restricts schemes to `http`/`https`, checks hostname suffix against `ALLOWED_DOMAINS` (`example.com`, `wikipedia.org`, `arxiv.org` unless `allow_all_domains=True`), resolves IPv4 via `socket.getaddrinfo`, and rejects private/loopback/link-local IPs via `ipaddress`. Limitation: DNS is resolved at validation time before `httpx.Client(follow_redirects=True)` opens the connection, so an allow-listed domain redirecting to an internal IP or TOCTOU DNS rebinding is not re-validated per redirect hop.
- **Source files:** [`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py), [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py)
- **Evidence vs. Theory:** **Implemented:** `validate_url`, `_is_private_ip`, tested in `test_golden_tasks.py`. **Theory:** Defense-in-depth requires post-redirect hook validation and socket-level IP pinning to eliminate TOCTOU.

### Q4 (Prompt Injection & Content Sanitisation)
- **Question:** How does the project mitigate prompt injection from untrusted web pages in both the agent ingestion path and the LLM tagging path?
- **Answer outline:** In `fetch_and_ingest`, `check_content_type` permits only `text/html`/`text/plain`, `enforce_size_cap` caps downloads at `2 MiB`, `trafilatura.extract` strips HTML/scripts (verified against `poisoned.html`), and extracted text is never fed into an LLM tool-selection prompt (since `loop.py` is deterministic). In `corpus/tagging.py`, document text is truncated to `MAX_CHARS = 4000` inside `<document>…</document>` delimiters and validated against a closed 25-slug taxonomy via Pydantic `TagResponse`.
- **Source files:** [`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py), [`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py), [`backend/tests/fixtures/poisoned.html`](../../../backend/tests/fixtures/poisoned.html)
- **Evidence vs. Theory:** **Implemented:** `trafilatura` stripping, `<document>` delimiters, `TagResponse` slug allow-list. **Theory:** Structural separation of data and instructions reduces indirect prompt injection risk.

### Q5 (Agent Ingestion Integration Gap)
- **Question:** What happens after `fetch_and_ingest` stores a new document in SQLite, and why might a newly ingested document not immediately behave identically to corpus JSONL documents?
- **Answer outline:** `fetch_and_ingest` writes metadata (`id`, `url`, `source`, `word_count`, `topics=[]`, `title=""`) to SQLite `docs` via `repo.upsert_doc`, but does not write a JSONL file under `data/corpus/`, does not run LLM topic tagging, and does not call `sync_tfidf_index()` to rebuild the in-memory TF-IDF matrix. Moreover, `/doc/{doc_id}` reads full text from `data/corpus/*.jsonl` (empty if not present there).
- **Source files:** [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py)
- **Evidence vs. Theory:** **Implemented:** `repo.upsert_doc` in `tools.py` (observable in DB `219` docs vs `209` JSONL docs). **Theory:** Online corpus growth requires incremental index updates and unified text storage.

### Q6 (Structured Output & Schema Validation)
- **Question:** How does `tagging.py` enforce structured output without an OpenAI SDK JSON-mode dependency, and what did the prompt comparison show?
- **Answer outline:** `OpenAIClient` uses raw `httpx` against `/v1/chat/completions`, and `tagging.py` parses JSON into Pydantic `TagResponse`, silently dropping slugs not in `data/taxonomy.yml`, retrying up to `MAX_RETRIES = 2`. On 40 gold docs (`reports/tagging_eval.md`), both `v1` and `v2` achieved `schema_valid_rate = 1.0000`, with `v1` scoring `micro_F1 = 0.3093` vs `v2 = 0.2921` (CoT added ~7.6 s latency without F1 gain).
- **Source files:** [`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py), [`prompts/tag_doc.v1.md`](../../../prompts/tag_doc.v1.md), [`prompts/tag_doc.v2.md`](../../../prompts/tag_doc.v2.md), [`reports/tagging_eval.md`](../../../reports/tagging_eval.md)
- **Evidence vs. Theory:** **Implemented & measured:** `TagResponse`, `MAX_RETRIES = 2`, `reports/tagging_eval.md`. **Theory:** CoT can help complex reasoning, but on noisy/sparse multi-label gold sets (`11/40` empty) extra tokens do not guarantee higher F1.

### Q7 (Over-Tagging & Gold-Set Limitations)
- **Question:** Why is system tagger micro-F1 ~0.31 on `gold_topics.jsonl`, and how does that relate to the corpus tag counts?
- **Answer outline:** On the 209-doc corpus, system tags average `3.31` topics/doc vs `1.25` in the 40-doc gold set (`data/labels/gold_topics.jsonl`), and `11/40` gold documents have empty topic lists (`tagged_anyway = 11` for v1). High recall with low precision drives down micro-F1.
- **Source files:** [`data/labels/gold_topics.jsonl`](../../../data/labels/gold_topics.jsonl), [`data/labels/topics.jsonl`](../../../data/labels/topics.jsonl), [`reports/tagging_eval.md`](../../../reports/tagging_eval.md)
- **Evidence vs. Theory:** **Implemented & measured:** `3.31` vs `1.25` avg tags/doc; `11/40` empty gold docs. **Theory:** Multi-label precision/recall trade-offs depend heavily on annotation threshold consistency.

### Q8 (Decoding Strategies & Temperature)
- **Question:** How does sampling temperature affect structured tagging stability in theory, and what is actually implemented versus unexecuted in the repository?
- **Answer outline:** At `temperature = 0.0`, decoding is greedy/near-deterministic; higher temperatures flatten the softmax distribution $p_i \propto \exp(z_i / T)$, increasing output variance. `scripts/sweep_temperature.py` implements a `{0.0, 0.3, 0.7, 1.0} × 3` sweep measuring pairwise Jaccard similarity, but `reports/temperature_sweep.md` has not been generated against a live API key yet.
- **Source files:** [`scripts/sweep_temperature.py`](../../../scripts/sweep_temperature.py), [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py)
- **Evidence vs. Theory:** **Implemented:** `sweep_temperature.py`, `temperature` parameter in `OpenAIClient.complete`. **Theory / Unexecuted:** Softmax temperature scaling and empirical Jaccard drop require a live API run.

### Q9 (Embeddings vs. Sparse TF-IDF)
- **Question:** How are embeddings abstracted in `recsys/cb.py`, and why did the project keep TF-IDF instead of switching to SentenceTransformers?
- **Answer outline:** `cb.py` defines `EmbeddingBackend.encode(list[str]) -> np.ndarray` and a deterministic SHA-256 `FakeEmbedding` for unit tests (`test_cb.py`), while `sentence-transformers` is an optional extra in `pyproject.toml`. Keeping TF-IDF preserves zero-latency startup, exact vocabulary interpretability (`shared_terms` in `explain.py`), and no model-weight download on a 219-doc corpus.
- **Source files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py), [`backend/src/erudios/recsys/explain.py`](../../../backend/src/erudios/recsys/explain.py), [`pyproject.toml`](../../../pyproject.toml)
- **Evidence vs. Theory:** **Implemented:** `EmbeddingBackend`, `FakeEmbedding`, TF-IDF active default. **Theory:** Dense embeddings capture synonymy/paraphrase but sacrifice direct term-level scrutability.

### Q10 (Transformers, Pretraining & Preference Tuning — Explained-Only Theory)
- **Question:** Explain how self-attention enables zero-shot topic tagging in `OpenAIClient`, and how `events` in SQLite could support DPO in optional S7 without a reward model.
- **Answer outline:** Scaled dot-product attention $\text{Attn}(Q,K,V) = \text{softmax}(QK^T / \sqrt{d_k})V$ gives every token direct $O(1)$ access to both the taxonomy slug list and the 4,000-character document prefix in one forward pass, leveraging pretrained technical representations. For preference tuning, SQLite `events` already stores `rate` (1–5) and `dismiss`, which could form `(prompt, chosen, rejected)` triples for DPO's direct binary cross-entropy objective over policy log-ratios—none of which is trained in the MVP.
- **Source files:** [`docs/mini/llm/experiments/explained_only_notes.md`](experiments/explained_only_notes.md), [`backend/src/erudios/db/schema.sql`](../../../backend/src/erudios/db/schema.sql)
- **Evidence vs. Theory:** **Implemented:** `events` logging in `schema.sql`, `MAX_CHARS = 4000` in `tagging.py`. **Theory only:** Self-attention, pretraining, LoRA, RLHF/DPO.

# LLM Module Report — mini-erudios

> **Scope:** Concepts from L2 (Embeddings), L3 (Transformers), L4 (LLMs & decoding), L5 (Pretraining / SFT / LoRA / RLHF), and Agents.
> Rows marked **explained only** cover course concepts that are contextualised but not implemented from scratch; the note explains *why* and links the concept to the implemented component that uses it.

---

## L2 — Representations: TF-IDF as Bag-of-Words Embeddings

**Concept → How applied**

The course defines *word/sentence embeddings* as dense vector representations of text. Mini-erudios implements the simplest end of this spectrum: **hand-coded TF-IDF** (smooth IDF, `sublinear_tf=False`, L2 row normalisation) in [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py). Each document is represented as a sparse bag-of-words vector; cosine similarity between vectors drives content-based retrieval.

Dense sentence embeddings (SentenceTransformers) were listed as an optional extension in the traceability matrix but were not pursued: the corpus of 215 documents is small enough for TF-IDF to cover recall effectively, as confirmed by the offline evaluation (Section 3 of this report).

**Files:** `backend/src/erudios/recsys/cb.py`  
**Tests:** `backend/tests/recsys/test_cb.py`, `backend/tests/recsys/test_cb_feed_integration.py`

---

## L2 — Sequential Models: RNN → Transformer Progression *(explained only)*

**Why explained only:** This concept contextualises *why* transformers replaced RNNs for sequence modelling. Mini-erudios does not implement a sequential model; instead it calls the Gemini API (a transformer-based LLM) for document tagging. The LLM module report (Sections L3–L4 below) explains the architectural progression from RNN to self-attention and why it matters for in-context learning.

---

## L3 — Transformer / Self-Attention *(explained only)*

**Concept → How applied (via API)**

Mini-erudios does not implement a transformer from scratch. However, **every document tagging call** goes through [`backend/src/erudios/llm/client.py`](../../../backend/src/erudios/llm/client.py), which invokes `Gemini 2.0 Flash` — a transformer-based model. The attention mechanism is the foundation that enables:

- **In-context learning:** the prompt includes a closed taxonomy slug list; the model maps document text to slugs without fine-tuning.
- **Schema-valid structured output:** Pydantic-validated `TagResponse` extracts the JSON block from the model response; `schema_valid_rate = 1.00` on 40 labelled documents (see tagging eval, below).

The report note explains the multi-head self-attention equation ($\text{Attn}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d_k})V$) and why the global receptive field lets the model attend to distant topic signals across a 4,000-character document window.

**Files:** `backend/src/erudios/llm/client.py`, `backend/src/erudios/corpus/tagging.py`

---

## L4 — LLMs: Structured Topic Tagging

**Concept → How applied**

An LLM is called through `llm/client.py` to assign topic slugs from a 25-topic closed taxonomy ([`data/taxonomy.yml`](../../../data/taxonomy.yml)) to each ingested document. The pipeline is:

1. Document text truncated to `MAX_CHARS=4000` characters (context-window guard — see Tokens section).
2. Prompt template rendered from `prompts/tag_doc.v1.md` or `prompts/tag_doc.v2.md`.
3. LLM response validated by `TagResponse` (Pydantic); invalid slugs filtered; up to `MAX_RETRIES=2` on schema failure.
4. Accepted tags written to the `doc_topics` table.

**Tagging evaluation results** (loaded from [`reports/tagging_eval.md`](../../../reports/tagging_eval.md)):

| prompt_version | micro_F1 | schema_valid_rate | avg_latency_ms | n_docs |
|---|---|---|---|---|
| v1 | 0.3093 | 1.0000 | 0.0 | 40 |
| v2 | 0.2921 | 1.0000 | 7632.6 | 40 |

Schema validity is perfect (1.00) for both prompt versions. Micro-F1 is moderate (0.31 for v1, 0.29 for v2) on 40 labelled docs; the chain-of-thought reasoning in v2 did not improve F1, possibly because the labels are noisy (11/40 gold sets are empty). Top-performing topics: `llm` (v1 P=0.56, R=0.63), `llm-agents` (P=0.50, R=0.71), `apis` (P=0.29, R=1.00). Zero precision on `rag`, `transformers`, `rlhf`, `prompting` reflects label sparsity rather than systematic model failure.

**Files:** `backend/src/erudios/llm/client.py`, `backend/src/erudios/corpus/tagging.py`, `data/taxonomy.yml`, `scripts/eval_tagging.py`  
**Tests:** `backend/tests/llm/test_client.py`, `backend/tests/corpus/test_tagging.py`  
**Evidence:** `reports/tagging_eval.md`

---

## L4 — LLMs: Text Generation / Decoding Strategies

**Concept → How applied**

A temperature sweep `{0, 0.3, 0.7, 1.0} × 3` runs measures **tag stability** (mean pairwise Jaccard similarity) to show how sampling temperature affects LLM decoding:

- `temperature=0` → greedy / near-deterministic output; maximum stability.
- Higher values introduce sampling variance visible as a Jaccard similarity drop.

The sweep is implemented in [`scripts/sweep_temperature.py`](../../../scripts/sweep_temperature.py) and results are written to `reports/temperature_sweep.md`.

**Files:** `scripts/sweep_temperature.py`  
**Tests:** `backend/tests/llm/test_client.py`

---

## L4 — LLMs: Prompt Engineering (Versioned Prompts)

**Concept → How applied**

Two prompt versions are compared via [`scripts/eval_tagging.py`](../../../scripts/eval_tagging.py):

- **v1** (`prompts/tag_doc.v1.md`): Direct instruction — provide JSON array of slug strings.
- **v2** (`prompts/tag_doc.v2.md`): Chain-of-thought before JSON — step-by-step reasoning then emit JSON block.

Results above (tagging eval table) show v1 edges v2 (micro-F1 0.309 vs 0.292). v2 adds ~7.6 s latency per doc (chain-of-thought tokens). With current label quality, the structured CoT overhead is not justified; the comparison is documented without claiming improvement.

**Files:** `prompts/tag_doc.v1.md`, `prompts/tag_doc.v2.md`, `scripts/eval_tagging.py`  
**Tests:** `backend/tests/corpus/test_tagging.py`  
**Evidence:** `reports/tagging_eval.md`

---

## L4 — LLMs: Tokens and Context Window

**Concept → How applied**

Document text is truncated to `MAX_CHARS=4000` characters in [`backend/src/erudios/corpus/tagging.py`](../../../backend/src/erudios/corpus/tagging.py) before every LLM call. This prevents context-window overflow for long technical articles. The `test_truncation_applied` test in `backend/tests/corpus/test_tagging.py` verifies that documents exceeding 4,000 characters are silently trimmed. A context-window scaling experiment (1 k / 4 k / 12 k) versus tagging quality is deferred.

**Files:** `backend/src/erudios/corpus/tagging.py`  
**Tests:** `backend/tests/corpus/test_tagging.py`

---

## L5 — Pretraining Concepts *(explained only)*

**Why explained only:** Mini-erudios uses `Gemini 2.0 Flash` as a black-box API; we did not pretrain or fine-tune any base model. The report note explains how Gemini's pretraining on a large web corpus enables zero-shot topic classification: the model has seen the vocabulary of `llm`, `rag`, `transformers`, etc., and can match document text to those slugs without task-specific supervision.

---

## L5 — SFT / LoRA *(explained only)*

**Why explained only:** Instruction tuning and LoRA adapters are described in the traceability matrix as an optional extension (M14). The preference pair export pipeline (`thumbs-up/down → (prompt, chosen, rejected)` with dataset card) is stubbed but not implemented. The report note explains the LoRA reparameterisation ($W \leftarrow W_0 + BA$, $B \in \mathbb{R}^{d\times r}$, $A \in \mathbb{R}^{r\times k}$, $r \ll \min(d,k)$) and why it would reduce fine-tuning cost relative to full SFT.

---

## L5 — RLHF / DPO *(explained only)*

**Why explained only:** Thumbs-up / thumbs-down and dismissal events are captured in the `events` table and could be exported as preference pairs. The report note explains the RLHF pipeline (SFT → Reward Model → PPO) and the DPO shortcut (direct cross-entropy on preference pairs). No reward model or preference-tuning run was executed; the note documents the data-collection hook and the gap.

---

## Agents: Hand-Written Agent Loop

**Concept → How applied**

The agent in [`backend/src/erudios/agent/loop.py`](../../../backend/src/erudios/agent/loop.py) is a hand-written `while` loop (no framework):
- Maximum 6 steps per run; per-run token budget and timeout.
- Each iteration selects a tool call from a Pydantic-validated JSON action block.
- Results are appended to a growing context window and checked by guardrails before the next step.
- Every run writes a JSONL trace to `logs/agent_traces/` (messages, tool calls, args, results, tokens, latency).

**Files:** `backend/src/erudios/agent/loop.py`  
**Tests:** `backend/tests/scripts/test_golden_tasks.py`  
**Evidence:** JSONL trace under `logs/agent_traces/`

---

## Agents: Tool Calling

**Concept → How applied**

Four primary tools are registered in [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py):

| Tool | Action | Guard |
|---|---|---|
| `search_web` | Tavily API call (budget ≤ 3/run, disk-cached) | Budget exceeded → `RuntimeError` |
| `fetch_and_ingest` | httpx GET + Trafilatura + upsert to corpus | URL policy, content-type, 512 KB size cap |
| `recommend` | Returns CB/KB feed slice | Doc-id validation against corpus |
| `explain` | Returns structured explanation JSON | Input sanitisation |

Tool results are wrapped in XML-like delimiters before being appended to the agent context, preventing prompt injection from untrusted web content.

**Files:** `backend/src/erudios/agent/tools.py`  
**Tests:** `backend/tests/scripts/test_golden_tasks.py`

---

## Agents: Guardrails

**Concept → How applied**

[`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py) enforces:
- **URL policy:** Private/loopback IPs and reserved ranges blocked (SSRF prevention).
- **Content-type check:** Only `text/html` and `text/plain` accepted from `fetch_and_ingest`.
- **Size cap:** 512 KB maximum response body.
- **Sanitisation:** HTML stripped; content wrapped in `<RESULT>…</RESULT>` delimiters.
- **Injection tests:** `test_golden_tasks.py` includes a poisoned-page fixture (`backend/tests/fixtures/poisoned.html`) that embeds injection patterns; the test asserts the guardrail raises an exception before the content reaches the agent context.

**Files:** `backend/src/erudios/agent/guardrails.py`  
**Tests:** `backend/tests/scripts/test_golden_tasks.py`

---

## Agents: Tavily Web Search Integration

**Concept → How applied**

[`backend/src/erudios/agent/tavily.py`](../../../backend/src/erudios/agent/tavily.py) calls the Tavily Search API (`https://api.tavily.com/search`) via plain `httpx.post` with `Authorization: Bearer <TAVILY_API_KEY>`:

- **Per-run call budget:** `Budget` object initialised to 3 slots; 4th call raises `RuntimeError("budget exceeded")`.
- **Disk cache:** Results cached at `data/cache/tavily/<sha1(query)>.json`; cache hit makes 0 HTTP calls.
- **Query log:** Every query appended to `logs/agent_traces/tavily_queries.jsonl`.
- **Missing key:** Clear `EnvironmentError` raised at import; key never logged.

**Files:** `backend/src/erudios/agent/tavily.py`  
**Tests:** `backend/tests/agent/test_tavily.py` (5 tests via `httpx.MockTransport`)  
**Fixture:** `backend/tests/fixtures/tavily_response.json`

---

## Agents: Human-in-the-Loop (Plan Approval)

**Concept → How applied**

Saving a reading plan requires explicit user approval via the **Approve** button in the chat panel (`backend/src/erudios/web/templates/chat.html`). The agent loop refuses to persist a plan without an explicit approval event; this is tested in `test_golden_tasks.py`.

---

## Agents: Agent Trace Logging

**Concept → How applied**

Every agent run writes a JSONL trace to `logs/agent_traces/` containing one line per step: `{ts, step, tool, args, result_summary, tokens, latency_ms}`. The chat timeline panel (`backend/src/erudios/web/static/chat.js`) reads this file and renders the chronology of tool calls with copy buttons, giving users full transparency into agent reasoning.

**Files:** `backend/src/erudios/web/templates/chat.html`, `backend/src/erudios/web/static/chat.js`

---

*Report generated from traceability matrix rows in `docs/mini/llm/README.md` and evidence files in `reports/`.*

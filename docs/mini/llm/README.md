# LLM Traceability Matrix — mini-erudios

One row per lecture concept. `Status` must be `todo` → `done`.
When `done`, **all paths in "Files" and "Tests" must exist** (`scripts/check_traceability.py` enforces this).
Honest mapping: if a concept is only explained and not implemented, write "explained only" and link a note under `experiments/`.

| Lecture / module | Concept | How it is applied here (1–2 sentences) | Files (paths) | Tests | Evidence (results/plot/trace) | Demo step | 30-second explanation | Status |
|---|---|---|---|---|---|---|---|---|
| L2 — Embeddings | Word/sentence embeddings | SentenceTransformers (optional extra group) encode documents into dense vectors as an alternative to TF-IDF for CB retrieval; EmbeddingBackend interface abstracts the model. | todo | todo | todo | todo | todo | todo |
| L2 — Sequential models | Context for embeddings (RNN → Transformer progression) | Explained-only: note in experiments/ contextualises why sequential models preceded transformers for text representation. | todo | todo | todo | todo | todo | todo |
| L3 — Transformer | Transformer / self-attention mechanism | Explained-only: the LLM used for topic tagging (M2) is a transformer; the report details the attention mechanism and why it enables in-context learning. | todo | todo | todo | todo | todo | todo |
| L4 — LLMs | LLM for structured topic tagging | An LLM is called through llm/client.py to tag documents with a closed taxonomy; output is validated by Pydantic (schema-valid rate ≥ 95% target). | todo | todo | todo | todo | todo | todo |
| L4 — LLMs | Text generation / decoding strategies | Temperature sweep {0, 0.3, 0.7, 1.0} and top-p (if supported) measure tag stability across 3 runs; before/after table reported. | todo | todo | todo | todo | todo | todo |
| L4 — LLMs | Prompt engineering (versioned prompts) | Two prompt versions (tag_doc.v1.md, tag_doc.v2.md) are compared with micro-F1 and per-topic precision/recall. | todo | todo | todo | todo | todo | todo |
| L4 — LLMs | Tokens and context window | Document truncation is applied before the LLM call; context-window experiment (1k/4k/12k chars) vs quality reported in M12. | todo | todo | todo | todo | todo | todo |
| L5 — Pretraining | Pretraining concepts | Explained-only: report explains how the base model used for tagging was pretrained and how that enables zero-shot topic classification. | todo | todo | todo | todo | todo | todo |
| L5 — SFT / LoRA | Instruction tuning / LoRA (optional) | Optional (M14): LoRA classifier for doc topic/level; Base vs Prompted vs Tuned compared on M2 labels. | todo | todo | todo | todo | todo | todo |
| L5 — Preference tuning | Preference pairs export + RLHF/DPO note | Thumbs-up/down and dismissals are exported as (prompt, chosen, rejected) pairs with a dataset card; experiments/ note explains how they would feed a reward model. | todo | todo | todo | todo | todo | todo |
| Agents | Hand-written agent loop (while + tool calling) | Agent loop in agent/loop.py uses a hand-written while loop (max_steps=6), Pydantic-validated tool calls, token budget and per-run timeout. No framework. | todo | todo | todo | todo | todo | todo |
| Agents | Tool calling | Tools: search_web, fetch_and_ingest, recommend, explain, log_feedback, critique, propose_plan; each validated, results delimited and untrusted. | todo | todo | todo | todo | todo | todo |
| Agents | Guardrails (prompt injection, URL policy, id validation) | Fetched web content is stripped and delimited; private/loopback IPs blocked; doc ids validated against corpus; injection tests included. | todo | todo | todo | todo | todo | todo |
| Agents | Tavily web search integration | Tavily API called through agent/tavily.py (plain httpx); per-run call budget enforced; disk cache; query logging; recorded-fixture tests. | todo | todo | todo | todo | todo | todo |
| Agents | Human-in-the-loop (plan approval) | Saving a reading plan requires explicit user approval via the Approve button in the chat panel; refusing without approval tested. | todo | todo | todo | todo | todo | todo |
| Agents | Agent trace logging | Every run writes a JSONL trace to logs/agent_traces/ (messages, tool calls, args, results, tokens, latency). | todo | todo | todo | todo | todo | todo |

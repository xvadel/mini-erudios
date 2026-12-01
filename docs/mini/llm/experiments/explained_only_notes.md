# Explained-Only and Deferred LLM Course Concepts — mini-erudios

This note documents AIE417 (LLM) traceability-matrix concepts that are **explained theoretically** or **intentionally deferred** rather than implemented from scratch in the MVP codebase.

---

## 1. L2 — Sequential Models (RNN → Transformer Progression) *(explained only)*

- **Theoretical role:** Recurrent models (RNN, LSTM, GRU) process tokens sequentially with hidden state $h_t = f(h_{t-1}, x_t)$, creating an $O(T)$ sequential bottleneck and vanishing/exploding gradient pressure over long sequences. Self-attention replaced recurrence by allowing direct $O(1)$ path length between any two positions in a context window.
- **Project status:** Not implemented. Mini-erudios uses TF-IDF bag-of-words vectors (`backend/src/erudios/recsys/cb.py`) for retrieval and calls an external transformer-based chat-completions LLM API (`backend/src/erudios/llm/client.py`) for topic tagging.

## 2. L3 — Transformer / Self-Attention *(explained only)*

- **Theoretical role:** Scaled dot-product attention $\text{Attn}(Q, K, V) = \text{softmax}(QK^T / \sqrt{d_k})V$ with multi-head projections enables global context mixing and in-context learning across long technical articles.
- **Project status:** No transformer layers are implemented in this repository. Instead, `backend/src/erudios/llm/client.py` calls an OpenAI-compatible transformer model API for zero-shot structured topic classification (`backend/src/erudios/corpus/tagging.py`) over up to `MAX_CHARS = 4000` characters per document.

## 3. L5 — Pretraining Concepts *(explained only)*

- **Theoretical role:** Next-token prediction pretraining on large web/code corpora gives a base model broad technical vocabulary (`rag`, `evals`, `transformers`, `rlhf`), enabling zero-shot taxonomy matching when prompted with slug definitions.
- **Project status:** No pretraining is performed in mini-erudios; an external pretrained/instruction-tuned API model is invoked as a black box.

## 4. L5 — Instruction Tuning / LoRA *(deferred — optional S7 / M14)*

- **Theoretical role:** Low-Rank Adaptation updates frozen weights via $W = W_0 + BA$ ($r \ll \min(d, k)$) to adapt a smaller local classifier with low memory overhead.
- **Project status:** Not implemented in the MVP (`MILESTONES_MVP.md` explicit cut list). Prompted classification (`prompts/tag_doc.v1.md`, `prompts/tag_doc.v2.md`) is used instead.

## 5. L5 — Preference Tuning (RLHF / DPO) *(deferred — optional S7)*

- **Theoretical role:** Direct Preference Optimization (DPO) and RLHF reward models learn from `(prompt, chosen, rejected)` preference triples derived from explicit human feedback.
- **Project status:** Data collection hooks exist in SQLite (`events` table in `backend/src/erudios/db/schema.sql`, recording `rate` 1–5 and `dismiss` actions), but preference-pair export, dataset cards, reward modeling, and DPO training are deferred to optional S7.

## 6. Agents — Human-in-the-Loop Plan Approval *(omitted from MVP)*

- **Rule reference (`CLAUDE.md §8`):** Explicit user approval is required only if an agent tool saves persistent state on the user's behalf (such as a reading plan).
- **Project status:** The MVP agent (`backend/src/erudios/agent/tools.py`) registers only three tools (`search_web`, `fetch_and_ingest`, `recommend`) and has no `propose_plan` or state-mutating plan tool, so no approval prompt is implemented in `/chat`.

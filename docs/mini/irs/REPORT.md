# IRS Module Report — mini-erudios

> **Scope:** Intelligent Recommender Systems (Modules 1–9), plus Agent Tools & Guardrails integration.
> Non-implemented/deferred items link to [`docs/mini/irs/why_not_cf.md`](why_not_cf.md) or [`docs/mini/irs/analysis/deferred_and_explained_notes.md`](analysis/deferred_and_explained_notes.md).
> Evaluation and analytics tables reflect [`reports/results.md`](../../../reports/results.md) and [`reports/analytics/results.md`](../../../reports/analytics/results.md).

---

## Module 1 — RS Paradigms: Overview

**Concept → How applied**

`mini-erudios` combines Content-Based (CB), Knowledge-Based (KB), and Hybrid strategies behind `Recommender.recommend()` ([`backend/src/erudios/recsys/interface.py`](../../../backend/src/erudios/recsys/interface.py)):

| Paradigm | Role in mini-erudios |
|---|---|
| **Content-Based (CB)** | Rocchio centroid profile + TF-IDF cosine ranking on the `for_you` shelf (`cb.py`) |
| **Collaborative Filtering (CF)** | Intentionally omitted — justified in [`docs/mini/irs/why_not_cf.md`](why_not_cf.md) |
| **Knowledge-Based (KB)** | `Constraint` predicates filter candidates (`kb.py`); QuickXPlain diagnoses empty sets (`quickxplain.py`) |
| **Hybrid** | Burke switching (cold-start `< 3` interactions → `for_you_topics`/`recent`, `>= 3` → `for_you`) + Burke cascade (`KB` → `CB`) |

---

## Module 1 — Preference Elicitation & Event Capture

**Concept → How applied**

At sign-up, [`onboarding.html`](../../../backend/src/erudios/web/templates/onboarding.html) captures topic slugs (from `data/taxonomy.yml`), reading level, and languages into `interests` and `user_meta` ([`backend/src/erudios/db/repo.py`](../../../backend/src/erudios/db/repo.py)).

User behavior is logged append-only to SQLite `events` ([`backend/src/erudios/db/schema.sql`](../../../backend/src/erudios/db/schema.sql)) and mapped to implicit relevance scores in `IMPLICIT_SCORING_MAP` ([`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)):

| Event type | Condition / Value | `cb.py` Score | Notes |
|---|---|---|---|
| `impression` | Feed card rendered | — | **Not** an interaction; ignored by profile & `seen` |
| `open` | Card opened | `+1.0` | Interaction |
| `read` | `dwell_seconds >= 60` (`< 60`) | `+2.0` (`+1.0`) | `READ_MIN_DWELL_SECONDS = 60` |
| `save` | Document bookmarked | `+3.0` | Interaction |
| `rate` | `4` or `5` stars | `+4.0` | Latest rating per `(user, doc)` overrides implicit score |
| `rate` | `3` stars | `0.0` | Neutral; excluded from positive/negative centroids |
| `rate` | `1` or `2` stars | `-1.0` | Negative centroid |
| `dismiss` | Document dismissed | `-1.0` | Negative centroid |

**Files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py), [`backend/src/erudios/db/schema.sql`](../../../backend/src/erudios/db/schema.sql), [`backend/src/erudios/db/repo.py`](../../../backend/src/erudios/db/repo.py)  
**Tests:** [`backend/tests/web/test_web.py`](../../../backend/tests/web/test_web.py), [`backend/tests/recsys/test_cb.py`](../../../backend/tests/recsys/test_cb.py)

---

## Module 2 — Collaborative Filtering *(justified — intentionally not implemented)*

**Decision:** CF was intentionally omitted. See [`docs/mini/irs/why_not_cf.md`](why_not_cf.md) for the S4 analysis (`48` users × `215` docs, `49.25%` interaction density, `13.08%` explicit rating density). Re-verified on the current SQLite database (`data/erudios.db`):

| Metric | S4 Snapshot (`why_not_cf.md`) | Current DB (`data/erudios.db`) |
|---|---|---|
| Total users (`is_simulated=1`) | 48 (40) | **62** (40) |
| Total documents | 215 | **219** |
| Matrix cells (`|U| × |D|`) | 10,320 | **13,578** |
| Unique interacted `(u, d)` pairs | 5,083 | **5,186** |
| Interaction matrix density | 49.25% | **38.19%** |
| Explicit rating density | 13.08% | **10.28%** |
| Docs with `< 3` interactors | 4 / 215 (1.86%) | **8 / 219 (3.65%)** |
| Median distinct interactors/doc | 23.0 | **23** |

*(Note: The `49.25%` / `38.19%` density is artificially inflated by 40 automated bots generating `41,602` simulated events over 21 days; real-world non-simulated users contribute `1,820` events across `22` accounts.)*

Four core reasons CF was omitted: (1) synthetic bot circularity, (2) new-item cold start for agent-ingested docs, (3) artificial simulation density vs. sparse explicit ratings (`10.28%`), and (4) term-level scrutability/explanations.

---

## Module 3 — Content-Based: TF-IDF, Cosine Similarity & Rocchio

**Concept → How applied**

[`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py) implements TF-IDF (`\b\w\w+\b` regex, raw TF, smooth IDF $\ln((1+N)/(1+\text{df})) + 1$, L2 row normalisation) and `cosine_sim`. The frozen index metadata in [`data/tfidf_index.meta.json`](../../../data/tfidf_index.meta.json) records `version = 1`, `n_docs = 219`, `vocab_size = 646` (computed from SQLite metadata `title + topics`, matching `sync_tfidf_index()` in `feed_routes.py`; the earlier v0 55-doc snapshot is preserved at [`data/simulated/m5_55docs/tfidf_index.meta.v0.json`](../../../data/simulated/m5_55docs/tfidf_index.meta.v0.json)).

User profiles use Rocchio (`alpha = 0.0` inertia, `beta = 1.0` positive centroid, `gamma = 0.5` negative centroid) weighted by `IMPLICIT_SCORING_MAP` and exponential time decay (`half_life = 7.0` days). Onboarding topics seed `old_profile` (`q0`) when present.

**Files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)  
**Tests:** [`backend/tests/recsys/test_cb.py`](../../../backend/tests/recsys/test_cb.py), [`backend/tests/recsys/test_cb_feed_integration.py`](../../../backend/tests/recsys/test_cb_feed_integration.py)

---

## Module 4 — Knowledge-Based Filtering, QuickXPlain & Critiquing

**Concept → How applied**

[`backend/src/erudios/recsys/kb.py`](../../../backend/src/erudios/recsys/kb.py) defines `Constraint(name, predicate)` and `filter_docs(docs, constraints)` with six constraint factories: `type_constraint`, `source_constraint`, `topic_include_constraint`, `topic_exclude_constraint`, `max_reading_minutes_constraint` (`word_count / 200.0`), and `recency_window_constraint`.

When active filters produce zero results, `feed_routes.py` invokes `quickxplain(active_constraints, _is_consistent)` ([`backend/src/erudios/recsys/quickxplain.py`](../../../backend/src/erudios/recsys/quickxplain.py)) to compute one **minimal conflict set** and renders one-click `Repair: Remove "<constraint>"` links in [`feed.html`](../../../backend/src/erudios/web/templates/feed.html).

*Critiquing:* Dedicated `Shorter` / `Newer` critique buttons and compound critiques are **not implemented** in the MVP UI (only direct filter inputs and QuickXPlain repair links); see [`docs/mini/irs/analysis/deferred_and_explained_notes.md`](analysis/deferred_and_explained_notes.md).

**Files:** [`backend/src/erudios/recsys/kb.py`](../../../backend/src/erudios/recsys/kb.py), [`backend/src/erudios/recsys/quickxplain.py`](../../../backend/src/erudios/recsys/quickxplain.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py)  
**Tests:** [`backend/tests/recsys/test_quickxplain.py`](../../../backend/tests/recsys/test_quickxplain.py)

---

## Module 5 — Hybrid: Burke Switching & Cascade

**Concept → How applied**

`ContentBasedRecommender.recommend()` ([`backend/src/erudios/recsys/interface.py`](../../../backend/src/erudios/recsys/interface.py)) implements:
- **Switching hybrid (`interaction_threshold = 3`):** Below 3 interactions (impressions excluded), users with non-muted onboarding topics receive `for_you_topics` (ranked by topic overlap, recency, and id, then type-diversified via `_diversify_by_type` across `repo`, `article`, `docs` so no type exceeds 4/10 in top 10); users without overlapping onboarding topics receive `RecencyBaseline` (`shelf="recent"`). At `>= 3` interactions, `recommend_cb` serves `shelf="for_you"`.
- **Cascade hybrid:** Active KB constraints (`kb.py`) filter candidates before CB cosine ranking.

---

## Module 6 — Explanations & Scrutable Profile

**Concept → How applied**

[`backend/src/erudios/recsys/explain.py`](../../../backend/src/erudios/recsys/explain.py) computes `explain(user_id, doc_id)` deterministically: top 2 interacted documents by cosine similarity (preferring `read`, `save`, `rate >= 4`), top 5 shared TF-IDF terms (`u_profile[col] * target_vec[col]`), `source`, `shelf`, and deterministic English `text` via `render_explanation`. Explanations never reference other users' interactions.

On `/interests` ([`interests.html`](../../../backend/src/erudios/web/templates/interests.html)), users inspect inferred topics/terms and mute/unmute topics; documents whose tags are all muted are excluded from both profile updates and candidate recommendations.

**Files:** [`backend/src/erudios/recsys/explain.py`](../../../backend/src/erudios/recsys/explain.py), [`backend/src/erudios/web/templates/feed.html`](../../../backend/src/erudios/web/templates/feed.html), [`backend/src/erudios/web/templates/interests.html`](../../../backend/src/erudios/web/templates/interests.html)  
**Tests:** [`backend/tests/recsys/test_explain.py`](../../../backend/tests/recsys/test_explain.py)

---

## Module 7 — Offline Evaluation (`reports/results.md` & `reports/results.json`)

**Concept → How applied**

[`backend/src/erudios/eval/splits.py`](../../../backend/src/erudios/eval/splits.py) creates a deterministic per-user chronological split (`80%` train / `20%` test, `min_interactions = 5`) persisted in [`data/splits/time_split.json`](../../../data/splits/time_split.json). Ground-truth relevance is `implicit_score >= 2.0` (`read >= 60s`, `save`, or `rate >= 4`), and every metric docstring in [`backend/src/erudios/eval/metrics.py`](../../../backend/src/erudios/eval/metrics.py) states **unseen ≠ negative** (exposure bias caveat).

Results across 3 seeds (`42, 43, 44`; 33 evaluated users with `>= 1` positive test doc, from [`reports/results.md`](../../../reports/results.md)):

| Method | Precision@5 | Precision@10 | nDCG@5 | nDCG@10 | Coverage@10 | ILD@10 |
|---|---|---|---|---|---|---|
| `random` | 0.079 ± 0.018 | 0.075 ± 0.009 | 0.075 ± 0.018 | 0.078 ± 0.010 | 0.755 ± 0.006 | 0.950 ± 0.005 |
| `popularity` | 0.279 ± 0.000 | 0.245 ± 0.000 | 0.280 ± 0.000 | 0.269 ± 0.000 | 0.363 ± 0.000 | 0.832 ± 0.000 |
| `recency` | 0.176 ± 0.000 | 0.164 ± 0.000 | 0.173 ± 0.000 | 0.185 ± 0.000 | 0.186 ± 0.000 | 0.873 ± 0.000 |
| **`cb_tfidf`** | **0.376 ± 0.000** | **0.355 ± 0.000** | **0.355 ± 0.000** | **0.371 ± 0.000** | 0.656 ± 0.000 | 0.910 ± 0.000 |

*(Note: All `1,939 / 1,939` test interactions occurred on the `for_you` shelf, and bot behavior shares topic-matching assumptions with CB; offline metrics do not prove real-world satisfaction.)*

---

## Module 8 — Case-Study Analytics & Trending (`reports/analytics/results.md`)

[`backend/src/erudios/analytics/trending.py`](../../../backend/src/erudios/analytics/trending.py) computes `trending_score` with exponential decay (`half_life_days = 3.0`) over 7-day and 30-day windows, powering `/trending`. [`backend/src/erudios/analytics/run.py`](../../../backend/src/erudios/analytics/run.py) generates 3 plots and [`reports/analytics/results.md`](../../../reports/analytics/results.md) (40 simulated bots, 21 days, `SEED=42`):

- `for_you`: `31,028` impressions, `4,939` opens (`15.92%` CTR), `1,784` reads, `895` saves (`2.88%` save rate).
- `recent`: `900` impressions, `131` opens (`14.56%` CTR), `55` reads, `16` saves (`1.78%` save rate).
- Relative lift (`for_you` vs `recent`): `+9.4%` CTR and `+62.3%` save rate (**simulated data**).

---

## Module 9 — Filter-Bubble Risk *(deferred)*

The mixed-hybrid exploration slice (`>= 20%` under-explored topics) is deferred from the MVP cut list; see [`docs/mini/irs/analysis/deferred_and_explained_notes.md`](analysis/deferred_and_explained_notes.md).

---

## Personalized Retrieval Support for Conversational RAG (`erudios/rag/retriever.py`)

**Concept → How applied**

[`backend/src/erudios/rag/retriever.py`](../../../backend/src/erudios/rag/retriever.py) reuses the project's TF-IDF tokenisation (`_TOKEN_RE`), global index (`get_global_index()`), interaction types (`INTERACTION_EVENT_TYPES`), user `interests`, `saved` documents, and `muted_topics` to support two-stage personalized chunk retrieval for `/chat`:

- **Question-first retrieval:** Primary ranking comes from smooth-IDF L2-normalised cosine similarity between the current question (with light prior-turn expansion for short/anaphoric follow-ups) and library documents/chunks (`min_relevance = 0.08`).
- **Bounded profile boost:** Matching non-muted interests (`<= +0.06`), `saved` docs (`+0.04`), or positive interactions (`+0.02`) scale proportionally with base textual relevance (`min(1.0, base_rel / 0.15)`), breaking ties without overriding topical relevance or hiding documents outside declared interests.
- **Limitation (not a dense semantic search engine):** Retrieval remains sparse lexical TF-IDF over stored library texts; synonym/paraphrase matching via dense embeddings and vector databases is not implemented in the MVP.

**Files:** [`backend/src/erudios/rag/retriever.py`](../../../backend/src/erudios/rag/retriever.py), [`backend/src/erudios/rag/chunking.py`](../../../backend/src/erudios/rag/chunking.py)  
**Tests:** [`backend/tests/rag/test_conversational_rag.py`](../../../backend/tests/rag/test_conversational_rag.py)

---

## Academic Defense Questions — IRS (10 Questions)

### Q1 (CF Omission #1 — Circularity of Bot Evaluation)
- **Question:** Why would training an item-item CF or SVD model on `data/erudios.db` (`43,422` events) produce a circular evaluation, even though the matrix density (`38.19%`) looks high?
- **Answer outline:** `41,602 / 43,422` events come from 40 simulated bots (`is_simulated=1`) whose acceptance probabilities are driven by topic-tag matching over the 25-topic taxonomy. A CF model would merely recover the bot generator's latent topic clusters rather than genuine human collaborative behavior.
- **Source files:** [`docs/mini/irs/why_not_cf.md`](why_not_cf.md), [`backend/src/erudios/bots/archetypes.py`](../../../backend/src/erudios/bots/archetypes.py)
- **Evidence vs. Theory:** **Implemented/Measured:** `41,602` simulated vs `1,820` non-simulated events in `data/erudios.db`; `38.19%` overall density. **Theory:** Synthetic behavioral logs cannot validate collaborative emergence.

### Q2 (CF Omission #2 — Cold Start & Agent Ingestion)
- **Question:** How does omitting CF affect newly discovered documents ingested by `agent/tools.py:fetch_and_ingest`, and what architectural trade-off remains even in our CB pipeline?
- **Answer outline:** Pure CF cannot recommend a newly ingested doc (`0` interactions). In mini-erudios, TF-IDF can score new docs immediately once indexed, whereas CF leaves them invisible. Trade-off in current code: `fetch_and_ingest` upserts metadata into SQLite without calling `sync_tfidf_index()`, so newly ingested docs require an index rebuild (e.g. startup or `freeze_tfidf.py`) before appearing in `recommend_cb`.
- **Source files:** [`docs/mini/irs/why_not_cf.md`](why_not_cf.md), [`backend/src/erudios/agent/tools.py`](../../../backend/src/erudios/agent/tools.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py)
- **Evidence vs. Theory:** **Implemented:** `fetch_and_ingest` upserts to `docs`, `sync_tfidf_index` rebuilds on startup. **Theory:** New-item cold start is a fundamental CF bottleneck.

### Q3 (CF Omission #3 — Explicit Rating Sparsity vs. Implicit Density)
- **Question:** Compare overall interaction density (`38.19%`) against explicit rating density (`10.28%`) in `data/erudios.db`, and explain why Pearson/adjusted-cosine CF degrades under sparse explicit ratings.
- **Answer outline:** Pearson/adjusted-cosine item similarity sums only over co-rating users $U_{ij}$. At `10.28%` explicit rating density across `62` users (`22` non-simulated), $|U_{ij}|$ is tiny for most pairs, producing high-variance correlations, while treating missing implicit events as negative introduces false negatives.
- **Source files:** [`docs/mini/irs/why_not_cf.md`](why_not_cf.md), [`backend/src/erudios/db/schema.sql`](../../../backend/src/erudios/db/schema.sql)
- **Evidence vs. Theory:** **Measured:** `38.19%` interaction density vs `10.28%` rating density, `8/219` docs with `< 3` interactors. **Theory:** Co-rating overlap shrinkage destabilizes neighborhood CF.

### Q4 (Implicit Feedback Precedence & Neutral Ratings)
- **Question:** In `recsys/cb.py`, how are conflicting signals on the same `(user, doc)` pair resolved (e.g., a user opens, saves, and later gives a 2-star or 3-star rating)?
- **Answer outline:** `IMPLICIT_SCORING_MAP` assigns `open=+1.0`, `read(>=60s)=+2.0`, `save=+3.0`, `rate 4-5=+4.0`, `rate 3=0.0`, `rate 1-2=-1.0`, `dismiss=-1.0`. If any rating event exists for `(user, doc)`, the **latest** rating overrides implicit events (`rate 3` yields `0.0` and is excluded from centroids); otherwise the maximum implicit score wins.
- **Source files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)
- **Evidence vs. Theory:** **Implemented:** `IMPLICIT_SCORING_MAP` and `user_profile()` in `cb.py`, tested in `test_cb.py`. **Theory:** Explicit ratings are higher-intent feedback than implicit dwell/clicks.

### Q5 (Rocchio Centroid & Time Decay)
- **Question:** Why does `cb.py` combine Rocchio (`alpha=0.0, beta=1.0, gamma=0.5`) with a 7-day exponential decay half-life, and what role does `old_profile` (`q0`) play?
- **Answer outline:** Exponential decay $2^{-\Delta t / 7}$ down-weights older interactions so shifting user interests (verified by the `drifter` bot archetype) adapt smoothly, while `gamma=0.5` subtracts dismissed/low-rated docs at half the positive weight. When onboarding topics exist, `old_profile` (`q0`) provides an L2-normalised prior centroid over non-muted matching docs.
- **Source files:** [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)
- **Evidence vs. Theory:** **Implemented:** `DEFAULT_ROCCHIO_*`, `DEFAULT_HALF_LIFE_DAYS = 7.0`, `old_profile` in `recommend_cb`. **Theory:** Relevance feedback with temporal forgetting balances stability and concept drift.

### Q6 (Burke Switching & Cold-Start Diversification)
- **Question:** Trace the exact switching boundary in `ContentBasedRecommender.recommend()`, including what happens when `interactions < 3` with and without onboarding topics.
- **Answer outline:** `ContentBasedRecommender` counts only `INTERACTION_EVENT_TYPES` (`open, read, save, dismiss, rate`; passive `impression` events do not count). At `< 3`, if the user has non-muted onboarding topics overlapping unread docs, it ranks by `(topic_overlap DESC, recency DESC, doc_id ASC)` and applies `_diversify_by_type` (max 4 per type in top 10) on `shelf="for_you_topics"`; otherwise it falls back to `RecencyBaseline` (`shelf="recent"`). At `>= 3`, it calls `recommend_cb(..., shelf="for_you")`.
- **Source files:** [`backend/src/erudios/recsys/interface.py`](../../../backend/src/erudios/recsys/interface.py)
- **Evidence vs. Theory:** **Implemented:** `ContentBasedRecommender.recommend`, `_diversify_by_type`, tested in `test_cb_feed_integration.py` and `test_explain.py`. **Theory:** Burke switching hybrid avoids noisy cold-start personalization.

### Q7 (Knowledge-Based Cascade & QuickXPlain Minimality)
- **Question:** In `quickxplain.py`, what is the difference between a *minimal* conflict set and a *minimum-cardinality* conflict set, and how does `feed_routes.py` use it?
- **Answer outline:** A minimal conflict $CS \subseteq C$ satisfies $\neg\text{consistent}(CS)$ and $\forall c \in CS: \text{consistent}(CS \setminus \{c\})$—removing any single constraint restores consistency, though another minimal conflict might have fewer elements (minimum-cardinality). When `active_constraints` yields 0 docs, `feed_routes.py` runs `quickxplain(active_constraints, _is_consistent)` over corpus docs and renders `Repair: Remove "<name>"` URLs.
- **Source files:** [`backend/src/erudios/recsys/quickxplain.py`](../../../backend/src/erudios/recsys/quickxplain.py), [`backend/src/erudios/recsys/kb.py`](../../../backend/src/erudios/recsys/kb.py), [`backend/src/erudios/web/routes/feed_routes.py`](../../../backend/src/erudios/web/routes/feed_routes.py)
- **Evidence vs. Theory:** **Implemented:** `quickxplain()` with greedy minimality guard, tested with brute-force minimality checks in `test_quickxplain.py`. **Theory:** Junker (2004) divide-and-conquer conflict detection.

### Q8 (Explanations & Cross-User Privacy)
- **Question:** How does `explain(user_id, doc_id)` guarantee there is no cross-user leakage, and how does topic muting affect both `recommend_cb` and `explain`?
- **Answer outline:** `explain` queries `repo.get_user_events(user_id)` strictly scoped to `user_id`, restricting `similar_read_docs` to the user's own interacted docs (positive interactions preferred). Both `recommend_cb` and `explain` fetch `repo.get_muted_topics(user_id)` and skip profile events, onboarding priors, and candidate docs whose topic list is a non-empty subset of `muted_topics`.
- **Source files:** [`backend/src/erudios/recsys/explain.py`](../../../backend/src/erudios/recsys/explain.py), [`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py)
- **Evidence vs. Theory:** **Implemented:** `explain()`, `muted_topics` filtering, tested in `test_explain.py`. **Theory:** Scrutable profiles couple transparent rationale with user-editable control.

### Q9 (Offline Evaluation — Exposure Bias & Ground-Truth Dilemma)
- **Question:** In `reports/results.md`, `cb_tfidf` achieves `nDCG@10 = 0.371` vs `recency = 0.185` with `std = 0.000`. Why is `std = 0.000` for deterministic baselines, and why does `unseen != negative` limit what we can conclude?
- **Answer outline:** `popularity`, `recency`, and `cb_tfidf` are deterministic given `data/splits/time_split.json`, so varying the seed (`42, 43, 44`) only changes `random` (`0.078 ± 0.010`). Moreover, `1,939/1,939` test interactions were logged on the `for_you` shelf, meaning offline metrics suffer strong exposure bias—items never shown by the logging policy have unknown true relevance rather than negative relevance.
- **Source files:** [`backend/src/erudios/eval/metrics.py`](../../../backend/src/erudios/eval/metrics.py), [`backend/src/erudios/eval/splits.py`](../../../backend/src/erudios/eval/splits.py), [`backend/src/erudios/eval/run.py`](../../../backend/src/erudios/eval/run.py), [`reports/results.md`](../../../reports/results.md)
- **Evidence vs. Theory:** **Implemented & Measured:** `reports/results.md`, `time_split.json`, `relevant = implicit_score >= 2.0`. **Theory:** Offline/online mismatch and selection bias require online A/B tests for causal proof.

### Q10 (Beyond-Accuracy Trade-offs & Trending)
- **Question:** Why does `recency` have only `18.6%` `Coverage@10` while `random` has `75.5%` and `cb_tfidf` has `65.6%`, and how does `trending.py` balance freshness with engagement?
- **Answer outline:** `recency` recommends the same newest window of documents to every user, concentrating exposure on `18.6%` of the catalog, whereas `cb_tfidf` personalizes across user centroids (`65.6%` coverage, `0.910` ILD@10). Separately, `trending_score` in `trending.py` aggregates `open/read/save/rate/impression` weights multiplied by $2^{-\Delta t / 3.0}$ over 7-day and 30-day windows so high-engagement items surface alongside fresh ones.
- **Source files:** [`backend/src/erudios/eval/metrics.py`](../../../backend/src/erudios/eval/metrics.py), [`backend/src/erudios/analytics/trending.py`](../../../backend/src/erudios/analytics/trending.py), [`reports/results.md`](../../../reports/results.md)
- **Evidence vs. Theory:** **Implemented & Measured:** `Coverage@10` & `ILD@10` in `reports/results.md`; `trending_score()` tested in `test_trending.py`. **Theory:** Accuracy–diversity–coverage trade-off prevents filter bubbles and popularity concentration.

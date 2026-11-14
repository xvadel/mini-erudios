# MILESTONES MVP — mini-erudios (time-boxed, keeps the basics of both courses)

Replaces M6–M13 of v4. M0, M3, M4, M5 are done. Rule: **no new features until S6 is finished.** Every interface stays pluggable so the cut items can be added later without rewrites.

## What the MVP must prove (per course)
**IRS:** website with accounts; user activity captured; recommendations from that activity (content-based + Rocchio, knowledge-based filters with QuickXPlain, switching hybrid); explanations + editable profile; data analysis incl. trending; offline evaluation vs baselines; documented decision not to use CF.
**LLM:** an agent (hand-written loop, tools, guardrails) wired into the site; structured-output tagging with evaluation; decoding experiment; preference-pairs note (lecture 5); traceability report. Concepts not implemented are marked "explained only" in the matrix (this is honest and allowed by CLAUDE.md §12).

## Plan (about 11–14 Claude Code sessions)

| # | Session | Delivers | Course value |
|---|---|---|---|
| S0 | Freeze data | commit gold + tags, refit index, regenerate bots once | data for S4/S5 |
| S1 | Explanations + My interests | "Why this?" popover, editable interests, hybrid documented as Burke *switching* | IRS explanations, scrutability |
| S2 | Filters + QuickXPlain | filter panel, minimal conflict + repair buttons, 2 critique buttons | IRS knowledge-based |
| S3 | Agent | Tavily search → ingest → recommend, guardrails, chat panel, trace | LLM agent (required) |
| S4 | Analytics + trending | /trending, 3 plots, why_not_cf.md with numbers | IRS data analysis (required) |
| S5 | Offline eval | time split, P@k / nDCG@k / coverage, baselines vs CB | IRS evaluation |
| S6 | Reports + demo + defense | both REPORT.md from the matrices, demo script, mock defense | graded deliverables |
| S7 (optional) | Extras | preference-pairs export, SentenceTransformers backend | LLM L2 / L5 |

**Cut list (explicitly NOT in the MVP, all pluggable later):** collaborative filtering; exploration slice and Burke cascade/mixed beyond KB→CB; compound critiques; embeddings variant; LoRA; LLM-as-judge; k-means segmentation; real-user study; polishing the UI; gold-label perfection (keep what you have, state the limitation).

## Extensibility hooks (keep these, they make later growth cheap)
`Recommender.recommend(user_id, k, now)` interface · `EmbeddingBackend` protocol · list of `Constraint` objects · tool registry in `agent/tools.py` · `analytics/run.py` single command · versioned prompts · traceability matrices.

---

## S0 — Freeze the data (1 session)
Do first, in your terminal: commit gold labels and data (see earlier commands). Then:
```
S0. Windows/PowerShell, terminal only. No prompt changes, no new tagging runs.
1. Fix only the obvious errors in my gold labels with scripts/fix_gold.py if it exists (I will do this myself); do not touch topics.jsonl.
2. Refit the TF-IDF index (version bump, verify), update docs/mini/shared/data.md with corpus stats (docs per source/type/topic).
3. Regenerate the bots (SEED=42) against the CB feed; record the new hash and per-archetype event counts; update data/simulated/README.md.
4. docs/mini/LOG.md: note that the tagger over-tags (3.2-3.6 topics per doc vs 1.25 in gold), that v1 vs v2 F1 difference is not significant (CI spans 0), and that gold labels had corrections.
5. make test lint trace, commit, tag data-frozen. Stop.
```

## S1 — Explanations + My interests (1–2 sessions)
```
S1. Optional authorisation (delete this line to write it yourself): implement explain yourself.
recsys/explain.py: explain(user_id, doc_id) -> structured dict {similar_read_docs: top 2 docs the user read/saved/rated 4-5 by cosine to this doc, shared_terms: top 5 TF-IDF terms common to the doc and the user profile,
source, shelf} plus a deterministic template renderer to English text. Explanations may reference only docs the user interacted with.
Web: a "Why this?" popover on every feed card; a "My interests" page listing the top inferred topics/terms with a Mute button; muted topics are stored per user and ignored by the profile
(events on docs whose tags are all muted are skipped) and by recommendations.
Document in the IRS matrix that the feed is a Burke *switching* hybrid (recency below 3 interactions, CB at or above).
Tests: explanations reference only interacted docs; muting changes the next feed; leakage test between users still green; hybrid boundary (2 vs 3 interactions).
Update the IRS matrix (explanations, hybrid switching, scrutable profile). Run make test lint trace. Stop.
```

## S2 — Filters + QuickXPlain (2 sessions)
Constraints: doc type, source, topic include/exclude, max reading minutes (word_count/200), recency window.
```
S2 step 1. Stubs + failing tests only (xfail strict). recsys/kb.py: Constraint(name, predicate(doc, user)), filter_docs. recsys/quickxplain.py: quickxplain(constraints, is_consistent) -> one minimal conflict set.
apply_critique for two unit critiques: 'shorter' (lower max minutes) and 'newer' (shrink recency window).
Tests: toy corpus with a known minimal conflict; property test on 20 random over-constrained users: each conflict is inconsistent and minimal (brute force); removing any one conflict constraint restores >= 1 doc.
Web (you implement): filter panel on the feed; filters are applied BEFORE CB ranking (KB -> CB cascade); when the result is empty, show the minimal conflict and one repair button per constraint in it; two critique buttons.
Update the IRS matrix (CSP/QuickXPlain, critiquing, Burke cascade). Stop and wait.
```
Then implement `quickxplain` yourself (or authorise Claude Code and pass the defense walkthrough), remove the xfail markers, commit.

## S3 — Agent (3 sessions)
Needs `TAVILY_API_KEY` in `.env`.
```
S3. Optional authorisation: implement the agent loop yourself and implement the guardrail checks yourself (otherwise I write them).
1. agent/tavily.py (non-core): plain httpx, key from env, disk cache, per-run call budget 3, query logging; read the current Tavily docs, do not guess; recorded-fixture tests, no network.
2. Stubs + failing tests: agent/tools.py with 3 tools: search_web(query), fetch_and_ingest(url), recommend(user_id, k); agent/loop.py (hand-written while loop, max_steps 6, Pydantic arg validation, token budget, timeout);
   agent/guardrails.py (doc-id validation, URL policy: http/https only, block private/loopback/link-local IPs and non-allow-listed domains unless the user approves, delimit + truncate fetched text, fetched text never triggers tool calls).
   FakeLLM tests: normal flow (gap -> search_web -> fetch_and_ingest -> recommend); unknown doc id rejected; loop stops at step 6; Tavily budget exceeded handled; private-IP URL blocked; injection text in a fetched page does not trigger a tool call.
3. Web (you implement): chat panel on the feed that calls the agent and shows the tool-call timeline; every run writes logs/agent_traces/*.jsonl.
4. data/golden_tasks.jsonl with 5 tasks I will write (discover topic, over-constrained request, empty topic, adversarial, normal) and a runner printing task success, invalid-id rate, injection success, steps, tokens, Tavily calls; one locally hosted poisoned page as a fixture; report with and without guardrails.
Update the LLM matrix (agents, tool calling, context, decoding). Stop after stubs/tests.
```

## S4 — Analytics + trending (1–2 sessions)
```
S4. Optional authorisation: implement trending_score yourself.
Stub + failing test for analytics/trending.py: trending_score(doc, events, now, window_days, half_life_days) = time-decayed engagement (weights from the scoring map) optionally multiplied by growth vs the previous window (I write it).
Then implement: /trending page (7-day and 30-day lists, docs and topics); one command `uv run python -m erudios.analytics.run` producing reports/analytics/*.png and results.md with:
(1) topic share per week, (2) funnel impression -> open -> read -> save overall and per shelf and per archetype, (3) CTR/save rate of for_you vs recent shelves. Label every plot "simulated" where bot data is included.
Write docs/mini/irs/why_not_cf.md with real numbers from our data: user-item matrix density, median interactions per user and per doc, share of docs with fewer than 3 interactors; then the argument (sparsity, cold start, circular bot data, content-first domain). No CF code.
Update the IRS matrix (case-study metrics, CF justified). make test lint trace. Stop.
```

## S5 — Offline evaluation (1–2 sessions)
```
S5. Optional authorisation: implement the metrics yourself.
eval/splits.py: time-based per-user split stored once. Stubs + failing tests for eval/metrics.py: Precision@k, nDCG@k, catalog coverage, intra-list diversity with hand-computed values; relevant = implicit score >= 2 (state in the docstring; unseen is not negative).
eval/run.py: random, popularity, recency, CB-tfidf (and CB with the default filters if cheap); 3 seeds, mean +- std -> reports/results.json and results.md; plus an adaptation curve (nDCG@10 vs number of interactions).
State the simulated-data/circularity caveat in the report header. Update the IRS matrix (offline evaluation, ground-truth dilemma). Stop.
```

## S6 — Reports, demo, defense (2 sessions)
```
S6. Fill docs/mini/llm/REPORT.md and docs/mini/irs/REPORT.md from the matrices (concept -> how applied -> files -> results), docs/mini/shared/architecture.md (mermaid), tables loaded from reports/ never retyped.
Mark every concept that is not implemented as "explained only" with a short note under experiments/ or analysis/ (transformers L3, RLHF/LoRA L5, collaborative filtering -> why_not_cf.md). Run check_traceability.py.
Demo script, 3 scenarios: (1) new account -> onboarding -> reads/rates -> feed adapts with "Why this?"; (2) over-constrained filters -> QuickXPlain repair; (3) agent discovers sources through Tavily and a poisoned page fails to hijack it; plus /trending and the analytics plots.
Then act as a strict examiner: 20 questions across both courses (ask me to open the file that implements each answer), grade 0-2, show where I was vague, include 3 questions on why CF was not used.
```

## S7 — Optional extras (only if time remains)
Export (prompt, chosen, rejected) preference pairs from ratings (4–5 vs 1–2) and dismissals with a dataset card and a note on how they would feed a reward model/DPO; SentenceTransformers backend behind `EmbeddingBackend` with one comparison row in the offline table.

## MVP done = this demo works end to end on a fresh clone
sign up → onboarding → feed (recency) → after 3 interactions feed switches to for_you with "Why this?" → filters with an empty result show the QuickXPlain conflict → agent chat finds new docs via Tavily and they appear in the feed → /trending and analytics plots → traceability check passes → both REPORT.md filled.

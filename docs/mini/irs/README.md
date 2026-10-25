# IRS Traceability Matrix — mini-erudios

One row per lecture concept. `Status` must be `todo` → `done`.
When `done`, **all paths in "Files" and "Tests" must exist** (`scripts/check_traceability.py` enforces this).
Honest mapping: if a concept is only explained and not implemented, write "explained only" and link a note under `analysis/`.

| Lecture / module | Concept | How it is applied here (1–2 sentences) | Files (paths) | Tests | Evidence (results/plot/trace) | Demo step | 30-second explanation | Status |
|---|---|---|---|---|---|---|---|---|
| Module 1 — Paradigms | Overview of RS paradigms (CB, CF, KB, hybrid) | The recommender uses all four paradigms in a switching/cascade/mixed hybrid depending on user interaction history. | todo | todo | todo | todo | todo | todo |
| Module 1 — Paradigms | Preference elicitation (onboarding) | At sign-up users pick topics, level, and languages; these seed the interest profile before any interactions exist. | todo | todo | todo | todo | todo | todo |
| Module 1 — Paradigms | User activity capture (event logging) | Every impression, open, dwell, save, dismiss and rating is logged via the HTTP API into the events table. | todo | todo | todo | todo | todo | todo |
| Module 2 — CF | User-based CF / Pearson correlation | Computes Pearson similarity over co-interacted documents using implicit scores; used in the CF recommender path. | todo | todo | todo | todo | todo | todo |
| Module 2 — CF | Item-based CF / adjusted cosine | Adjusted-cosine item similarity (mean-centres per user) used for item-based prediction. | todo | todo | todo | todo | todo | todo |
| Module 2 — CF | SVD-based prediction | Matrix factorisation via truncated SVD on the implicit feedback matrix; missing entries handled as documented. | todo | todo | todo | todo | todo | todo |
| Module 3 — Content-based | TF-IDF / cosine similarity | Hand-coded TF-IDF (with documented variant choices) and cosine similarity form the document representation for CB filtering. | todo | todo | todo | todo | todo | todo |
| Module 3 — Content-based | Rocchio + time decay | User profile is a Rocchio centroid (α inertia, β positive, γ negative) weighted by implicit scores and exponential time decay. | todo | todo | todo | todo | todo | todo |
| Module 4 — Knowledge-based | CSP / constraint filtering | User constraints (type, language, recency, level, topics) are modelled as predicates; filter_docs selects qualifying docs. | todo | todo | todo | todo | todo | todo |
| Module 4 — Knowledge-based | QuickXPlain — conflict explanation | QuickXPlain finds a minimal conflicting constraint subset when no doc satisfies all filters; shown to the user. | todo | todo | todo | todo | todo | todo |
| Module 4 — Knowledge-based | Critiquing | Unit critiques ('shorter', 'newer', 'less advanced') and compound critiques relax or tighten constraints interactively. | todo | todo | todo | todo | todo | todo |
| Module 5 — Hybrid | Burke hybrid taxonomy (switching, cascade, mixed) | Switching: CB when ≥N events, fallback to onboarding+KB+recency. Cascade: KB pre-filters before CB/CF scoring. Mixed: exploration slice labelled 'explore'. | todo | todo | todo | todo | todo | todo |
| Module 6 — Explanations | Structured explanations + scrutable profile | Every recommendation carries a structured explanation {similar items, shared terms, constraints, source}; users can inspect and delete inferred interests. | todo | todo | todo | todo | todo | todo |
| Module 7 — Evaluation | Offline evaluation metrics (Precision@k, Recall@k, MAP@k, nDCG@k) | Hand-coded offline metrics evaluated on a time-based split; multiple baselines reported. | todo | todo | todo | todo | todo | todo |
| Module 7 — Evaluation | Offline/online mismatch & ground-truth dilemma | Stated in every metric docstring: unseen ≠ negative; bots provide labelled ground truth; circularity caveat documented. | todo | todo | todo | todo | todo | todo |
| Module 7 — Evaluation | Beyond-accuracy metrics (coverage, diversity, novelty) | Catalog coverage, intra-list diversity, and novelty reported alongside accuracy metrics across all recommender variants. | todo | todo | todo | todo | todo | todo |
| Module 8 — Case-study metrics | Engagement funnel + recommendation impact | Funnel (impression→open→read→save) per shelf and archetype; CTR and save rate compared across shelves. | todo | todo | todo | todo | todo | todo |
| Module 9 — Consumer effects | Filter-bubble risk + exploration slice | Mixed hybrid allocates ≥20% of feed to under-explored topics (long-tail shelf) to counteract overspecialisation. | todo | todo | todo | todo | todo | todo |

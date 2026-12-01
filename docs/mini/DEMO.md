# Live Demonstration Script — mini-erudios (6-Minute Walkthrough)

**Target Audience:** Technical Examiners, Course Instructors, and Peer Engineers  
**Launch Command:** `make demo` (or `uv run uvicorn erudios.web.app:app --host 0.0.0.0 --port 8000`)  
**Seeded Accounts:**
- **Cold-Start User (0 interactions):** `demo_new` / `demopass123`
- **Active Reader (Warm profile):** `demo_active` / `demopass123`

---

## Chronological Walkthrough

### Step 1 (0:00 – 1:00) | Login as `demo_new` & Cold-Start Behavior

1. **Action:**
   - Open `http://localhost:8000/login` and sign in as **`demo_new`** / **`demopass123`**.
   - Landing page redirects to `/feed`.
2. **What to Show:**
   - The shelf label is **`for_you_topics`** (if onboarding topics match corpus docs) or **`recent`** (if none overlap), diversified across document types (`repo`, `article`, `docs`) via `_diversify_by_type`.
   - Personalized Rocchio `for_you` is **not** active yet because interaction count $N = 0 < 3$ (`ContentBasedRecommender` in `backend/src/erudios/recsys/interface.py`).

### Step 2 (1:00 – 2:15) | Crossing the Threshold ($N \ge 3$) & Explanations

1. **Action:**
   - Interact with 3 separate articles on `/feed` (open in `/doc/{id}` or click **Save** / submit a 4–5 star rating).
   - Reload `/feed`.
2. **What to Show:**
   - The shelf switches to **`for_you`** (Rocchio + TF-IDF cosine ranking).
   - Click **"Why this?"** on a card to expand the deterministic explanation (`recsys/explain.py`): `similar_read_docs` (up to 2 interacted docs with cosine scores), `shared_terms` (up to 5 TF-IDF terms), and `source`.
   - Visit `/interests` to show inferred topics/terms and **Mute/Unmute** controls.

### Step 3 (2:15 – 3:30) | Knowledge-Based Filtering & QuickXPlain Repair

1. **Action:**
   - In the `/feed` filter panel, enter an over-constrained combination (e.g., **Doc Type:** `docs`, **Recency (Days):** `1`, **Topic:** `collaborative-filtering`) and click **Filter**.
2. **What to Show:**
   - 0 documents match; instead of an empty page, the **QuickXPlain Conflict Explanation** card appears (`recsys/quickxplain.py`).
   - Show the one-click **`Repair: Remove "<constraint>"`** buttons (links removing one conflicting query parameter at a time).
   - Click one repair button and confirm matching documents immediately appear.

### Step 4 (3:30 – 4:30) | Personalized Conversational RAG Chat & Optional Web Agent (`/chat`)

1. **Action (Conversational RAG — Default `/chat`):**
   - Open `/chat` from the navigation bar (`Personalized Study Chat`).
   - Ask a study question grounded in the stored library (e.g., `"Explain self-attention"`), then ask a follow-up (`"Why do we need Query, Key, and Value?"`) in the same conversation.
   - Next, ask an out-of-library question (e.g., `"Explain photosynthesis in chloroplasts"`) or click **+ New Conversation** to start an isolated thread.
   - *(Requires `LLM_API_KEY` for live generation; tested offline with `FakeLLM`.)*
2. **What to Show:**
   - Library-backed answers display a **`From Your Library`** or **`Combined (Library + General)`** attribution badge plus clickable `/doc/{id}` links that open the cited stored documents in the Reader.
   - Out-of-library questions display a **`General Knowledge`** badge and explicitly state no relevant library sources were found—without calling `search_web`.
   - Separate conversations appear in the **Conversations** sidebar without leaking context between threads.
3. **Optional External Web Discovery (`GET /chat?q=...`):**
   - Submit a query in the sidebar's **Optional External Discovery** box (`Run Web Agent`) to invoke `run_agent_loop`, execute `search_web` → `fetch_and_ingest` → `recommend` (requires `TAVILY_API_KEY`), and inspect the **Audit Trace Timeline** rendered by `chat.js`.

### Step 5 (4:30 – 5:15) | Time-Decayed Trending (`/trending`)

1. **Action:**
   - Open `/trending` and switch between **7-Day** and **30-Day** windows.
2. **What to Show:**
   - Top trending topics (`#llm`, `#ai-engineering`, `#llm-agents`, `#evals`, `#llm-apps`) and top trending documents computed by `trending_score()` (`half_life_days = 3.0`).

### Step 6 (5:15 – 6:00) | Offline Evaluation, Analytics Artifacts & CI Checks

1. **What to Show:**
   - Open [`reports/results.md`](../../reports/results.md) (`cb_tfidf` nDCG@10 = **0.371**, P@10 = **0.355**, Coverage@10 = **0.656** vs `popularity` nDCG@10 = **0.269** and `recency` nDCG@10 = **0.185**) and [`reports/analytics/results.md`](../../reports/analytics/results.md) (`for_you` +9.4% CTR and +62.3% Save Rate vs `recent`, **simulated data**).
   - Inspect generated plots (`reports/adaptation_curve.png`, `reports/analytics/*.png`).
2. **CLI Verification Commands:**
   ```bash
   uv run python scripts/demo_check.py
   uv run python scripts/check_traceability.py
   uv run ruff check .
   uv run pytest -q --ignore=backend/tests/bots
   ```

# Live Demonstration Script — mini-erudios (6-Minute Walkthrough)

**Target Audience:** Technical Examiners, Course Instructors, and Peer Engineers  
**System Status:** Demo-Ready, Fully Seeded  
**Credentials:**
- **Cold-Start User (0 interactions):** `demo_new` / `demopass123`
- **Active Reader (Warm profile):** `demo_active` / `demopass123`

---

## Chronological Click-by-Click Presentation Script

### Minute 0:00 – 1:00 | Step 1: Login as `demo_new` & Cold-Start Behavior

1. **Action:**
   - Open browser at `http://localhost:8000/login`.
   - Log in with username **`demo_new`**, password **`demopass123`**.
   - Landing page redirects to `/feed`.
2. **What to Show on Screen:**
   - Point to the navigation bar highlighting the **Feed** tab.
   - Point to the feed shelf header: **"Recent Articles"** (or fallback recency shelf).
   - Point out that there is NO personalized `for_you` shelf yet because interaction count $N = 0 (< 3)$.
3. **What to Say:**
   > *"Welcome to mini-erudios. We begin with our cold-start test account, `demo_new`. Notice that the system identifies this user as having zero historical interactions. Following the Burke switching hybrid paradigm, the recommender does not attempt premature personalization; instead, it serves the `recent` baseline shelf seeded by initial onboarding tags."*

---

### Minute 1:00 – 2:15 | Step 2: Crossing the Threshold ($N \ge 3$) & Profile Adaptation

1. **Action:**
   - On the `/feed` page, interact with 3 separate articles:
     - Article 1: Click the card to open in reader (`/doc/{id}`), stay for dwell or click **Save**.
     - Article 2: Click **Save** on a second document related to LLMs.
     - Article 3: Submit a 5-star rating using the inline rating widget on a third document.
   - Navigate back to `/feed` (or click **Feed** in navbar).
2. **What to Show on Screen:**
   - The feed has transformed: the top shelf is now labeled **`for_you`**.
   - The articles displayed are topically focused around the clicked documents.
   - Click the **"Why this?"** button on the first card to reveal the structured explanation modal/box.
   - Show the similar read docs (with cosine similarity scores, e.g. 0.74) and shared profile terms (e.g. `llm`, `rag`, `evals`).
3. **What to Say:**
   > *"Now that we have performed 3 interactions, we cross our empirically determined adaptation threshold. Notice how the feed immediately adapts: the Burke switching hybrid transitions from the baseline shelf to our Rocchio Content-Based `for_you` shelf. When we expand 'Why this?', we don't get black-box latent factors; we get deterministic, inspectable provenance showing exact previously read articles and shared TF-IDF vocabulary."*

---

### Minute 2:15 – 3:30 | Step 3: Knowledge-Based Filtering & QuickXPlain Conflict Explanation

1. **Action:**
   - In the filter controls on `/feed`, apply an intentionally over-constrained filter combination:
     - **Document Type:** `docs`
     - **Recency Window:** `1 day` (last 24 hours)
     - **Topic:** `collaborative-filtering`
   - Click **Apply Filters**.
2. **What to Show on Screen:**
   - The feed detects that 0 documents satisfy all three criteria.
   - Instead of a silent failure or empty screen, a warning banner appears with the **QuickXPlain** minimal conflict diagnosis.
   - Show the identified minimal conflict set: e.g., `published within 1 days` and `topic: collaborative-filtering`.
   - Point to the one-click repair buttons: `[Relax recency to 30 days]` or `[Remove topic filter]`.
   - Click **[Relax recency to 30 days]** and observe matching documents immediately populate.
3. **What to Say:**
   > *"In technical documentation systems, users frequently apply contradictory criteria. Here we apply an impossible combination. Instead of returning an unhelpful empty screen, Junker's QuickXPlain recursive algorithm isolates the minimal conflicting subset of constraints. It then provides one-click interactive repair actions to relax the exact conflicting predicate."*

---

### Minute 3:30 – 4:30 | Step 4: Autonomous Discovery via Tavily & Audit Trace (`/chat`)

1. **Action:**
   - Click **Chat** in the top navigation bar to visit `/chat`.
   - In the search prompt, enter: `"find me more on RAG"` and click **Run Agent**.
2. **What to Show on Screen:**
   - The agent executes its bounded 6-step loop.
   - Show the returned recommended documents.
   - Scroll down to the **Audit Trace Timeline** (powered by `chat.js` reading the JSONL trace log).
   - Expand an entry to show the structured tool call: `search_web` (Tavily budget slot consumed), input parameters, and security guardrail verification.
3. **What to Say:**
   > *"Mini-erudios features an autonomous agent for continuous content discovery. Unlike unstructured chatbots, our agent loop is bounded to 6 steps and strictly audited. It calls the Tavily Search API under a per-run 3-call budget, caches queries by SHA-1 hash to eliminate redundant external egress, and sanitizes untrusted HTML before corpus upsert. Every tool step is permanently captured in our JSONL audit trace."*

---

### Minute 4:30 – 5:15 | Step 5: Time-Decayed Trending (`/trending`)

1. **Action:**
   - Click **Trending** in the navigation bar to navigate to `/trending`.
   - Toggle between **7-Day** and **30-Day** views using the window switcher.
2. **What to Show on Screen:**
   - Top trending topics ranked with time-decayed engagement scores (e.g., `#llm`, `#ai-engineering`, `#evals`).
   - The top trending articles list displaying their computed engagement scores and source attribution.
3. **What to Say:**
   > *"On the Trending page, we observe ecosystem activity aggregated over sliding time windows. Rather than a raw hit counter, our trending engine computes time-decayed engagement with a 3.0-day half-life, weighting deliberate saves and deep reads higher than casual impressions. Comparing 7-day vs 30-day windows clearly reveals fast-rising versus evergreen topics."*

---

### Minute 5:15 – 6:00 | Step 6: System Analytics & Offline Evaluation (`/analytics`)

1. **Action:**
   - Click **Analytics** in the navigation bar to open `/analytics`.
2. **What to Show on Screen:**
   - Highlight the prominent yellow **Simulated Data Notice & Limitations** banner.
   - Walk through the offline evaluation table:
     - `cb_tfidf`: nDCG@10 of **0.371**, Precision@10 of **0.355** outperforming `popularity` (0.269) and `recency` (0.185).
     - Catalog Coverage: `cb_tfidf` reaches **65.6%** catalog exploration vs. `recency`'s severe concentration at **18.6%**.
   - Show the 3 embedded charts:
     - Funnel by Shelf & Archetype (impression $\to$ open $\to$ read $\to$ save).
     - CTR and Save Rate lift (+9.4% CTR and +62.3% save rate for `for_you` vs `recent`).
     - 3-week topic transition chart showing interest evolution.
3. **What to Say:**
   > *"We conclude on our Analytics dashboard. We openly document that all evaluation is conducted on our 40-bot simulated cohort. The offline evaluation proves that our Rocchio TF-IDF model substantially improves ranking accuracy while maintaining 65.6% catalog coverage. Furthermore, our behavioral funnel reveals that personalized `for_you` recommendations deliver a 62% lift in save conversions over the recency baseline."*

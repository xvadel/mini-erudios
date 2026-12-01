# System Architecture — mini-erudios

This document describes the **implemented** architecture of `mini-erudios` across three views: overall system, IRS recommendation and filtering pipeline, and LLM agent execution flow. Planned/deferred components (e.g., dense embeddings, collaborative filtering, LLM planner) are omitted.

---

## 1. Overall System Architecture

```mermaid
flowchart TD
    subgraph External["External Services & Sources"]
        Sources["Allow-Listed Sources (data/sources.yml)"]
        LLMAPI["OpenAI-Compatible LLM API (llm/client.py)"]
        TavilyAPI["Tavily Search API (agent/tavily.py)"]
        WebPages["External HTTP/HTTPS Pages"]
    end

    subgraph Data["Ingestion, Corpus & Storage"]
        Ingest["Ingest Pipeline (erudios/ingest/)"]
        Tagger["Topic Tagger (corpus/tagging.py)"]
        Corpus["JSONL Corpus (209 docs, data/corpus/)"]
        Labels["Labels (topics.jsonl: 209, gold_topics.jsonl: 40)"]
        DB["SQLite DB (219 docs, 62 users, 43,422 events)"]
    end

    subgraph Recsys["Recommender & Analytics (erudios/recsys/, analytics/, eval/)"]
        TFIDF["TF-IDF Index (219 x 646, cb.py)"]
        Recommender["ContentBasedRecommender (interface.py)"]
        Explain["Explain Engine (explain.py)"]
        Trending["Trending Engine (trending.py)"]
        Eval["Offline Eval & Analytics (eval/run.py, analytics/run.py)"]
    end

    subgraph Agent["Bounded Agent (erudios/agent/)"]
        Loop["Deterministic Loop (MAX_STEPS=6, loop.py)"]
        Tools["3 Tools: search_web, fetch_and_ingest, recommend"]
        Guardrails["Guardrails (URL, 2 MiB cap, 10k budget, trafilatura)"]
        Traces["JSONL Traces (logs/agent_traces/)"]
    end

    subgraph Web["FastAPI + Jinja2 Web App (erudios/web/)"]
        Routes["Auth & Feed Routes (auth_routes.py, feed_routes.py)"]
        RAG["Conversational RAG (erudios/rag/: chunking, retriever, service)"]
        Pages["Pages: /feed, /doc, /interests, /trending, /chat, /search, /saved"]
    end

    Sources --> Ingest --> Corpus
    Corpus --> Tagger
    LLMAPI --> Tagger
    Tagger --> Labels
    Corpus --> DB
    Labels --> DB

    DB --> TFIDF
    TFIDF --> Recommender
    DB --> Recommender
    Recommender --> Explain
    DB --> Trending
    DB --> Eval

    Loop --> Tools
    Tools --> Guardrails
    Guardrails --> TavilyAPI
    Guardrails --> WebPages
    Tools --> DB
    Tools --> Recommender
    Loop --> Traces

    DB --> RAG
    Corpus --> RAG
    TFIDF --> RAG
    LLMAPI --> RAG
    RAG --> Routes

    Recommender --> Routes
    Explain --> Routes
    Trending --> Routes
    Loop --> Routes
    Traces --> Routes
    Routes --> Pages
```

---

## 2. IRS Recommendation and Filtering Pipeline

```mermaid
flowchart LR
    Req["GET /feed (user_id, query_params)"] --> Count["Count user interaction events (exclude impressions)"]
    Count --> Switch{"interactions >= 3?"}

    Switch -- "Yes (Warm)" --> Profile["Rocchio Profile (cb.py): IMPLICIT_SCORING_MAP + 7-day decay + muted_topics filter"]
    Profile --> ExcludeSeen1["Exclude seen docs & all-muted docs"]
    ExcludeSeen1 --> KBCascade1["KB Filter Predicates (kb.py): type, source, topic, max_minutes, recency"]
    KBCascade1 --> CBRank["TF-IDF Cosine Ranking -> shelf='for_you'"]

    Switch -- "No (Cold-Start)" --> HasTopics{"Non-muted onboarding topics?"}
    HasTopics -- "Yes" --> TopicSort["Sort by topic overlap, recency, id + _diversify_by_type -> shelf='for_you_topics'"]
    HasTopics -- "No" --> Recency["RecencyBaseline + _diversify_by_type -> shelf='recent'"]

    CBRank --> EmptyCheck{"0 docs and active KB filters?"}
    TopicSort --> EmptyCheck
    Recency --> EmptyCheck

    EmptyCheck -- "Yes" --> QX["quickxplain(active_constraints, _is_consistent) -> Repair links"]
    EmptyCheck -- "No" --> Why["Attach explain(user_id, doc_id) + log impressions"]
```

---

## 3. LLM Agent and Tool-Execution Flow

```mermaid
flowchart TD
    Start["run_agent_loop(user_id, query) in agent/loop.py"] --> Reset["reset_agent_budget() (10k tokens, 3 Tavily calls)"]
    Reset --> Step0["Step 1 (search): search_web(query, k=5)"]
    Step0 --> Tavily["tavily.search(): SHA-1 disk cache or httpx.post + Budget.consume()"]
    Tavily --> Step1["Step 2 (ingest): up to 3 allowed URLs from results"]
    Step1 --> Guard1{"validate_url(url): http/https, ALLOWED_DOMAINS, non-private IP?"}
    Guard1 -- "Blocked" --> Skip["Log skipped step in JSONL trace, try next URL"]
    Skip --> Step1
    Guard1 -- "Allowed" --> Fetch["httpx stream (5s timeout, text/html|plain, <= 2 MiB)"]
    Fetch --> Extract["trafilatura.extract() + >= 200 words -> repo.upsert_doc()"]
    Extract --> Step2["Step 3 (recommend): TF-IDF query dot-product or recommend(user_id, k=10)"]
    Step2 --> TraceOut["Write logs/agent_traces/trace_*.jsonl -> Render in /chat?q=... via chat.js"]
    Guard1 -- "Fatal Guardrail / Budget Error" --> Abort["Log status='ERROR' in trace and return early"]
```

---

## 4. Personalized Conversational RAG Chat Pipeline (`erudios/rag/`)

```mermaid
flowchart TD
    Msg["User Message (POST /api/chat or POST /chat)"] --> Conv["Load/Create chat_conversations & bounded chat_messages history"]
    Conv --> QBuild["build_retrieval_query(): question-primary + light follow-up expansion"]
    QBuild --> Ret["retrieve_relevant_chunks(): two-stage sparse TF-IDF + bounded interest/saved boost"]
    Ret --> Chunk["chunk_document(): paragraph-aware chunks with doc ID & metadata"]
    Chunk --> Ctx["assemble_context() + build_rag_messages(): bounded context + history + system rules"]
    Ctx --> Gen["LLMClient.complete() -> JSON {answer, cited_document_ids, knowledge_usage}"]
    Gen --> Val["Validate cited_document_ids against retrieved chunks (drop fabricated IDs)"]
    Val --> Persist["Persist assistant message + sources_json + knowledge_usage -> Render in /chat"]
```

*(Normal Conversational Chat does **not** invoke `search_web` or `run_agent_loop`; external web discovery remains an explicit optional action via `GET /chat?q=...`.)*

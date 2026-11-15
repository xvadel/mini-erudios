# System Architecture — mini-erudios

```mermaid
graph TD
    %% External Data & Agents
    subgraph External ["External World & Data Sources"]
        Web["Web Sources (Arxiv, Blogs, Docs)"]
        TavilyAPI["Tavily Search API"]
        GeminiAPI["Google Gemini 2.0 Flash API"]
    end

    %% Ingestion & LLM Tagging
    subgraph Ingestion ["Ingestion & Representation Pipeline"]
        Crawler["Crawler / Trafilatura Ingestion"]
        Tagging["LLM Topic Tagging (tagging.py)"]
        TFIDF["TF-IDF Vectorizer (cb.py)"]
        Taxonomy[("25-Topic Taxonomy")]
    end

    %% Storage
    subgraph Storage ["Persistent Storage (SQLite & Disk)"]
        DB[("SQLite (erudios.db)<br/>docs, events, interests, users")]
        Cache[("Disk Cache (data/cache/tavily/)")]
        Traces[("Agent Traces (logs/agent_traces/)")]
    end

    %% Recommender Core
    subgraph Recommender ["Recommender Core (recsys)"]
        KB["Knowledge-Based (kb.py)<br/>Constraint Filter"]
        QX["QuickXPlain (quickxplain.py)<br/>Minimal Conflict Set"]
        CB["Content-Based (cb.py)<br/>Rocchio + Exponential Decay"]
        Hybrid["Burke Hybrid Router (interface.py)<br/>Switching (N<3 vs N>=3) & Cascade"]
        Trending["Trending Engine (trending.py)<br/>Time-Decayed Popularity"]
        Explain["Explanations (explain.py)<br/>Structured Why This?"]
    end

    %% Autonomous Agent
    subgraph Agent ["Autonomous Agent Loop (agent/)"]
        Loop["Agent Loop (loop.py)<br/>Max 6 steps, Pydantic actions"]
        Guardrails["Guardrails (guardrails.py)<br/>SSRF, Content-Type, Size Cap, Poison Check"]
        Tools["Tools (tools.py)<br/>search_web, fetch_and_ingest, recommend, explain"]
        Budget["Search Budget (tavily.py)<br/>Max 3 external calls / run"]
    end

    %% Web UI
    subgraph Presentation ["Web Presentation Layer (FastAPI & Jinja2)"]
        Routes["Feed & Auth Routes (feed_routes.py)"]
        FeedUI["Feed UI (/feed)<br/>for_you vs recent shelves"]
        TrendingUI["Trending UI (/trending)<br/>7-day vs 30-day"]
        InterestsUI["Scrutable Interests (/interests)<br/>Topic muting"]
        ChatUI["Chat & Agent Timeline (/chat)<br/>Trace chronology & plan approval"]
    end

    %% Offline Evaluation & Analytics
    subgraph Evaluation ["Evaluation & Analytics"]
        TimeSplit["Time-Based Split (splits.py)<br/>80% Train / 20% Test"]
        EvalRun["Offline Eval (eval/run.py)<br/>P@k, nDCG@k, Coverage, ILD"]
        AnalyticsRun["Analytics (analytics/run.py)<br/>Funnel, Archetypes, CTR Lift"]
    end

    %% Connectors
    Web --> Crawler
    Crawler --> Tagging
    Taxonomy --> Tagging
    GeminiAPI --> Tagging
    Tagging --> DB
    Crawler --> DB
    DB --> TFIDF

    %% Recommender connections
    DB --> Hybrid
    TFIDF --> CB
    Hybrid --> KB
    KB -- Over-constrained --> QX
    KB -- Valid candidates --> CB
    DB --> CB
    CB --> Explain
    DB --> Trending

    %% Agent connections
    Loop --> Guardrails
    Guardrails --> Tools
    Tools --> Budget
    Budget --> TavilyAPI
    Budget --> Cache
    Tools --> Crawler
    Tools --> Hybrid
    Tools --> Explain
    Loop --> Traces

    %% Web connections
    Hybrid --> Routes
    Trending --> Routes
    Explain --> Routes
    QX --> Routes
    Routes --> FeedUI
    Routes --> TrendingUI
    Routes --> InterestsUI
    Traces --> ChatUI

    %% Eval connections
    DB --> TimeSplit
    TimeSplit --> EvalRun
    TFIDF --> EvalRun
    DB --> AnalyticsRun
```

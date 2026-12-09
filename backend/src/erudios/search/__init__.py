"""Full-text library search decoupled from the recommendation taxonomy."""

from erudios.search.fts import ensure_fts_synced, search_library

__all__ = ["ensure_fts_synced", "search_library"]

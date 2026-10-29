from pathlib import Path

from erudios.ingest.sources import load_sources


def test_load_sources():
    sources_path = Path(__file__).parent.parent.parent.parent / "data" / "sources.yml"
    sources = load_sources(sources_path)
    assert len(sources) >= 8

    # All sources must have valid type and name
    types = {s.type for s in sources}
    assert types == {"article", "docs", "repo"}

    for s in sources:
        assert s.name
        assert s.limit >= 1
        if s.type in ("article", "docs"):
            assert s.site is not None
        elif s.type == "repo":
            assert s.github_query is not None

"""
erudios/ingest/fetch.py

HTTP fetching layer with:
  - URL canonicalization (strip utm_*, fragment, trailing slash)
  - robots.txt enforcement
  - Per-domain throttle (>=1 s, or Crawl-delay if larger)
  - Disk cache under data/raw/ (keyed by sha1 of canonical URL)
    Cached: page bodies, robots.txt, feeds, sitemaps, 404s, robots-disallowed URLs
  - Feed auto-discovery for article sources (RSS/Atom via <link rel="alternate">)
  - Sitemap discovery for docs sources (Sitemap: in robots.txt, /sitemap.xml)
  - Link-depth-1 fallback for docs sources when no sitemap is found
  - Descriptive User-Agent
  - No Authorization headers are ever stored or logged
  - --refresh flag: delete cache entries before re-fetching

IMPORTANT: GITHUB_TOKEN is handled in github.py; this module never touches it.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.robotparser
from pathlib import Path
from typing import NamedTuple

import httpx

from erudios.corpus.schema import canonicalize_url, sha1

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

USER_AGENT = "mini-erudios/0.1 (academic; github.com/xvadel/mini-erudios)"
MIN_DELAY = 1.0  # seconds

_CACHE_ROOT = Path(__file__).parent.parent.parent.parent.parent / "data" / "raw"

# Sentinel stored in cache when a URL is disallowed by robots or returned 404
_DISALLOWED_SENTINEL = "__DISALLOWED__"
_NOT_FOUND_SENTINEL = "__404__"

# When True, all cache entries are deleted before re-fetching (set by --refresh)
_refresh_mode: bool = False


def set_refresh_mode(enabled: bool) -> None:
    """Enable/disable refresh mode: when True, cache is bypassed and overwritten."""
    global _refresh_mode
    _refresh_mode = enabled
    if enabled:
        # Also reset in-process robots cache so robots.txt is re-fetched
        _robots_cache.clear()


def url_id(url: str) -> str:
    """Return sha1 of the canonical URL — used as a cache key and document id."""
    return sha1(canonicalize_url(url))


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


def _cache_path(cache_key: str, kind: str) -> Path:
    """Return the cache file path for *cache_key* and content *kind*."""
    prefix = cache_key[:2]
    return _CACHE_ROOT / kind / prefix / cache_key


def _read_cache(cache_key: str, kind: str) -> bytes | None:
    """Return cached bytes or None.  Returns None in refresh mode (cache bypassed)."""
    if _refresh_mode:
        return None
    p = _cache_path(cache_key, kind)
    if p.is_file():
        return p.read_bytes()
    return None


def _write_cache(cache_key: str, kind: str, data: bytes) -> None:
    p = _cache_path(cache_key, kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _cache_sentinel(cache_key: str, kind: str, sentinel: str) -> None:
    _write_cache(cache_key, kind, sentinel.encode())


def _is_sentinel(data: bytes, sentinel: str) -> bool:
    return data == sentinel.encode()


# ---------------------------------------------------------------------------
# Per-domain throttle
# ---------------------------------------------------------------------------

_last_fetch: dict[str, float] = {}  # netloc -> last fetch epoch


def _throttle(netloc: str, crawl_delay: float = MIN_DELAY) -> None:
    delay = max(MIN_DELAY, crawl_delay)
    now = time.monotonic()
    elapsed = now - _last_fetch.get(netloc, 0.0)
    if elapsed < delay:
        time.sleep(delay - elapsed)
    _last_fetch[netloc] = time.monotonic()


# ---------------------------------------------------------------------------
# Network request counter + URL log
# ---------------------------------------------------------------------------

_network_request_count = 0
_network_request_urls: list[str] = []


def reset_request_count() -> None:
    global _network_request_count, _network_request_urls
    _network_request_count = 0
    _network_request_urls = []


def get_request_count() -> int:
    return _network_request_count


def get_request_urls() -> list[str]:
    """Return a copy of all URLs that triggered a real network request."""
    return list(_network_request_urls)


def increment_request_count(url: str = "") -> None:
    global _network_request_count
    _network_request_count += 1
    if url:
        _network_request_urls.append(url)


# ---------------------------------------------------------------------------
# robots.txt handling
# ---------------------------------------------------------------------------

_robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}


def _get_robots(netloc: str, scheme: str, client: httpx.Client) -> urllib.robotparser.RobotFileParser:
    if netloc in _robots_cache:
        return _robots_cache[netloc]

    robots_url = f"{scheme}://{netloc}/robots.txt"
    cache_key = url_id(robots_url)
    cached = _read_cache(cache_key, "robots")

    rp = urllib.robotparser.RobotFileParser()
    if cached is not None:
        rp.parse(cached.decode(errors="replace").splitlines())
    else:
        _throttle(netloc)
        try:
            increment_request_count(robots_url)
            r = client.get(robots_url, timeout=10)
            body = r.text if r.status_code == 200 else ""
            _write_cache(cache_key, "robots", body.encode("utf-8"))
            rp.parse(body.splitlines())
        except Exception:
            _write_cache(cache_key, "robots", b"")

    _robots_cache[netloc] = rp
    return rp


def robots_allows(url: str, client: httpx.Client) -> bool:
    """Return True if robots.txt permits USER_AGENT to fetch *url*."""
    parsed = urllib.parse.urlparse(url)
    if parsed.path.rstrip("/") == "/robots.txt":
        return True
    rp = _get_robots(parsed.netloc, parsed.scheme, client)
    return rp.can_fetch(USER_AGENT, url)


def crawl_delay_for(url: str, client: httpx.Client) -> float:
    """Return the Crawl-delay for *url*'s domain, or MIN_DELAY if unspecified."""
    parsed = urllib.parse.urlparse(url)
    rp = _get_robots(parsed.netloc, parsed.scheme, client)
    delay = rp.crawl_delay(USER_AGENT)
    return float(delay) if delay is not None else MIN_DELAY


# ---------------------------------------------------------------------------
# Raw HTTP GET (with cache)
# ---------------------------------------------------------------------------


class FetchResult(NamedTuple):
    url: str          # canonical URL
    status: int       # HTTP status, or 0 for disallowed/cached-sentinel
    body: bytes
    from_cache: bool
    disallowed: bool  # blocked by robots.txt


def fetch(url: str, client: httpx.Client, *, kind: str = "pages") -> FetchResult:
    """Fetch *url* with caching, robots check, and throttling.

    Returns a FetchResult.  On cache hit, no network request is made.
    Disallowed URLs and 404s are stored as sentinels so they are never retried.
    Authorization headers are NEVER logged or stored.
    """
    canon = canonicalize_url(url)
    key = url_id(canon)
    parsed = urllib.parse.urlparse(canon)

    # --- cache check ---
    cached = _read_cache(key, kind)
    if cached is not None:
        if _is_sentinel(cached, _DISALLOWED_SENTINEL):
            return FetchResult(canon, 0, b"", True, True)
        if _is_sentinel(cached, _NOT_FOUND_SENTINEL):
            return FetchResult(canon, 404, b"", True, False)
        return FetchResult(canon, 200, cached, True, False)

    # --- robots check ---
    if not robots_allows(canon, client):
        _cache_sentinel(key, kind, _DISALLOWED_SENTINEL)
        return FetchResult(canon, 0, b"", False, True)

    # --- real fetch ---
    delay = crawl_delay_for(canon, client)
    _throttle(parsed.netloc, delay)

    increment_request_count(canon)
    try:
        r = client.get(canon, timeout=20, follow_redirects=True)
    except Exception as exc:
        return FetchResult(canon, -1, str(exc).encode(), False, False)

    if r.status_code == 404:
        _cache_sentinel(key, kind, _NOT_FOUND_SENTINEL)
        return FetchResult(canon, 404, b"", False, False)

    body = r.content
    if r.status_code == 200:
        _write_cache(key, kind, body)

    return FetchResult(canon, r.status_code, body, False, False)


# ---------------------------------------------------------------------------
# Feed discovery (article sources)
# ---------------------------------------------------------------------------


def _extract_feed_links_from_html(html: str, base_url: str) -> list[str]:
    feeds: list[str] = []
    for tag_match in re.finditer(r"<link\s+([^>]+)>", html, re.IGNORECASE):
        attrs_str = tag_match.group(1)
        attrs = dict(re.findall(r'(\w+)=["\']([^"\']*)["\']', attrs_str, re.IGNORECASE))
        rel = attrs.get("rel", "").lower().split()
        if "alternate" in rel:
            mime = attrs.get("type", "").lower()
            if mime in ("application/rss+xml", "application/atom+xml", "application/xml", "text/xml"):
                href = attrs.get("href")
                if href:
                    feeds.append(canonicalize_url(urllib.parse.urljoin(base_url, href)))
    return feeds


def discover_feed(site_url: str, client: httpx.Client) -> str | None:
    """Return the RSS/Atom feed URL for *site_url*, or None.

    Strategy:
    1. Check cache for a previously discovered feed URL.
    2. Fetch the site index and scan <link rel="alternate"> tags.
    3. Try common feed paths (/feed, /rss, /atom.xml, etc.).
    """
    canon = canonicalize_url(site_url)
    parsed = urllib.parse.urlparse(canon)
    discovery_key = "feed_discovery_" + url_id(canon)
    cached_meta = _read_cache(discovery_key, "meta")
    if cached_meta is not None:
        val = cached_meta.decode()
        return None if val == "none" else val

    result = _try_discover_feed(canon, parsed, client)
    _write_cache(discovery_key, "meta", (result or "none").encode())
    return result


def _try_discover_feed(canon: str, parsed: urllib.parse.ParseResult, client: httpx.Client) -> str | None:
    fr = fetch(canon, client, kind="pages")
    if fr.status == 200:
        html = fr.body.decode(errors="replace")
        discovered = _extract_feed_links_from_html(html, canon)
        if discovered:
            return discovered[0]

    base = f"{parsed.scheme}://{parsed.netloc}"
    site_path = parsed.path.rstrip("/")
    candidates = []
    if site_path:
        for p in ["/feed.xml", "/feed", "/rss.xml", "/rss", "/atom.xml", "/index.xml"]:
            candidates.append(base + site_path + p)
    for p in [
        "/feed",
        "/feed.xml",
        "/rss",
        "/rss.xml",
        "/atom.xml",
        "/index.xml",
        "/blog/feed.xml",
        "/blog/rss.xml",
        "/blog/atom.xml",
        "/blog/index.xml",
    ]:
        candidates.append(base + p)

    for candidate in dict.fromkeys(candidates):
        fr2 = fetch(candidate, client, kind="feeds")
        if fr2.status == 200 and fr2.body:
            body_start = fr2.body[:200].lower()
            if b"<rss" in body_start or b"<feed" in body_start or b"<?xml" in body_start:
                return canonicalize_url(candidate)

    return None


# ---------------------------------------------------------------------------
# Sitemap discovery (docs sources)
# ---------------------------------------------------------------------------


def discover_sitemap_urls(
    site_url: str,
    include_prefixes: list[str],
    client: httpx.Client,
) -> list[str]:
    """Return URLs from the sitemap filtered by *include_prefixes*.

    Strategy:
    1. Parse robots.txt for a Sitemap: directive.
    2. Try /sitemap.xml.
    3. Fallback: scrape links from the index page at depth 1.
    """
    canon = canonicalize_url(site_url)
    parsed = urllib.parse.urlparse(canon)
    prefix_hash = sha1("".join(include_prefixes))[:16]
    cache_key = f"sitemap_urls_{url_id(canon)}_{prefix_hash}"
    cached = _read_cache(cache_key, "meta")
    if cached is not None:
        return json.loads(cached.decode())

    urls = _try_discover_sitemap(canon, parsed, include_prefixes, client)
    _write_cache(cache_key, "meta", json.dumps(urls).encode())
    return urls


def _try_discover_sitemap(
    canon: str,
    parsed: urllib.parse.ParseResult,
    include_prefixes: list[str],
    client: httpx.Client,
) -> list[str]:
    base = f"{parsed.scheme}://{parsed.netloc}"

    rp = _get_robots(parsed.netloc, parsed.scheme, client)
    sitemap_urls_to_try: list[str] = list(rp.site_maps() or [])
    if not sitemap_urls_to_try:
        robots_url = f"{base}/robots.txt"
        cache_key = url_id(robots_url)
        cached_robots = _read_cache(cache_key, "robots")
        if cached_robots:
            for line in cached_robots.decode(errors="replace").splitlines():
                if line.lower().startswith("sitemap:"):
                    sitemap_urls_to_try.append(line.split(":", 1)[1].strip())

    sitemap_urls_to_try.append(f"{base}/sitemap.xml")

    all_page_urls: list[str] = []
    for sm_url in dict.fromkeys(sitemap_urls_to_try):
        sm_fr = fetch(sm_url, client, kind="sitemaps")
        if sm_fr.status == 200 and sm_fr.body:
            if b"<sitemapindex" in sm_fr.body[:300].lower():
                sub_locs = re.findall(r"<loc>([^<]+)</loc>", sm_fr.body.decode(errors="replace"), re.IGNORECASE)
                for sub_url in sub_locs:
                    sub_fr = fetch(sub_url.strip(), client, kind="sitemaps")
                    if sub_fr.status == 200 and sub_fr.body:
                        all_page_urls.extend(_parse_sitemap_xml(sub_fr.body, base, include_prefixes))
            else:
                all_page_urls.extend(_parse_sitemap_xml(sm_fr.body, base, include_prefixes))
        if all_page_urls:
            break

    if all_page_urls:
        return list(dict.fromkeys(all_page_urls))  # dedup, preserve order

    # Depth-1 link fallback
    return _depth1_links(canon, base, include_prefixes, client)


def _parse_sitemap_xml(body: bytes, base: str, prefixes: list[str]) -> list[str]:
    """Extract <loc> URLs from a sitemap XML that match *prefixes*."""
    loc_re = re.compile(r"<loc>([^<]+)</loc>", re.IGNORECASE)
    results = []
    for m in loc_re.finditer(body.decode(errors="replace")):
        url = m.group(1).strip()
        if _matches_prefix(url, base, prefixes):
            results.append(canonicalize_url(url))
    return results


def _depth1_links(index_url: str, base: str, prefixes: list[str], client: httpx.Client) -> list[str]:
    parsed = urllib.parse.urlparse(index_url)
    path = parsed.path
    if not path.endswith("/") and not re.search(r"\.[a-zA-Z0-9]+$", path):
        path += "/"
    base_for_join = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))

    fr = fetch(index_url, client, kind="pages")
    if fr.status != 200:
        return []
    href_re = re.compile(r'href=["\']([^"\'#?]+)["\']', re.IGNORECASE)
    results = []
    for m in href_re.finditer(fr.body.decode(errors="replace")):
        url = urllib.parse.urljoin(base_for_join, m.group(1))
        if _matches_prefix(url, base, prefixes):
            results.append(canonicalize_url(url))

    # Follow links from section index pages matching prefixes (e.g. tutorial/index.html)
    section_candidates = list(results)
    for p in prefixes:
        section_candidates.append(canonicalize_url(urllib.parse.urljoin(base_for_join, p.lstrip("/"))))

    for sec_url in dict.fromkeys(section_candidates):
        s_fr = fetch(sec_url, client, kind="pages")
        if s_fr.status == 200:
            s_parsed = urllib.parse.urlparse(sec_url)
            s_path = s_parsed.path
            if not s_path.endswith("/") and not re.search(r"\.[a-zA-Z0-9]+$", s_path):
                s_path += "/"
            s_base = urllib.parse.urlunparse((s_parsed.scheme, s_parsed.netloc, s_path, "", "", ""))
            for sm in href_re.finditer(s_fr.body.decode(errors="replace")):
                child_url = urllib.parse.urljoin(s_base, sm.group(1))
                if _matches_prefix(child_url, base, prefixes):
                    results.append(canonicalize_url(child_url))

    return list(dict.fromkeys(results))


def _matches_prefix(url: str, base: str, prefixes: list[str]) -> bool:
    if not url.startswith(base):
        return False
    path = url[len(base):]
    if not prefixes:
        return True
    norm_path = path if path.endswith("/") else path + "/"
    return any(norm_path.startswith(p if p.endswith("/") else p + "/") for p in prefixes)


# ---------------------------------------------------------------------------
# Build the shared httpx client
# ---------------------------------------------------------------------------


def make_client() -> httpx.Client:
    """Return a configured synchronous httpx.Client."""
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=20,
    )

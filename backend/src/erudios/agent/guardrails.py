# backend/src/erudios/agent/guardrails.py
"""Guardrails for agent tools.

All agent‑tool functions must call the appropriate guardrail before performing any I/O.
The guards raise specific exceptions that the agent loop can catch and record in the JSONL trace.
"""

import ipaddress
import socket
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Configuration (could be externalised later)
# ---------------------------------------------------------------------------
ALLOWED_DOMAINS: set[str] = {
    "example.com",
    "wikipedia.org",
    "arxiv.org",
    # Add other domains that are safe for the MVP.
}
MAX_TOKENS_PER_RUN = 10_000  # Rough upper bound for token usage per loop.
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap.
DOWNLOAD_TIMEOUT = 5  # seconds
MIN_WORDS = 200

# ---------------------------------------------------------------------------
# Exceptions used throughout the agent code
# ---------------------------------------------------------------------------
class GuardrailError(RuntimeError):
    """Base class for all guard‑rail violations."""

class URLPolicyError(GuardrailError):
    pass

class BudgetExceededError(GuardrailError):
    pass

class ContentTooLargeError(GuardrailError):
    pass

class ContentTooSmallError(GuardrailError):
    pass

class ContentTypeError(GuardrailError):
    pass

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _resolve_ip(hostname: str) -> str:
    """Resolve a hostname to its first IPv4 address.

    Raises:
        URLPolicyError: if resolution fails or returns a private IP.
    """
    try:
        infos = socket.getaddrinfo(hostname, None, family=socket.AF_INET)
        ip = infos[0][4][0]
        return ip
    except Exception as exc:
        raise URLPolicyError(f"Failed to resolve host {hostname!r}: {exc}")

def _is_private_ip(ip: str) -> bool:
    """Return True if *ip* is private, loopback, or link‑local."""
    try:
        addr = ipaddress.ip_address(ip)
        return addr.is_private or addr.is_loopback or addr.is_link_local
    except ValueError:
        return True  # treat malformed IPs as private for safety

def validate_url(url: str, *, allow_all_domains: bool = False) -> None:
    """Validate a URL against the policy.

    Checks performed:
    - Scheme must be ``http`` or ``https``.
    - Hostname resolves to a non‑private IP.
    - Domain is in ``ALLOWED_DOMAINS`` unless ``allow_all_domains`` is True.
    - For each redirect (handled by ``httpx``) the same checks are re‑applied.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise URLPolicyError(f"Unsupported scheme {parsed.scheme!r} in URL {url!r}")

    hostname = parsed.hostname
    if not hostname:
        raise URLPolicyError(f"Missing hostname in URL {url!r}")

    # Domain whitelist check (simple suffix match)
    if not allow_all_domains:
        if not any(hostname.endswith(domain) for domain in ALLOWED_DOMAINS):
            raise URLPolicyError(f"Domain {hostname!r} not in allowed list")

    ip = _resolve_ip(hostname)
    if _is_private_ip(ip):
        raise URLPolicyError(f"Resolved IP {ip} for {hostname!r} is private/loopback")

# ---------------------------------------------------------------------------
# Budget handling (simple global counter for the current run)
# ---------------------------------------------------------------------------
_current_token_usage = 0

def reset_budget() -> None:
    global _current_token_usage
    _current_token_usage = 0

def enforce_budget(additional_tokens: int) -> None:
    """Enforce the per‑run token budget.

    ``additional_tokens`` is an estimate of tokens consumed by a tool call.
    The function updates the global counter and raises ``BudgetExceededError``
    if the limit would be exceeded.
    """
    global _current_token_usage
    if _current_token_usage + additional_tokens > MAX_TOKENS_PER_RUN:
        raise BudgetExceededError(
            f"Token budget exceeded: {_current_token_usage}+{additional_tokens} > {MAX_TOKENS_PER_RUN}"
        )
    _current_token_usage += additional_tokens

# ---------------------------------------------------------------------------
# Content‑type and size guards (used by ``fetch_and_ingest``)
# ---------------------------------------------------------------------------
def check_content_type(resp) -> None:
    ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if ct not in {"text/html", "text/plain"}:
        raise ContentTypeError(f"Disallowed content‑type {ct!r}")

def enforce_size_cap(stream) -> bytes:
    """Read up to ``MAX_DOWNLOAD_BYTES`` from *stream*.

    Returns the accumulated bytes. Raises ``ContentTooLargeError`` if the cap is
    exceeded.
    """
    data = bytearray()
    for chunk in stream.iter_bytes(chunk_size=8192):
        data.extend(chunk)
        if len(data) > MAX_DOWNLOAD_BYTES:
            raise ContentTooLargeError(
                f"Download exceeded {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB limit"
            )
    return bytes(data)

def enforce_minimum_words(text: str) -> None:
    word_count = len(text.split())
    if word_count < MIN_WORDS:
        raise ContentTooSmallError(
            f"Extracted text contains only {word_count} words (< {MIN_WORDS})"
        )

# ---------------------------------------------------------------------------
# Helper for token estimation (very rough – length of JSON representation)
# ---------------------------------------------------------------------------
def estimate_tokens(obj) -> int:
    """Return a naive token estimate based on string length.

    This is sufficient for the MVP budget guard; a more precise model can be
    swapped in later.
    """
    import json
    return len(json.dumps(obj)) // 4  # approx 4 chars per token


"""
erudios/llm/client.py

LLM client abstraction for mini-erudios.

Provides:
  - LLMClient: Protocol defining the interface all clients must satisfy.
  - OpenAIClient: Real client using an OpenAI-compatible REST API (httpx, no SDK).
  - FakeLLM: Deterministic fake for tests.

Environment variables consumed by OpenAIClient:
  LLM_API_KEY     – required (falls back to GROQ_API_KEY if unset)
  LLM_BASE_URL    – defaults to "https://api.groq.com/openai" for Groq keys, else "https://api.openai.com"
  LLM_MODEL       – defaults to "qwen/qwen3.8-27b"
  LLM_COST_INPUT  – cost per 1k input tokens in USD  (default 0.00059)
  LLM_COST_OUTPUT – cost per 1k output tokens in USD (default 0.00079)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


def load_dotenv(path: Path | None = None) -> None:
    """Populate os.environ from a .env file if keys are not already set."""
    if path is None:
        path = Path(__file__).resolve().parents[4] / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = val


load_dotenv()

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    """Minimal interface every LLM back-end must satisfy."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Send *messages* to the model and return the reply text."""
        ...

    def token_count(self, text: str) -> int:
        """Return a rough estimate of the number of tokens in *text*."""
        ...


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------


DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _is_groq_config(api_key: str, base_url: str | None = None) -> bool:
    """Return True when the credentials or endpoint target Groq."""
    if api_key.startswith("gsk_"):
        return True
    return bool(base_url and "api.groq.com" in base_url.lower())


def _resolve_base_url(api_key: str, explicit_url: str | None = None) -> str:
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    if _is_groq_config(api_key):
        return DEFAULT_GROQ_BASE_URL
    return "https://api.openai.com"


def _resolve_model(api_key: str, base_url: str, explicit_model: str | None = None) -> str:
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    if _is_groq_config(api_key, base_url):
        return DEFAULT_GROQ_MODEL
    return DEFAULT_GROQ_MODEL


@dataclass
class Usage:
    """Cumulative usage statistics for an OpenAIClient session."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_per_1k_input: float = field(default_factory=lambda: float(os.getenv("LLM_COST_INPUT", "0.00059")))
    cost_per_1k_output: float = field(default_factory=lambda: float(os.getenv("LLM_COST_OUTPUT", "0.00079")))

    @property
    def estimated_cost_usd(self) -> float:
        """Estimated cost in USD based on cumulative token usage."""
        return (
            self.input_tokens / 1000 * self.cost_per_1k_input
            + self.output_tokens / 1000 * self.cost_per_1k_output
        )


# ---------------------------------------------------------------------------
# Real client
# ---------------------------------------------------------------------------


class OpenAIClient:
    """
    OpenAI-compatible REST client using plain httpx.

    Reads configuration from environment variables:
      LLM_API_KEY     (required; falls back to GROQ_API_KEY if unset)
      LLM_BASE_URL    (default: https://api.groq.com/openai for Groq keys, else https://api.openai.com)
      LLM_MODEL       (default: qwen/qwen3.8-27b)
    """

    def __init__(self) -> None:
        import httpx  # local import so the module can be imported without httpx in stubs

        api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or ""
        if not api_key:
            raise KeyError("LLM_API_KEY")
        base_url = _resolve_base_url(api_key, os.getenv("LLM_BASE_URL"))
        self._model = _resolve_model(api_key, base_url, os.getenv("LLM_MODEL"))
        self._endpoint = f"{base_url}/v1/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._http = httpx.Client(timeout=60.0)
        self.usage = Usage()

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Call the chat-completions endpoint and return the reply text.

        Automatically retries on 429 (rate limit) and 503 (transient server error)
        with exponential backoff: 5s, 10s, 20s.
        """
        import time  # local import keeps module importable in test environments


        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        backoff = 5.0
        max_wait = float(os.getenv("LLM_RETRY_MAX_WAIT", "60.0"))
        for attempt in range(4):  # up to 3 retries (attempts 0-3)
            response = self._http.post(self._endpoint, headers=self._headers, json=payload)
            if response.status_code in (429, 503) and attempt < 3:
                retry_after_hdr = response.headers.get("Retry-After")
                if retry_after_hdr:
                    try:
                        wait = float(retry_after_hdr)
                    except ValueError:
                        wait = backoff * (2**attempt)
                else:
                    wait = backoff * (2**attempt)

                wait = min(max(wait, 1.0), max_wait)
                logger.warning(
                    "HTTP %s from LLM API (attempt %d/4); retrying in %.0fs",
                    response.status_code,
                    attempt + 1,
                    wait,
                )
                time.sleep(wait)
                continue
            response.raise_for_status()
            break

        data = response.json()

        # Track usage
        usage_data = data.get("usage", {})
        self.usage.input_tokens += usage_data.get("prompt_tokens", 0)
        self.usage.output_tokens += usage_data.get("completion_tokens", 0)

        return str(data["choices"][0]["message"]["content"])

    def token_count(self, text: str) -> int:
        """Rough token estimate: ~4 characters per token (GPT-family heuristic)."""
        return max(1, len(text) // 4)

    def __del__(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Fake client for tests
# ---------------------------------------------------------------------------


class FakeLLM:
    """
    Deterministic fake LLM for tests.

    Returns pre-configured responses in order.  After all responses are
    consumed, raises ``StopIteration``.  Tracks every call in ``calls``.
    """

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._index = 0
        self._calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Return the next pre-configured response and record the call."""
        self._calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self._index >= len(self._responses):
            raise StopIteration("FakeLLM: no more responses configured")
        response = self._responses[self._index]
        self._index += 1
        return response

    def token_count(self, text: str) -> int:
        """Rough token estimate matching OpenAIClient: ~4 chars/token."""
        return max(1, len(text) // 4)

    @property
    def calls(self) -> list[dict[str, Any]]:
        """List of recorded calls: each is {messages, temperature, max_tokens}."""
        return list(self._calls)


# ---------------------------------------------------------------------------
# Fallback client
# ---------------------------------------------------------------------------


class FallbackClient:
    """
    Wraps a *primary* and a *fallback* LLMClient.

    On any exception from the primary (HTTP errors, timeouts, etc.), the call
    is transparently retried on the fallback.  If both fail, the fallback
    exception is re-raised.

    Usage is accumulated separately on each underlying client.
    """

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self.primary = primary
        self.fallback = fallback
        self._used_fallback_count = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Try primary; on any exception retry on fallback."""
        try:
            return self.primary.complete(messages, temperature=temperature, max_tokens=max_tokens)
        except Exception as primary_exc:
            logger.warning(
                "Primary LLM failed (%s: %s); falling back to secondary.",
                type(primary_exc).__name__,
                primary_exc,
            )
            self._used_fallback_count += 1
            return self.fallback.complete(messages, temperature=temperature, max_tokens=max_tokens)

    def token_count(self, text: str) -> int:
        """Delegate to primary."""
        return self.primary.token_count(text)

    @property
    def fallback_count(self) -> int:
        """Number of calls that fell back to the secondary client."""
        return self._used_fallback_count


# ---------------------------------------------------------------------------
# Round-robin client (multiple API keys)
# ---------------------------------------------------------------------------


class RoundRobinClient:
    """
    Rotates LLM calls across multiple ``OpenAIClient`` instances in
    round-robin order.

    Useful when several API keys share the same endpoint and rate-limit
    budget is per-key: distributing calls across N keys multiplies the
    effective request quota by N.

    ``usage`` aggregates token counts and cost across all underlying clients.
    """

    def __init__(self, clients: list[OpenAIClient]) -> None:
        if not clients:
            raise ValueError("RoundRobinClient requires at least one client.")
        self._clients = clients
        self._index = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Send *messages* to the next client in rotation and return the reply.

        On any exception from a client (e.g. 429 rate-limit after its own
        retry budget is exhausted), the call is immediately retried on the
        next client in the ring.  Only when every client has failed does this
        method re-raise the last exception.
        """
        n = len(self._clients)
        start = self._index % n
        last_exc: Exception | None = None
        for attempt in range(n):
            idx = (start + attempt) % n
            try:
                result = self._clients[idx].complete(
                    messages, temperature=temperature, max_tokens=max_tokens
                )
                # Advance index so the *next* call begins one slot later
                self._index = (idx + 1) % n
                return result
            except Exception as exc:
                logger.warning(
                    "RoundRobinClient: client[%d] failed (%s), trying next key.",
                    idx,
                    exc,
                )
                last_exc = exc
        # All clients exhausted
        raise RuntimeError(
            f"All {n} LLM clients failed. Last error: {last_exc}"
        ) from last_exc

    def token_count(self, text: str) -> int:
        """Delegate to the first client."""
        return self._clients[0].token_count(text)

    @property
    def usage(self) -> Usage:
        """Aggregate usage across all underlying clients."""
        combined = Usage()
        for c in self._clients:
            combined.input_tokens += c.usage.input_tokens
            combined.output_tokens += c.usage.output_tokens
            combined.estimated_cost_usd += c.usage.estimated_cost_usd
        return combined


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def make_client() -> LLMClient:
    """
    Build the appropriate client from environment variables.

    Round-robin primary (LLM_API_KEY, LLM_API_KEY_2, …):
        When LLM_API_KEY_2 (and optionally LLM_API_KEY_3, _4, …) are set,
        all primary keys share the same LLM_BASE_URL / LLM_MODEL and are
        wrapped in a RoundRobinClient so each call uses the next key in
        rotation — effectively multiplying the per-key rate-limit quota.

    Fallback (LLM_FALLBACK_API_KEY + LLM_FALLBACK_BASE_URL + LLM_FALLBACK_MODEL):
        When configured, any exception from the primary/round-robin client
        is transparently retried on the fallback via FallbackClient.
    """
    # Collect all primary keys: LLM_API_KEY (or GROQ_API_KEY), LLM_API_KEY_2, LLM_API_KEY_3, …
    primary_keys: list[str] = []
    key1 = os.getenv("LLM_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
    if key1:
        primary_keys.append(key1)
    n = 2
    while True:
        k = os.getenv(f"LLM_API_KEY_{n}", "")
        if not k:
            break
        primary_keys.append(k)
        n += 1

    if not primary_keys:
        raise RuntimeError("LLM_API_KEY is not set.")

    base_url = _resolve_base_url(primary_keys[0], os.getenv("LLM_BASE_URL"))
    model = _resolve_model(primary_keys[0], base_url, os.getenv("LLM_MODEL"))

    if len(primary_keys) == 1:
        primary: LLMClient = OpenAIClient()
    else:
        # Build one OpenAIClient per key, all pointing at the same endpoint/model
        orig_key = os.environ.get("LLM_API_KEY")
        clients: list[OpenAIClient] = []
        try:
            for k in primary_keys:
                os.environ["LLM_API_KEY"] = k
                clients.append(OpenAIClient())
        finally:
            if orig_key is not None:
                os.environ["LLM_API_KEY"] = orig_key
            elif "LLM_API_KEY" in os.environ:
                del os.environ["LLM_API_KEY"]
        primary = RoundRobinClient(clients)
        logger.info(
            "LLM: round-robin across %d keys @ %s model=%s",
            len(primary_keys),
            base_url,
            model,
        )

    fallback_key = os.getenv("LLM_FALLBACK_API_KEY", "")
    if not fallback_key:
        return primary

    # Build fallback client
    orig_key = os.environ.get("LLM_API_KEY")
    orig_url = os.environ.get("LLM_BASE_URL")
    orig_model = os.environ.get("LLM_MODEL")

    try:
        os.environ["LLM_API_KEY"] = fallback_key
        fallback_url = _resolve_base_url(fallback_key, os.getenv("LLM_FALLBACK_BASE_URL"))
        fallback_model = _resolve_model(fallback_key, fallback_url, os.getenv("LLM_FALLBACK_MODEL"))
        os.environ["LLM_BASE_URL"] = fallback_url
        os.environ["LLM_MODEL"] = fallback_model
        fallback = OpenAIClient()
    finally:
        if orig_key is not None:
            os.environ["LLM_API_KEY"] = orig_key
        if orig_url is not None:
            os.environ["LLM_BASE_URL"] = orig_url
        elif "LLM_BASE_URL" in os.environ:
            del os.environ["LLM_BASE_URL"]
        if orig_model is not None:
            os.environ["LLM_MODEL"] = orig_model
        elif "LLM_MODEL" in os.environ:
            del os.environ["LLM_MODEL"]

    return FallbackClient(primary, fallback)

"""
erudios/llm/client.py

LLM client abstraction for mini-erudios.

Provides:
  - LLMClient: Protocol defining the interface all clients must satisfy.
  - OpenAIClient: Real client using an OpenAI-compatible REST API (httpx, no SDK).
  - FakeLLM: Deterministic fake for tests.

Environment variables consumed by OpenAIClient:
  LLM_API_KEY     – required
  LLM_BASE_URL    – defaults to "https://api.openai.com"
  LLM_MODEL       – defaults to "gpt-4o-mini"
  LLM_COST_INPUT  – cost per 1k input tokens in USD  (default 0.002)
  LLM_COST_OUTPUT – cost per 1k output tokens in USD (default 0.008)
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


@dataclass
class Usage:
    """Cumulative usage statistics for an OpenAIClient session."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_per_1k_input: float = field(default_factory=lambda: float(os.getenv("LLM_COST_INPUT", "0.002")))
    cost_per_1k_output: float = field(default_factory=lambda: float(os.getenv("LLM_COST_OUTPUT", "0.008")))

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
    OpenAI-compatible REST client using plain httpx (no openai SDK).

    Reads configuration from environment variables:
      LLM_API_KEY     (required)
      LLM_BASE_URL    (default: https://api.openai.com)
      LLM_MODEL       (default: gpt-4o-mini)
      LLM_COST_INPUT  (default: 0.002  USD / 1k input tokens)
      LLM_COST_OUTPUT (default: 0.008  USD / 1k output tokens)
    """

    def __init__(self) -> None:
        import httpx  # local import so the module can be imported without httpx in stubs

        api_key = os.environ["LLM_API_KEY"]
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com").rstrip("/")
        self._model = os.getenv("LLM_MODEL", "gpt-4o-mini")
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
# Convenience factory
# ---------------------------------------------------------------------------


def make_client() -> LLMClient:
    """
    Build the appropriate client from environment variables.

    Primary:  LLM_API_KEY  + LLM_BASE_URL  + LLM_MODEL
    Fallback: LLM_FALLBACK_API_KEY + LLM_FALLBACK_BASE_URL + LLM_FALLBACK_MODEL
              (only created when LLM_FALLBACK_API_KEY is set)

    Returns a FallbackClient when both are configured, else just an OpenAIClient.
    """
    primary = OpenAIClient()

    fallback_key = os.getenv("LLM_FALLBACK_API_KEY", "")
    if not fallback_key:
        return primary

    # Temporarily swap env vars so OpenAIClient picks up fallback config
    orig_key = os.environ.get("LLM_API_KEY")
    orig_url = os.environ.get("LLM_BASE_URL")
    orig_model = os.environ.get("LLM_MODEL")

    try:
        os.environ["LLM_API_KEY"] = fallback_key
        fallback_url = os.getenv("LLM_FALLBACK_BASE_URL", "https://api.openai.com")
        fallback_model = os.getenv("LLM_FALLBACK_MODEL", "gpt-4o-mini")
        os.environ["LLM_BASE_URL"] = fallback_url
        os.environ["LLM_MODEL"] = fallback_model
        fallback = OpenAIClient()
    finally:
        # Restore original values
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

    logger.info(
        "LLM: primary=%s @ %s | fallback=%s @ %s",
        primary._model,
        primary._endpoint,
        fallback._model,
        fallback._endpoint,
    )
    return FallbackClient(primary, fallback)

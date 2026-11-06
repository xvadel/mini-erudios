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

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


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
        """Call the chat-completions endpoint and return the reply text."""
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = self._http.post(self._endpoint, headers=self._headers, json=payload)
        response.raise_for_status()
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

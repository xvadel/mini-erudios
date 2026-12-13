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
        response_format: dict[str, Any] | None = None,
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
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


class OllamaError(RuntimeError):
    """Actionable error raised when local Ollama inference fails."""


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

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        import httpx  # local import so the module can be imported without httpx in stubs

        resolved_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or ""
        if not resolved_key:
            raise KeyError("LLM_API_KEY")
        resolved_url = _resolve_base_url(resolved_key, base_url or os.getenv("LLM_BASE_URL"))
        self._model = _resolve_model(resolved_key, resolved_url, model or os.getenv("LLM_MODEL"))
        self._endpoint = f"{resolved_url}/v1/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {resolved_key}",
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
        response_format: dict[str, Any] | None = None,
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
        if response_format is not None:
            # Downgrade json_schema to json_object for broad OpenAI-compatible cloud support
            rf_type = str(response_format.get("type", "")).lower()
            payload["response_format"] = (
                {"type": "json_object"} if rf_type == "json_schema" else response_format
            )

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
# Local Ollama client
# ---------------------------------------------------------------------------


class OllamaClient:
    """
    Local Ollama client speaking POST <OLLAMA_BASE_URL>/api/chat via plain httpx.

    Reads configuration from environment variables:
      OLLAMA_BASE_URL (default: http://localhost:11434)
      OLLAMA_MODEL    (default: llama3.2:3b)
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        http_client: Any = None,
    ) -> None:
        import httpx  # local import so module stays lightweight

        resolved_url = (
            (base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL)
            .strip()
            .rstrip("/")
        )
        resolved_model = (
            (model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
        )
        self._base_url = resolved_url
        self._model = resolved_model
        self._endpoint = f"{resolved_url}/api/chat"
        self._timeout = timeout
        self._owns_http = http_client is None
        self._http = http_client if http_client is not None else httpx.Client(timeout=timeout)
        self.usage = Usage(cost_per_1k_input=0.0, cost_per_1k_output=0.0)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send chat messages to Ollama /api/chat and return plain assistant text."""
        import time

        import httpx

        clean_messages = [
            {
                "role": str(m.get("role", "user")),
                "content": str(m.get("content", "")),
            }
            for m in messages
        ]
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": clean_messages,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        }
        if response_format is not None:
            rf_type = str(response_format.get("type", "")).lower()
            if rf_type == "json_schema" and isinstance(response_format.get("json_schema"), dict):
                schema = response_format["json_schema"].get("schema")
                payload["format"] = schema if isinstance(schema, dict) else "json"
            elif rf_type == "json_object" or response_format:
                payload["format"] = "json"

        last_exc: Exception | None = None
        resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                resp = self._http.post(self._endpoint, json=payload)
            except httpx.ConnectError as exc:
                raise OllamaError(
                    f"Cannot connect to Ollama at {self._base_url}. "
                    "Ensure Ollama is running ('ollama serve') and OLLAMA_BASE_URL is correct."
                ) from exc
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise OllamaError(
                    f"Ollama request timed out after {self._timeout:.0f}s for model '{self._model}'."
                ) from exc
            except httpx.HTTPError as exc:
                raise OllamaError(f"Ollama HTTP transport error: {exc}") from exc

            if resp.status_code == 503 and attempt == 0:
                time.sleep(0.5)
                continue
            if (
                resp.status_code == 400
                and attempt == 0
                and isinstance(payload.get("format"), dict)
            ):
                # Some Ollama models/versions reject complex JSON schemas -> fall back to JSON mode
                payload["format"] = "json"
                continue
            break

        if resp is None:
            raise OllamaError(f"Ollama request failed: {last_exc}")

        if resp.status_code == 404:
            raise OllamaError(
                f"Ollama model '{self._model}' not found (HTTP 404). "
                f"Pull it first with: ollama pull {self._model}"
            )
        if resp.status_code >= 400:
            err_detail = ""
            try:
                err_detail = str(resp.json().get("error") or "")
            except Exception:
                err_detail = resp.text[:200]
            if "not found" in err_detail.lower():
                raise OllamaError(
                    f"Ollama model '{self._model}' not found. "
                    f"Pull it first with: ollama pull {self._model}"
                )
            raise OllamaError(f"Ollama returned HTTP {resp.status_code}: {err_detail or 'unknown error'}")

        try:
            data = resp.json()
        except Exception as exc:
            raise OllamaError(f"Ollama returned malformed JSON response: {exc}") from exc

        if not isinstance(data, dict):
            raise OllamaError("Ollama returned unexpected non-object JSON payload.")
        if data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise OllamaError(
                    f"Ollama model '{self._model}' not found. "
                    f"Pull it first with: ollama pull {self._model}"
                )
            raise OllamaError(f"Ollama error: {err_msg}")

        msg = data.get("message")
        if not isinstance(msg, dict) or "content" not in msg:
            raise OllamaError("Ollama response missing 'message.content'.")

        content = str(msg["content"] or "").strip()
        if not content:
            raise OllamaError(f"Ollama model '{self._model}' returned an empty response.")

        self.usage.input_tokens += int(data.get("prompt_eval_count") or 0)
        self.usage.output_tokens += int(data.get("eval_count") or 0)
        return content

    def token_count(self, text: str) -> int:
        """Approximate local token count (~4 characters/token heuristic; not exact)."""
        return max(1, len(text) // 4)

    def __del__(self) -> None:
        if getattr(self, "_owns_http", False):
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
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Return the next pre-configured response and record the call."""
        record: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            record["response_format"] = response_format
        self._calls.append(record)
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
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Try primary; on any exception retry on fallback."""
        try:
            return self.primary.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except Exception as primary_exc:
            logger.warning(
                "Primary LLM failed (%s: %s); falling back to secondary.",
                type(primary_exc).__name__,
                primary_exc,
            )
            self._used_fallback_count += 1
            return self.fallback.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )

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
        response_format: dict[str, Any] | None = None,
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
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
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


def structured_response_format(model_cls: Any, name: str) -> dict[str, Any]:
    """Build a standard json_schema response_format dict from a Pydantic model."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": model_cls.model_json_schema(),
        },
    }


def _resolve_provider() -> str:
    """Resolve active LLM provider ('ollama' or 'cloud') without silent paid fallback."""
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit in {"ollama", "local"}:
        return "ollama"
    if explicit in {"cloud", "openai", "groq"}:
        return "cloud"
    if os.getenv("LLM_API_KEY", "").strip() or os.getenv("GROQ_API_KEY", "").strip():
        return "cloud"
    return "ollama"


def make_client() -> LLMClient:
    """
    Build the appropriate client from environment variables.

    When LLM_PROVIDER=ollama (or when no cloud API key is configured), returns a
    local OllamaClient targeting OLLAMA_BASE_URL and OLLAMA_MODEL without silently
    falling back to paid cloud providers.

    Otherwise builds the cloud OpenAIClient / RoundRobinClient / FallbackClient.
    """
    if _resolve_provider() == "ollama":
        return OllamaClient()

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


def get_analysis_model_name() -> str:
    """Return the configured model name for document analysis (never leaks secrets)."""
    explicit = os.getenv("LLM_ANALYSIS_MODEL", "").strip()
    if explicit:
        return explicit
    if _resolve_provider() == "ollama":
        return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    fallback_key = os.getenv("LLM_FALLBACK_API_KEY", "").strip()
    fallback_model = os.getenv("LLM_FALLBACK_MODEL", "").strip()
    if fallback_key and fallback_model:
        return fallback_model
    return os.getenv("LLM_MODEL", "").strip() or DEFAULT_GROQ_MODEL


def make_analysis_client() -> LLMClient:
    """
    Build an LLM client dedicated to research document topic analysis.

    In local Ollama mode (LLM_PROVIDER=ollama or no cloud key), uses OllamaClient
    and never falls back to a paid cloud provider.
    """
    if _resolve_provider() == "ollama":
        explicit_model = os.getenv("LLM_ANALYSIS_MODEL", "").strip()
        return OllamaClient(model=explicit_model or None)

    analysis_model = get_analysis_model_name()
    explicit_key = os.getenv("LLM_ANALYSIS_API_KEY", "").strip()
    explicit_url = os.getenv("LLM_ANALYSIS_BASE_URL", "").strip()

    if explicit_key:
        return OpenAIClient(
            api_key=explicit_key,
            base_url=explicit_url or None,
            model=analysis_model,
        )

    is_gemini_model = analysis_model.lower().startswith("gemini")
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("LLM_FALLBACK_API_KEY", "").strip()
    if is_gemini_model and gemini_key:
        gemini_url = (
            explicit_url
            or os.getenv("LLM_FALLBACK_BASE_URL", "").strip()
            or "https://generativelanguage.googleapis.com/v1beta/openai"
        )
        return OpenAIClient(
            api_key=gemini_key,
            base_url=gemini_url,
            model=analysis_model,
        )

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

    base_url = explicit_url or _resolve_base_url(primary_keys[0], os.getenv("LLM_BASE_URL"))
    if len(primary_keys) == 1:
        return OpenAIClient(api_key=primary_keys[0], base_url=base_url, model=analysis_model)

    clients = [
        OpenAIClient(api_key=k, base_url=base_url, model=analysis_model)
        for k in primary_keys
    ]
    return RoundRobinClient(clients)

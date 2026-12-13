"""Mocked unit tests for OllamaClient and local-first provider routing (M8)."""

from __future__ import annotations

import json

import httpx
import pytest
from erudios.llm.client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    LLMClient,
    OllamaClient,
    OllamaError,
    OpenAIClient,
    make_analysis_client,
    make_client,
)


def test_ollama_client_completion_messages_options_and_json_mode() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": '{"ok": true}'},
                "done": True,
                "prompt_eval_count": 24,
                "eval_count": 9,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434/",
            model="llama3.2:3b",
            http_client=http,
        )
        assert isinstance(client, LLMClient)
        out = client.complete(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Return json"},
            ],
            temperature=0.25,
            max_tokens=300,
            response_format={"type": "json_object"},
        )

    assert out == '{"ok": true}'
    assert len(captured) == 1
    req = captured[0]
    assert req["model"] == "llama3.2:3b"
    assert req["stream"] is False
    assert [m["role"] for m in req["messages"]] == ["system", "user", "assistant", "user"]
    assert req["options"] == {"temperature": 0.25, "num_predict": 300}
    assert req["format"] == "json"
    assert client.usage.input_tokens == 24
    assert client.usage.output_tokens == 9
    assert client.usage.estimated_cost_usd == 0.0
    assert client.token_count("abcd" * 10) == 10


def test_ollama_client_handles_connection_timeout_404_malformed_and_empty() -> None:
    # Connection error -> actionable OllamaError
    def conn_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(conn_err)) as http:
        c = OllamaClient(http_client=http)
        with pytest.raises(OllamaError, match="Cannot connect to Ollama"):
            c.complete([{"role": "user", "content": "hi"}])

    # Timeout -> retries once then raises OllamaError
    timeout_calls = {"n": 0}

    def timeout_err(request: httpx.Request) -> httpx.Response:
        timeout_calls["n"] += 1
        raise httpx.ReadTimeout("Timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout_err)) as http:
        c = OllamaClient(timeout=5.0, http_client=http)
        with pytest.raises(OllamaError, match="timed out"):
            c.complete([{"role": "user", "content": "hi"}])
    assert timeout_calls["n"] == 2

    # Model not found (404)
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(404, json={"error": "model not found"}))  # noqa: ARG005
    ) as http:
        c = OllamaClient(model="llama3.2:3b", http_client=http)
        with pytest.raises(OllamaError, match="ollama pull llama3.2:3b"):
            c.complete([{"role": "user", "content": "hi"}])

    # Malformed JSON response
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="NOT-JSON"))  # noqa: ARG005
    ) as http:
        c = OllamaClient(http_client=http)
        with pytest.raises(OllamaError, match="malformed JSON"):
            c.complete([{"role": "user", "content": "hi"}])

    # Empty response content
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"message": {"role": "assistant", "content": "   "}})  # noqa: ARG005
        )
    ) as http:
        c = OllamaClient(http_client=http)
        with pytest.raises(OllamaError, match="empty response"):
            c.complete([{"role": "user", "content": "hi"}])


def test_make_client_local_mode_never_falls_back_to_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "LLM_API_KEY_2",
        "LLM_API_KEY_3",
        "GROQ_API_KEY",
        "LLM_FALLBACK_API_KEY",
        "LLM_ANALYSIS_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    # Even if cloud keys exist in env, LLM_PROVIDER=ollama stays strictly local (no FallbackClient!)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_API_KEY", "gsk_cloud_key_should_not_be_used")
    monkeypatch.setenv("LLM_FALLBACK_API_KEY", "cloud_fallback_should_not_be_used")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")

    chat_client = make_client()
    analysis_client = make_analysis_client()
    assert isinstance(chat_client, OllamaClient)
    assert isinstance(analysis_client, OllamaClient)
    assert chat_client._base_url == DEFAULT_OLLAMA_BASE_URL
    assert chat_client._model == DEFAULT_OLLAMA_MODEL

    # Switching to cloud mode uses OpenAIClient
    monkeypatch.setenv("LLM_PROVIDER", "cloud")
    cloud_client = make_client()
    assert not isinstance(cloud_client, OllamaClient)
    # Primary + fallback wraps in FallbackClient; single key without fallback is OpenAIClient
    monkeypatch.delenv("LLM_FALLBACK_API_KEY")
    assert isinstance(make_client(), OpenAIClient)

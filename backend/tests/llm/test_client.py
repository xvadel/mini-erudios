"""
tests/llm/test_client.py

Unit tests for erudios.llm.client — no network calls, FakeLLM only.
"""

from __future__ import annotations

import pytest
from erudios.llm.client import FakeLLM, LLMClient


def test_fake_llm_records_calls() -> None:
    """FakeLLM.calls should record every complete() invocation."""
    fake = FakeLLM(["hello", "world"])
    fake.complete([{"role": "user", "content": "hi"}], temperature=0.5)
    fake.complete([{"role": "user", "content": "bye"}], temperature=0.0, max_tokens=256)

    assert len(fake.calls) == 2
    assert fake.calls[0]["temperature"] == 0.5
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert fake.calls[1]["max_tokens"] == 256


def test_fake_llm_returns_responses_in_order() -> None:
    """FakeLLM should return responses in the order they were configured."""
    fake = FakeLLM(["first", "second", "third"])
    assert fake.complete([]) == "first"
    assert fake.complete([]) == "second"
    assert fake.complete([]) == "third"


def test_fake_llm_raises_when_exhausted() -> None:
    """FakeLLM should raise StopIteration when no more responses are available."""
    fake = FakeLLM(["only_one"])
    fake.complete([])
    with pytest.raises(StopIteration):
        fake.complete([])


def test_token_count_estimate() -> None:
    """token_count should return a positive integer proportional to text length."""
    fake = FakeLLM([])
    # 400 chars / 4 ≈ 100 tokens
    result = fake.token_count("a" * 400)
    assert result == 100
    # Minimum is 1 even for very short text
    assert fake.token_count("x") == 1


def test_fake_llm_satisfies_protocol() -> None:
    """FakeLLM should satisfy the LLMClient Protocol."""
    fake = FakeLLM([])
    assert isinstance(fake, LLMClient)


def test_fake_llm_calls_is_copy() -> None:
    """calls property should return a copy so internal state is not mutated by callers."""
    fake = FakeLLM(["a"])
    fake.complete([])
    calls = fake.calls
    calls.clear()
    assert len(fake.calls) == 1  # original list unchanged


def test_groq_key_defaults_to_groq_endpoint_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq API keys automatically resolve to Groq endpoint and qwen/qwen3.8-27b."""
    from erudios.llm.client import (
        DEFAULT_GROQ_BASE_URL,
        DEFAULT_GROQ_MODEL,
        OpenAIClient,
        make_client,
    )

    for var in (
        "LLM_API_KEY",
        "LLM_API_KEY_2",
        "LLM_API_KEY_3",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_FALLBACK_API_KEY",
        "GROQ_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_123")
    client = make_client()
    assert isinstance(client, OpenAIClient)
    assert client._model == DEFAULT_GROQ_MODEL == "qwen/qwen3.8-27b"
    assert client._endpoint == f"{DEFAULT_GROQ_BASE_URL}/v1/chat/completions"


def test_explicit_llm_model_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit LLM_MODEL and LLM_BASE_URL override Groq defaults cleanly."""
    from erudios.llm.client import OpenAIClient

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_key_123")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")

    client = OpenAIClient()
    assert client._model == "openai/gpt-oss-20b"
    assert client._endpoint == "https://api.groq.com/openai/v1/chat/completions"

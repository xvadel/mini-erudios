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

"""Tests for thinking levels (smart / low / high / max)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server.app import create_app  # noqa: E402
from ultron.server.models import ChatCompletionRequest, ChatMessage  # noqa: E402
from ultron.server.thinking import (  # noqa: E402
    adjust_params,
    apply_thinking_level,
    classify_task,
    resolve_level,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hi", "low"),
        ("thanks!", "low"),
        ("What is TypeScript?", "low"),
        ("Explain how browsers work", "high"),
        ("Write a Python script to parse JSON", "high"),
        ("Prove that sqrt(2) is irrational step by step", "max"),
        ("Design a distributed system architecture with trade-offs", "max"),
    ],
)
def test_classify_task_for_smart_level(text, expected):
    assert classify_task(text) == expected


def test_resolve_level_handles_explicit_smart_and_invalid():
    assert resolve_level("low", "prove this theorem") == "low"
    assert resolve_level("high", "hi") == "high"
    assert resolve_level("max", "hi") == "max"
    assert resolve_level("smart", "hi") == "low"
    assert resolve_level("smart", "Prove it step by step") == "max"
    assert resolve_level("bogus", "hi") is None
    assert resolve_level(None, "hi") is None


def test_adjust_params():
    assert adjust_params("low", 0.7, 1024) == (0.7, 1024)
    temp, tokens = adjust_params("high", 0.9, 1024)
    assert temp == 0.5 and tokens == 2048
    temp, tokens = adjust_params("max", 0.9, 1024)
    assert temp == 0.3 and tokens == 4096
    temp, tokens = adjust_params("max", 0.2, 20000)
    assert temp == 0.2 and tokens == 32768


def _request(level, content="Solve this puzzle"):
    return ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content=content)],
        temperature=0.9,
        max_tokens=500,
        thinking_level=level,
    )


def test_apply_thinking_level_mutates_request():
    req = _request("high")
    info = apply_thinking_level(req)
    assert info["level"] == "high"
    assert info["applied"] is True
    assert req.temperature == 0.5
    assert req.max_tokens == 2048
    assert "Reasoning guidance:" in req.messages[-1].content
    assert req.messages[-1].content.startswith("Solve this puzzle")

    req = _request("max")
    apply_thinking_level(req)
    assert req.temperature == 0.3
    assert req.max_tokens == 4096
    assert "Think very deeply" in req.messages[-1].content

    req = _request("low")
    info = apply_thinking_level(req)
    assert info["applied"] is True
    assert req.temperature == 0.9
    assert req.max_tokens == 500
    assert "Reasoning guidance" not in req.messages[-1].content

    req = _request("not-a-level")
    info = apply_thinking_level(req)
    assert info["applied"] is False
    assert req.temperature == 0.9
    assert req.max_tokens == 500

    req = _request("smart", "hi")
    info = apply_thinking_level(req)
    assert info["level"] == "low"

    req = _request("smart", "Prove that this inequality holds step by step")
    info = apply_thinking_level(req)
    assert info["level"] == "max"


def _capturing_app():
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.health.return_value = True
    engine.list_models.return_value = ["m"]
    captured = {}

    async def mock_stream(messages, *, model, temperature=0.7, max_tokens=1024, **kw):
        captured.update(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            kw=kw,
        )
        yield "ok"

    engine.stream = mock_stream
    engine.generate.return_value = {
        "content": "ok",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "model": "m",
    }
    return create_app(engine, "m"), captured


def test_chat_endpoint_applies_thinking_level():
    app, captured = _capturing_app()
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "Prove that 2+2=4 step by step"}],
            "stream": True,
            "thinking_level": "max",
            "temperature": 0.9,
            "max_tokens": 500,
        },
    )
    assert resp.status_code == 200
    assert "ok" in resp.text
    assert captured["temperature"] <= 0.3
    assert captured["max_tokens"] >= 4096
    user_contents = [m.content for m in captured["messages"] if m.role.value == "user"]
    assert any("Think very deeply" in c for c in user_contents)


def test_chat_endpoint_without_thinking_level_unchanged():
    app, captured = _capturing_app()
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "temperature": 0.4,
            "max_tokens": 300,
        },
    )
    assert resp.status_code == 200
    assert captured["temperature"] == 0.4
    assert captured["max_tokens"] >= 300
    user_contents = [m.content for m in captured["messages"] if m.role.value == "user"]
    assert all("Reasoning guidance" not in c for c in user_contents)

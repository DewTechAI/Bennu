"""Tests for custom OpenAI-compatible API providers (storage, routing, keys)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.core.types import Message  # noqa: E402
from ultron.server import cloud_router, custom_providers, routes  # noqa: E402
from ultron.server.app import create_app  # noqa: E402


def _fake_engine():
    engine = MagicMock()
    engine.engine_id = "ollama"
    engine.health.return_value = True
    engine.list_models.return_value = ["qwen2.5:1.5b"]
    engine._host = "http://localhost:11434"
    return engine


@pytest.fixture()
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_providers, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(routes, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(cloud_router, "_CLOUD_ENV_FILE", tmp_path / "cloud-keys.env")
    monkeypatch.setattr(
        routes, "_reload_cloud_engine", AsyncMock(return_value={"status": "no_cloud"})
    )
    return tmp_path


def test_upsert_validation_and_slug(config_dir):
    provider = custom_providers.upsert_provider(
        {
            "name": "My API",
            "base_url": "https://api.example.com/v1/",
            "models": "gpt-4o-mini, llama-3.3-70b\nllama-3.3-70b",
        }
    )
    assert provider["id"] == "my-api"
    assert provider["name"] == "My API"
    assert provider["base_url"] == "https://api.example.com/v1"
    assert provider["models"] == ["gpt-4o-mini", "llama-3.3-70b"]
    assert provider["key_name"] == "CUSTOM_MY_API_API_KEY"
    assert provider["model_prefix"] == "custom/my-api/"

    # Updating by id replaces fields without duplicating the provider.
    updated = custom_providers.upsert_provider(
        {
            "id": "my-api",
            "name": "My API v2",
            "base_url": "http://127.0.0.1:1234/v1/chat/completions",
            "models": ["local-model"],
        }
    )
    assert updated["name"] == "My API v2"
    assert updated["base_url"] == "http://127.0.0.1:1234/v1"
    assert len(custom_providers.list_providers()) == 1

    # Auto ids stay unique.
    second = custom_providers.upsert_provider(
        {
            "name": "My API",
            "base_url": "https://second.example.com/v1",
            "models": ["m"],
        }
    )
    assert second["id"] == "my-api-2"

    bad_inputs = [
        {"name": "", "base_url": "https://x/v1", "models": ["m"]},
        {"name": "x", "base_url": "ftp://x/v1", "models": ["m"]},
        {"name": "x", "base_url": "https://user:pass@x/v1", "models": ["m"]},
        {"name": "x", "base_url": "not-a-url", "models": ["m"]},
        {"name": "x", "base_url": "https://x/v1", "models": []},
        {"name": "x", "base_url": "https://x/v1?key=1", "models": ["m"]},
        {"id": "Bad Id!", "name": "x", "base_url": "https://x/v1", "models": ["m"]},
    ]
    for payload in bad_inputs:
        with pytest.raises(ValueError):
            custom_providers.upsert_provider(payload)


def test_model_ref_parsing_and_provider_detection(config_dir):
    custom_providers.upsert_provider(
        {
            "name": "Local API",
            "base_url": "http://127.0.0.1:1234/v1",
            "models": ["org/model-a"],
        }
    )
    parsed = custom_providers.parse_model_ref("custom/local-api/org/model-a")
    assert parsed is not None
    provider, upstream = parsed
    assert provider["id"] == "local-api"
    assert upstream == "org/model-a"

    assert cloud_router.get_provider("custom/local-api/org/model-a") == "custom"
    assert cloud_router.is_cloud_model("custom/local-api/org/model-a")
    assert custom_providers.parse_model_ref("custom/missing/org/model-a") is None

    assert custom_providers.delete_provider("local-api") is True
    assert custom_providers.delete_provider("local-api") is False
    assert custom_providers.parse_model_ref("custom/local-api/org/model-a") is None


def test_stream_cloud_custom_uses_configured_base_url_and_key(config_dir, monkeypatch):
    async def scenario():
        custom_providers.upsert_provider(
            {
                "name": "Remote API",
                "base_url": "https://api.example.com/v1/",
                "models": ["org/model"],
            }
        )
        (config_dir / "cloud-keys.env").write_text(
            "CUSTOM_REMOTE_API_API_KEY=sk-custom-secret\n", encoding="utf-8"
        )
        monkeypatch.delenv("CUSTOM_REMOTE_API_API_KEY", raising=False)
        captured: dict[str, object] = {}

        async def fake_stream_openai(
            model, messages, temperature, max_tokens, **kwargs
        ):
            captured.update(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            yield "custom-ok"

        monkeypatch.setattr(cloud_router, "_stream_openai", fake_stream_openai)
        tokens = [
            token
            async for token in cloud_router.stream_cloud(
                "custom/remote-api/org/model",
                [Message(role="user", content="hi")],
            )
        ]
        assert tokens == ["custom-ok"]
        assert captured["model"] == "org/model"
        assert captured["base_url"] == "https://api.example.com/v1"
        assert captured["api_key_name"] == "CUSTOM_REMOTE_API_API_KEY"
        assert captured["require_key"] is False

        with pytest.raises(ValueError, match="Custom provider not configured"):
            async for _ in cloud_router.stream_cloud(
                "custom/missing/org/model", [Message(role="user", content="hi")]
            ):
                pass

    asyncio.run(scenario())


def test_stream_openai_custom_headers_and_optional_key(config_dir, monkeypatch):
    async def scenario():
        captured: dict[str, object] = {}

        class FakeResponse:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"hello"}}]}'
                yield "data: [DONE]"

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def stream(self, method, url, json=None, headers=None):
                captured.update(method=method, url=url, json=json, headers=headers)
                return FakeResponse()

        monkeypatch.setattr(cloud_router.httpx, "AsyncClient", FakeClient)
        env_file = config_dir / "cloud-keys.env"
        env_file.write_text("CUSTOM_API_API_KEY=sk-test-custom\n", encoding="utf-8")
        monkeypatch.delenv("CUSTOM_API_API_KEY", raising=False)

        tokens = [
            token
            async for token in cloud_router._stream_openai(
                "upstream-model",
                [Message(role="user", content="hi")],
                0.2,
                64,
                base_url="https://api.example.com/v1/",
                api_key_name="CUSTOM_API_API_KEY",
                require_key=False,
            )
        ]
        assert tokens == ["hello"]
        assert captured["url"] == "https://api.example.com/v1/chat/completions"
        assert captured["headers"]["Authorization"] == "Bearer sk-test-custom"

        env_file.write_text("", encoding="utf-8")
        captured.clear()
        tokens = [
            token
            async for token in cloud_router._stream_openai(
                "upstream-model",
                [Message(role="user", content="hi")],
                0.2,
                64,
                base_url="http://127.0.0.1:1234/v1",
                api_key_name="CUSTOM_API_API_KEY",
                require_key=False,
            )
        ]
        assert tokens == ["hello"]
        assert "Authorization" not in captured["headers"]

    asyncio.run(scenario())


def test_custom_provider_endpoints_never_return_or_persist_key_in_provider_file(
    config_dir, monkeypatch
):
    monkeypatch.delenv("CUSTOM_LOCAL_API_API_KEY", raising=False)
    client = TestClient(
        create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
    )
    resp = client.post(
        "/v1/cloud/providers",
        json={
            "name": "Local API",
            "base_url": "http://127.0.0.1:1234/v1/chat/completions",
            "api_key": "sk-secret-123",
            "models": ["qwen-local", "org/model-b"],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "sk-secret-123" not in resp.text
    assert len(body["providers"]) == 1
    provider = body["providers"][0]
    assert provider["id"] == "local-api"
    assert provider["base_url"] == "http://127.0.0.1:1234/v1"
    assert provider["has_key"] is True
    assert provider["key_name"] == "CUSTOM_LOCAL_API_API_KEY"
    assert provider["models"] == ["qwen-local", "org/model-b"]
    assert body["keys"]["CUSTOM_LOCAL_API_API_KEY"] is True

    keys_text = (config_dir / "cloud-keys.env").read_text(encoding="utf-8")
    assert "CUSTOM_LOCAL_API_API_KEY=sk-secret-123" in keys_text
    assert stat.S_IMODE((config_dir / "cloud-keys.env").stat().st_mode) == 0o600
    provider_text = (config_dir / "custom_providers.json").read_text(encoding="utf-8")
    assert "sk-secret-123" not in provider_text
    assert json.loads(provider_text)["providers"][0]["id"] == "local-api"

    listing = client.get("/v1/cloud/providers")
    assert listing.status_code == 200
    assert "sk-secret-123" not in listing.text
    assert listing.json()["providers"][0]["has_key"] is True

    # Updating without an api_key keeps the saved key.
    update = client.post(
        "/v1/cloud/providers",
        json={
            "id": "local-api",
            "name": "Local API 2",
            "base_url": "http://127.0.0.1:1234/v1",
            "models": ["qwen-local"],
        },
    )
    assert update.status_code == 200
    assert update.json()["provider"]["has_key"] is True
    assert update.json()["provider"]["name"] == "Local API 2"

    invalid = client.post(
        "/v1/cloud/providers",
        json={"name": "Bad", "base_url": "ftp://bad", "models": ["m"]},
    )
    assert invalid.status_code == 400

    deleted = client.delete("/v1/cloud/providers/local-api")
    assert deleted.status_code == 200
    assert deleted.json()["providers"] == []
    assert "CUSTOM_LOCAL_API_API_KEY" not in (config_dir / "cloud-keys.env").read_text(
        encoding="utf-8"
    )
    assert "CUSTOM_LOCAL_API_API_KEY" not in os.environ

    missing = client.delete("/v1/cloud/providers/local-api")
    assert missing.status_code == 404

"""Tests for the Strata catalog adapter and categorized HF downloads."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server import model_pulls, strata_catalog  # noqa: E402
from ultron.server.app import create_app  # noqa: E402


def _fake_engine():
    from unittest.mock import MagicMock

    engine = MagicMock()
    engine.engine_id = "ollama"
    engine.health.return_value = True
    engine.list_models.return_value = ["qwen2.5:1.5b"]
    engine._host = "http://localhost:11434"
    return engine


@pytest.mark.parametrize(
    ("repo", "desc", "primary", "extra"),
    [
        ("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "coding", "coding", []),
        ("bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF", "reasoning", "reasoning", []),
        ("bartowski/Llama-3.2-11B-Vision-Instruct-GGUF", "images", "vision", []),
        ("nomic-ai/nomic-embed-text-v1.5-GGUF", "embeddings", "embedding", []),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF", "tiny chat", "chat", ["small"]),
        (
            "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF",
            "small coding",
            "coding",
            ["small"],
        ),
    ],
)
def test_classify_hf_categories(repo, desc, primary, extra):
    got_primary, cats = strata_catalog.classify_hf(repo, desc)
    assert got_primary == primary
    for name in extra:
        assert name in cats


def test_hf_categories_no_longer_include_uncensored():
    assert all(c["id"] != "uncensored" for c in strata_catalog.HF_CATEGORIES)
    primary, cats = strata_catalog.classify_hf(
        "bartowski/dolphin-2.9-llama3-8b-GGUF", "chat"
    )
    assert primary == "chat"
    assert "uncensored" not in cats


def test_strata_catalog_has_attribution_and_filters():
    data = strata_catalog.catalog()
    assert data["source"]["license"] == "MIT"
    assert data["source"]["commit"] == strata_catalog.STRATA_COMMIT
    assert "Strata" in data["source"]["repo"]
    assert data["provider_order"][0] == "ISTA-DASLab"
    assert "GPU" in data["notice"]
    assert any(f["id"] == "qwen3.8-flash-next" for f in data["families"])

    coding = strata_catalog.catalog(category="coding")
    assert coding["families"]
    assert all(
        "coding" in (f.get("categories") or [f.get("category", "")])
        for f in coding["families"]
    )

    qwen4 = strata_catalog.catalog(query="qwen4")
    assert [f["id"] for f in qwen4["families"]] == ["qwen4-35b-a3b"]


def test_search_hf_curated_has_categories_and_filters(monkeypatch):
    model_pulls._HF_CACHE.clear()
    monkeypatch.setattr(
        model_pulls.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_pulls.httpx.ConnectError("offline")
        ),
    )
    result = model_pulls.search_hf("")
    assert result["source"] == "curated"
    assert all("category" in m and "categories" in m for m in result["models"])
    facet_ids = [c["id"] for c in result["categories"]]
    assert facet_ids == [c["id"] for c in strata_catalog.HF_CATEGORIES]
    assert result["categories"][-1]["id"] == "strata"
    assert result["categories"][-1]["count"] >= 1

    coding = model_pulls.search_hf("", "coding")
    assert coding["models"]
    assert all("coding" in m["categories"] for m in coding["models"])
    assert coding["category"] == "coding"

    small = model_pulls.search_hf("", "small")
    assert small["models"]
    assert all("small" in m["categories"] for m in small["models"])
    assert any("coder" in m["repo"].lower() for m in small["models"])


def test_strata_catalog_endpoint():
    client = TestClient(
        create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
    )
    resp = client.get("/v1/models/strata/catalog?category=coding")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"]["license"] == "MIT"
    assert body["families"]
    assert (
        client.get("/v1/models/strata/catalog?q=inkling").json()["families"][0]["id"]
        == "inkling-2-mini"
    )

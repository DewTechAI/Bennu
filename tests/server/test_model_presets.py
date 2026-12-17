"""Tests for assistant presets, live Hugging Face matching and system fit."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server import model_presets  # noqa: E402
from ultron.server.app import create_app  # noqa: E402


def _fake_engine():
    from unittest.mock import MagicMock

    engine = MagicMock()
    engine.engine_id = "ollama"
    engine.health.return_value = True
    engine.list_models.return_value = ["qwen2.5:1.5b"]
    engine._host = "http://localhost:11434"
    return engine


def _system(total=15.0, available=7.0):
    return {
        "platform": "Linux",
        "cpu_cores": 8,
        "ram_total_gb": total,
        "ram_available_gb": available,
        "gpu": None,
        "accelerator": "cpu",
        "label": f"8 CPU cores · {total} GB RAM ({available} GB free) · CPU only",
    }


def setup_function():
    model_presets._PRESET_CACHE.clear()
    model_presets._SCAN_CACHE.clear()


def test_system_profile_reports_cpu_and_memory():
    profile = model_presets.system_profile()
    assert profile["cpu_cores"] >= 1
    assert profile["ram_total_gb"] >= 0
    assert "CPU cores" in profile["label"]
    assert "RAM" in profile["label"]
    assert profile["accelerator"] in {"cpu", "nvidia"}


def test_fit_for_uses_available_and_total_memory():
    system = _system(total=16.0, available=10.0)
    assert model_presets.fit_for(3.43, system) == "fits"
    assert model_presets.fit_for(9.53, system) == "tight"
    assert model_presets.fit_for(16.8, system) == "too_large"
    assert model_presets.fit_for(3.43, _system(total=0.0, available=0.0)) == "unknown"


def test_build_module_ignores_mmproj_and_picks_fitting_quant():
    files = [
        ("neon-veil-e2b-it.Q3_K_M.gguf", 3.2),
        ("neon-veil-e2b-it.Q4_K_M.gguf", 3.43),
        ("neon-veil-e2b-it.Q8_0.gguf", 4.97),
        ("neon-veil-e2b-it.BF16-mmproj.gguf", 0.99),
    ]
    module = model_presets._build_module(
        "titan087/gemma4-e2b-neon-veil-rp",
        files,
        downloads=10,
        system=_system(total=15.8, available=7.3),
    )
    assert module is not None
    assert "mmproj" not in module["file"]
    assert module["quant"] in {"Q3_K_M", "Q4_K_M", "Q5_K_M"}
    assert module["model"] == f"hf.co/{module['repo']}:{module['quant']}"
    assert module["fit"] == "fits"
    assert module["recommended"] is True
    assert module["fit_label"] == "Fits this system"
    assert module["url"] == "https://huggingface.co/titan087/gemma4-e2b-neon-veil-rp"
    assert "category" in module and "categories" in module


def test_presets_fall_back_to_curated_when_offline(monkeypatch):
    monkeypatch.setattr(
        model_presets.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_presets.httpx.ConnectError("offline")
        ),
    )
    monkeypatch.setattr(model_presets, "system_profile", lambda: _system())
    result = model_presets.recommendations("gemini-neon")
    assert result["source"] == "curated"
    assert result["system"]["ram_total_gb"] == 15.0
    assert len(result["presets"]) == 1
    preset = result["presets"][0]
    assert preset["id"] == "gemini-neon"
    assert preset["label"] == "Gemini Neon"
    assert "not official Google" in preset["note"]
    assert preset["source"] == "curated"
    assert preset["warning"]
    assert preset["modules"]
    assert all(m["model"].startswith("hf.co/") for m in preset["modules"])
    assert all(
        m["fit"] in {"fits", "tight", "too_large", "unknown"} for m in preset["modules"]
    )
    recommended = preset["recommended"]
    assert recommended and all(m["fit"] == "fits" for m in recommended)
    assert preset["recommended_count"] == len(recommended)
    fits = [m for m in preset["modules"] if m["fit"] == "fits"]
    assert [m["repo"] for m in preset["modules"][: len(fits)]] == [
        m["repo"] for m in fits
    ]


def test_recommendations_live_search_builds_modules(monkeypatch):
    system = _system(total=15.8, available=7.3)
    monkeypatch.setattr(model_presets, "system_profile", lambda: system)
    monkeypatch.setattr(
        model_presets,
        "_hf_search",
        lambda query: (
            [
                {
                    "repo": "diablomike20/ChatGPT-Astra-6",
                    "downloads": 8947,
                    "likes": 19,
                    "tags": ["gguf"],
                }
            ]
            if query == "ChatGPT-Astra-6"
            else []
        ),
    )
    monkeypatch.setattr(
        model_presets,
        "_repo_files",
        lambda repo: [
            ("gpt-astra-7-undecillion-7u5go5.gguf", 10.865),
            ("vision-gpt-astra-7.gguf", 0.931),
        ],
    )
    result = model_presets.recommendations("chatgpt-astra-6")
    preset = result["presets"][0]
    assert preset["id"] == "chatgpt-astra-6"
    assert preset["label"] == "ChatGPT-Astra-6"
    assert "not official OpenAI" in preset["note"]
    assert preset["source"] == "live"
    assert not preset["warning"]
    assert len(preset["modules"]) == 1
    module = preset["modules"][0]
    assert module["repo"] == "diablomike20/ChatGPT-Astra-6"
    assert module["file"] == "gpt-astra-7-undecillion-7u5go5.gguf"
    assert module["fit"] == "tight"


def test_new_big_name_presets_fall_back_to_honest_curated_matches(monkeypatch):
    monkeypatch.setattr(
        model_presets.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_presets.httpx.ConnectError("offline")
        ),
    )
    monkeypatch.setattr(model_presets, "system_profile", lambda: _system())
    expectations = {
        "gemini": ("Gemini", ["not published", "Official Google"]),
        "chatgpt-astra-6-3": (
            "ChatGPT-Astra-6.3",
            ["not on Hugging Face", "no exact", "community"],
        ),
        "bennu-code": ("Bennu Code", ["Community coding", "Hugging Face"]),
    }
    for preset_id, (label, note_parts) in expectations.items():
        result = model_presets.recommendations(preset_id)
        assert result["source"] == "curated"
        preset = result["presets"][0]
        assert preset["id"] == preset_id
        assert preset["label"] == label
        for part in note_parts:
            assert part in preset["note"]
        assert preset["modules"]
        assert all(m["model"].startswith("hf.co/") for m in preset["modules"])
        assert all(
            m["url"].startswith("https://huggingface.co/") for m in preset["modules"]
        )
        assert all(
            m["fit"] in {"fits", "tight", "too_large", "unknown"}
            for m in preset["modules"]
        )


def test_astra_6_3_preset_honestly_returns_closest_community_uploads(monkeypatch):
    system = _system(total=15.8, available=7.3)
    monkeypatch.setattr(model_presets, "system_profile", lambda: system)
    monkeypatch.setattr(
        model_presets,
        "_hf_search",
        lambda query: (
            [
                {
                    "repo": "oroboros-labs/gpt-astra-6.2",
                    "downloads": 4024,
                    "likes": 1,
                    "tags": ["gguf"],
                }
            ]
            if query in {"gpt-astra-6.2", "ChatGPT-Astra-6"}
            else []
        ),
    )
    monkeypatch.setattr(
        model_presets,
        "_repo_files",
        lambda repo: [("gpt-astra-6.2.gguf", 9.528)],
    )
    result = model_presets.recommendations("chatgpt-astra-6-3")
    preset = result["presets"][0]
    assert preset["id"] == "chatgpt-astra-6-3"
    assert preset["label"] == "ChatGPT-Astra-6.3"
    assert preset["source"] == "live"
    assert "no exact" in preset["note"]
    assert [m["repo"] for m in preset["modules"]] == ["oroboros-labs/gpt-astra-6.2"]
    assert preset["modules"][0]["fit"] == "tight"


def test_recommendations_unknown_preset_returns_empty_list():
    result = model_presets.recommendations("does-not-exist")
    assert result["presets"] == []
    assert result["source"] == "curated"
    assert result["system"]["cpu_cores"] >= 1


def test_model_presets_endpoint(monkeypatch):
    monkeypatch.setattr(
        model_presets.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_presets.httpx.ConnectError("offline")
        ),
    )
    monkeypatch.setattr(model_presets, "system_profile", lambda: _system())
    client = TestClient(
        create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
    )
    resp = client.get("/v1/models/presets?preset=gemini-neon")
    assert resp.status_code == 200
    body = resp.json()
    assert body["system"]["cpu_cores"] == 8
    assert len(body["presets"]) == 1
    preset = body["presets"][0]
    assert preset["label"] == "Gemini Neon"
    assert preset["recommended"]
    assert all(m["recommended"] for m in preset["recommended"])
    assert all(m["fit"] == "fits" for m in preset["recommended"])


def test_scan_hf_offline_returns_top_and_largest_curated(monkeypatch):
    monkeypatch.setattr(
        model_presets.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_presets.httpx.ConnectError("offline")
        ),
    )
    monkeypatch.setattr(model_presets, "system_profile", lambda: _system())
    result = model_presets.scan_hf()
    assert result["source"] == "curated"
    assert result["warning"]
    assert result["top"] and result["largest"]
    assert len(result["top"]) <= model_presets._SCAN_ROWS
    assert len(result["largest"]) <= model_presets._SCAN_ROWS
    downloads = [m["downloads"] for m in result["top"]]
    assert downloads == sorted(downloads, reverse=True)
    sizes = [m["size_gb"] for m in result["largest"]]
    assert sizes == sorted(sizes, reverse=True)
    for module in result["top"] + result["largest"]:
        assert module["model"].startswith("hf.co/")
        assert module["url"].startswith("https://huggingface.co/")
        assert module["fit"] in {"fits", "tight", "too_large", "unknown"}
    assert (
        result["notice"]
        == "Go to Hugging Face, pick the module you want, and we'll download and set it up for you."
    )
    assert result["huggingface_url"].startswith("https://huggingface.co/")


def test_scan_hf_live_uses_top_gguf_and_largest_single_file(monkeypatch):
    system = _system(total=15.8, available=7.3)
    monkeypatch.setattr(model_presets, "system_profile", lambda: system)
    monkeypatch.setattr(
        model_presets,
        "_hf_top_gguf",
        lambda limit=20: [
            {"repo": "org/model-a", "downloads": 100, "likes": 3},
            {"repo": "org/model-b", "downloads": 200, "likes": 1},
        ],
    )

    def fake_files(repo):
        if repo == "org/model-a":
            return [
                ("model-a-Q4_K_M.gguf", 4.0),
                ("model-a-Q8_0.gguf", 8.0),
                ("mmproj-F16.gguf", 0.9),
                ("model-a-00001-of-00002.gguf", 9.0),
            ]
        return [("model-b-Q4_K_M.gguf", 2.0)]

    monkeypatch.setattr(model_presets, "_repo_files", fake_files)
    result = model_presets.scan_hf(refresh=True)
    assert result["source"] == "live"
    assert not result["warning"]
    assert result["scanned"] == 2
    assert [m["repo"] for m in result["top"]] == ["org/model-b", "org/model-a"]
    assert result["largest"][0]["repo"] == "org/model-a"
    assert result["largest"][0]["file"] == "model-a-Q8_0.gguf"
    assert result["largest"][0]["size_gb"] == 8.0
    assert result["top"][0]["model"] == "hf.co/org/model-b:Q4_K_M"


def test_hf_scan_endpoint(monkeypatch):
    monkeypatch.setattr(
        model_presets.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_presets.httpx.ConnectError("offline")
        ),
    )
    monkeypatch.setattr(model_presets, "system_profile", lambda: _system())
    client = TestClient(
        create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
    )
    resp = client.get("/v1/models/hf/scan")
    assert resp.status_code == 200
    body = resp.json()
    assert body["top"] and body["largest"]
    assert "Go to Hugging Face" in body["notice"]
    assert body["huggingface_url"].startswith("https://huggingface.co/")

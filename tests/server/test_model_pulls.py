"""Tests for Hugging Face model references, uploads search and pull jobs."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server import model_pulls  # noqa: E402
from ultron.server.app import create_app  # noqa: E402


def _fake_engine(engine_id="ollama"):
    engine = MagicMock()
    engine.engine_id = engine_id
    engine.health.return_value = True
    engine.list_models.return_value = ["qwen2.5:1.5b"]
    engine._host = "http://localhost:11434"

    async def mock_stream(messages, *, model, temperature=0.7, max_tokens=1024, **kw):
        yield "ok"

    engine.stream = mock_stream
    return engine


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("qwen2.5:3b", "qwen2.5:3b"),
        (
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF",
            "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF",
        ),
        (
            "huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
            "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
        ),
        (
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
        ),
        (
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF?quant=Q5_K_M",
            "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q5_K_M",
        ),
        (
            "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
            "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
        ),
    ],
)
def test_normalize_model_ref_accepts_ollama_and_hf(raw, expected):
    assert model_pulls.normalize_model_ref(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "-rf",
        "qwen 2.5; rm -rf /",
        "huggingface.co/onlyowner",
        "hf.co/owner",
        "https://huggingface.co/a/b?quant=bad quant",
        "x" * 250,
    ],
)
def test_normalize_model_ref_rejects_invalid(raw):
    with pytest.raises(ValueError):
        model_pulls.normalize_model_ref(raw)


def test_search_hf_falls_back_to_curated_when_offline(monkeypatch):
    model_pulls._HF_CACHE.clear()
    model_pulls._SIZE_CACHE.clear()
    monkeypatch.setattr(
        model_pulls.httpx,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(
            model_pulls.httpx.ConnectError("offline")
        ),
    )
    result = model_pulls.search_hf("qwen")
    assert result["source"] == "curated"
    assert result["models"]
    assert all(
        "qwen" in m["repo"].lower() or "qwen" in m["desc"].lower()
        for m in result["models"]
    )
    assert any(m.get("size_gb") for m in result["models"])
    assert "warning" in result


def test_search_hf_parses_live_results(monkeypatch):
    model_pulls._HF_CACHE.clear()
    model_pulls._SIZE_CACHE.clear()

    class Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return [
                {
                    "id": "acme/Tiny-Coder-GGUF",
                    "downloads": 1234,
                    "likes": 9,
                    "tags": ["gguf", "code"],
                },
                {"id": "not-a-repo", "downloads": 1},
            ]

    monkeypatch.setattr(model_pulls.httpx, "get", lambda *a, **k: Resp())
    result = model_pulls.search_hf("live-test-query")
    assert result["source"] == "live"
    assert [m["repo"] for m in result["models"]] == ["acme/Tiny-Coder-GGUF"]
    assert result["models"][0]["model"] == "hf.co/acme/Tiny-Coder-GGUF"
    assert result["models"][0]["quant"] == "Q4_K_M"


def test_search_hf_includes_download_sizes(monkeypatch):
    model_pulls._HF_CACHE.clear()
    model_pulls._SIZE_CACHE.clear()

    class Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, params=None, **kwargs):
        if url.endswith("/tree/main"):
            return Resp(
                [
                    {
                        "type": "file",
                        "path": "model-Q4_K_M.gguf",
                        "size": 4_200_000_000,
                    },
                    {"type": "file", "path": "model-Q8_0.gguf", "size": 8_100_000_000},
                    {
                        "type": "file",
                        "path": "Q5_K_M/model-00001-of-00002.gguf",
                        "size": 3_000_000_000,
                    },
                    {
                        "type": "file",
                        "path": "Q5_K_M/model-00002-of-00002.gguf",
                        "size": 3_200_000_000,
                    },
                    {"type": "file", "path": "mmproj-f16.gguf", "size": 1_000_000_000},
                    {
                        "type": "file",
                        "path": "MTP/mtp-model-Q6_K.gguf",
                        "size": 500_000_000,
                    },
                ]
            )
        return Resp(
            [
                {
                    "id": "acme/Sized-GGUF",
                    "downloads": 77,
                    "likes": 3,
                    "tags": ["gguf"],
                }
            ]
        )

    monkeypatch.setattr(model_pulls.httpx, "get", fake_get)
    result = model_pulls.search_hf("sized")
    item = result["models"][0]
    assert item["size_gb"] == 4.2
    assert item["sizes_gb"] == {"Q4_K_M": 4.2, "Q8_0": 8.1, "Q5_K_M": 6.2}
    assert "Q6_K" not in item["sizes_gb"]


class _FakeStreamResponse:
    def __init__(self, gate=None):
        self.gate = gate

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield json.dumps({"status": "pulling manifest"})
        yield json.dumps(
            {
                "status": "pulling sha256:abc",
                "digest": "sha256:abc",
                "total": 1000,
                "completed": 250,
            }
        )
        if self.gate is not None:
            self.gate.wait(3)
        yield json.dumps(
            {
                "status": "pulling sha256:abc",
                "digest": "sha256:abc",
                "total": 1000,
                "completed": 1000,
            }
        )
        yield json.dumps({"status": "success"})


def _reset_jobs():
    with model_pulls._LOCK:
        model_pulls._JOBS.clear()
        model_pulls._ORDER.clear()


def _wait_for(predicate, timeout=3.0):
    deadline = time.time() + timeout
    latest = None
    while time.time() < deadline:
        latest = predicate()
        if latest:
            return latest
        time.sleep(0.02)
    return latest


def test_pull_job_reports_progress_and_completes(monkeypatch):
    _reset_jobs()
    gate = threading.Event()
    monkeypatch.setattr(
        model_pulls.httpx, "stream", lambda *a, **k: _FakeStreamResponse(gate)
    )
    job = model_pulls.start_pull(
        "https://huggingface.co/acme/Tiny-Coder-GGUF", "http://127.0.0.1:11434"
    )
    assert job["model"] == "hf.co/acme/Tiny-Coder-GGUF"
    assert job["state"] in ("queued", "starting", "pulling")

    progress = _wait_for(
        lambda: next(
            (
                j
                for j in model_pulls.list_jobs()
                if j["id"] == job["id"]
                and j["state"] == "pulling"
                and j["percent"] == 25
            ),
            None,
        )
    )
    assert progress is not None
    assert progress["total"] == "1000 B"
    assert progress["downloaded"] == "250 B"

    gate.set()
    done = _wait_for(
        lambda: next(
            (
                j
                for j in model_pulls.list_jobs()
                if j["id"] == job["id"] and j["state"] == "done"
            ),
            None,
        )
    )
    assert done is not None
    assert done["percent"] == 100
    assert done["installed"] is True

    # Duplicate start while active returns the existing job; after done a new one is allowed.
    gate2 = threading.Event()
    monkeypatch.setattr(
        model_pulls.httpx, "stream", lambda *a, **k: _FakeStreamResponse(gate2)
    )
    first = model_pulls.start_pull("acme/next", "http://127.0.0.1:11434")
    second = model_pulls.start_pull("acme/next", "http://127.0.0.1:11434")
    assert first["id"] == second["id"]
    gate2.set()


def test_pull_job_records_error(monkeypatch):
    _reset_jobs()

    class ErrResponse(_FakeStreamResponse):
        def iter_lines(self):
            yield json.dumps({"error": "model not found"})

    monkeypatch.setattr(model_pulls.httpx, "stream", lambda *a, **k: ErrResponse())
    job = model_pulls.start_pull("missing:latest", "http://127.0.0.1:11434")
    failed = _wait_for(
        lambda: next(
            (
                j
                for j in model_pulls.list_jobs()
                if j["id"] == job["id"] and j["state"] == "error"
            ),
            None,
        )
    )
    assert failed is not None
    assert "model not found" in failed["message"]


class TestPullEndpoints:
    def test_start_requires_model(self):
        client = TestClient(
            create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
        )
        resp = client.post("/v1/models/pull/start", json={})
        assert resp.status_code == 400

    def test_start_rejects_non_ollama(self):
        client = TestClient(create_app(_fake_engine("vllm"), "m", engine_name="vllm"))
        resp = client.post("/v1/models/pull/start", json={"model": "qwen2.5:3b"})
        assert resp.status_code == 501

    def test_start_rejects_invalid_reference(self):
        client = TestClient(
            create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
        )
        resp = client.post(
            "/v1/models/pull/start", json={"model": "bad model; rm -rf /"}
        )
        assert resp.status_code == 400

    def test_start_and_list_jobs(self, monkeypatch):
        client = TestClient(
            create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
        )
        fake_job = {
            "id": "job1",
            "model": "hf.co/acme/Tiny-GGUF:Q4_K_M",
            "state": "queued",
            "percent": 0,
        }
        with patch.object(model_pulls, "start_pull", return_value=fake_job) as start:
            resp = client.post(
                "/v1/models/pull/start",
                json={"model": "https://huggingface.co/acme/Tiny-GGUF?quant=Q4_K_M"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "hf.co/acme/Tiny-GGUF:Q4_K_M"
        assert data["job"]["id"] == "job1"
        assert start.call_args.args[0] == "hf.co/acme/Tiny-GGUF:Q4_K_M"

        with patch.object(model_pulls, "list_jobs", return_value=[fake_job]):
            resp = client.get("/v1/models/pulls")
        assert resp.status_code == 200
        assert resp.json()["jobs"][0]["id"] == "job1"

    def test_hf_search_endpoint(self, monkeypatch):
        client = TestClient(
            create_app(_fake_engine(), "qwen2.5:1.5b", engine_name="ollama")
        )
        with patch.object(
            model_pulls,
            "search_hf",
            return_value={"models": [{"repo": "a/b"}], "source": "curated"},
        ) as search:
            resp = client.get("/v1/models/hf/search?q=coder")
        assert resp.status_code == 200
        assert resp.json()["models"] == [{"repo": "a/b"}]
        search.assert_called_once_with("coder")

    def test_legacy_pull_normalizes_hf_url(self):
        engine = _fake_engine()
        client = TestClient(create_app(engine, "qwen2.5:1.5b", engine_name="ollama"))
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        with patch("httpx.AsyncClient") as MockClient:
            instance = MockClient.return_value.__aenter__.return_value
            instance.post = AsyncMock(return_value=mock_resp)
            resp = client.post(
                "/v1/models/pull",
                json={"model": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF"},
            )
        assert resp.status_code == 200
        assert resp.json()["model"] == "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF"
        instance.post.assert_awaited_once_with(
            "/api/pull",
            json={"name": "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF", "stream": False},
        )

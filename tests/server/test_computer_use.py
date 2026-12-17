"""Hermetic Freefall adaptation tests: no capture, network or native input."""

import asyncio
import base64
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ultron.server import computer_use as cu
from ultron.server.freefall_core import (
    Command,
    LineParser,
    Rejected,
    instant,
    parse_all,
    parse_line,
)

Image = pytest.importorskip("PIL.Image")

REAL_VISION = cu._vision


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    cu._TASKS.clear()
    cu._CANCELLED.clear()
    monkeypatch.setattr(cu, "_linux_enabled", lambda: True)
    monkeypatch.setattr(cu, "log_action", Mock())
    monkeypatch.setattr(cu, "_cloud", AsyncMock(return_value=False))
    monkeypatch.setattr(cu, "_vision", AsyncMock(return_value=False))
    monkeypatch.setattr(cu.shutil, "which", lambda _: None)
    yield
    cu._TASKS.clear()
    cu._CANCELLED.clear()


@pytest.fixture
def client():
    app = FastAPI()
    app.state.engine = SimpleNamespace(
        generate=Mock(
            return_value={
                "content": 'point "Open the search field"\ndone "Review results"'
            }
        )
    )
    app.include_router(cu.router)
    with TestClient(app, base_url="http://127.0.0.1") as result:
        yield result


def request(**kwargs):
    return cu.PlanRequest(
        conversation_id="chat-one", model="qwen2.5:1.5b", task="Open Firefox", **kwargs
    )


def staged(text='open "Firefox"\npoint "Find the search box"'):
    task = cu._reserve(request())
    task.state = "ready"
    task.steps = [cu.Step(cmd) for cmd in parse_all(text)]
    return task


def approval(task, index=0, decision="approve", conversation="chat-one"):
    return cu.StepRequest(
        conversation_id=conversation,
        task_id=task.id,
        step_id=task.steps[index].id,
        decision=decision,
    )


@pytest.mark.parametrize(
    "line,canonical",
    [
        ("1. click 10, 20", "click 10 20"),
        ("`open “Firefox”`", 'open "Firefox"'),
        ('type "a\\nb"', 'type "a\\nb"'),
        ("press CTRL+L", "press ctrl+l"),
        ('point "Search field"', 'point "Search field"'),
        ("wait 10000", "wait 10000"),
        ("scroll 640 400 0 680", "scroll 640 400 0 680"),
    ],
)
def test_canonical_parser(line, canonical):
    result = parse_line(line, width=1280, height=800)
    assert isinstance(result, Command) and result.raw == canonical


@pytest.mark.parametrize(
    "line",
    [
        'run "rm -rf /"',
        "hold mouse",
        "press #12",
        "click 1280 0",
        "click -1 10",
        "wait 10001",
        "type 123",
        'open ""',
        "scroll 10 10 5000 0",
        'type "' + "x" * 2001 + '"',
    ],
)
def test_reject_unknown_or_unbounded(line):
    assert isinstance(parse_line(line, width=1280, height=800), Rejected)


def test_fragmented_stream_emits_once():
    parser = LineParser()
    assert parser.feed("click 10 ") == []
    assert [c.raw for c in parser.feed("20\n")] == ["click 10 20"]
    assert parser.flush() == []


def test_plan_fails_closed_on_prose_and_limits():
    with pytest.raises(ValueError):
        parse_all('open "Firefox"\nEverything is done')
    with pytest.raises(ValueError):
        parse_all("\n".join(["wait 1"] * 13))
    with pytest.raises(ValueError):
        parse_all("x" * 12001)


def test_instant_only_single_intent():
    assert instant("Please open Firefox") == 'open "Firefox"'
    assert instant("open Firefox and then search cats") is None
    assert instant("open Firefox\ntype hello") is None
    assert instant("type hello") == 'type "hello"'
    assert instant("search for cats") == 'open "https://www.google.com/search?q=cats"'
    assert (
        instant("google best laptops")
        == 'open "https://www.google.com/search?q=best+laptops"'
    )


@pytest.mark.parametrize(
    "line",
    [
        'open "file:///tmp/a.sh"',
        'open "javascript:alert(1)"',
        'open "https://user:pass@example.com"',
        'open "/tmp/a.sh"',
        'open "Firefox; reboot"',
        'type "password: hunter2"',
    ],
)
def test_policy_blocks_executables_and_secrets(line):
    assert cu.policy(parse_all(line)[0])[0] == "blocked"


def test_keyboard_and_mouse_always_manual():
    for line in [
        "press enter",
        "click 10 20",
        "drag 10 20 30 40",
        'point "Delete selected"',
    ]:
        assert cu.policy(parse_all(line)[0])[0] == "manual"


def test_preview_does_not_execute(client, monkeypatch):
    execute = Mock()
    monkeypatch.setattr(cu, "_execute", execute)
    response = client.post("/v1/computer/plan", json=request().model_dump())
    assert response.status_code == 200
    assert response.json()["state"] == "ready"
    assert response.json()["steps"][0]["command"] == 'open "Firefox"'
    execute.assert_not_called()


def test_approval_exact_order_duplicate_and_conversation(monkeypatch):
    task = staged()
    execute = Mock(return_value=("done", "Opened Firefox."))
    monkeypatch.setattr(cu, "_execute", execute)
    for req in [approval(task, index=1), approval(task, conversation="other")]:
        with pytest.raises(HTTPException):
            cu._step(req)
    assert cu._step(approval(task))["steps"][0]["state"] == "done"
    with pytest.raises(HTTPException):
        cu._step(approval(task))
    assert execute.call_count == 1
    view = cu._step(approval(task, index=1, decision="done"))
    assert view["state"] == "complete"
    assert "not verified" in view["steps"][1]["result"]


def test_manual_cannot_be_executed_and_native_cannot_skip_approval(monkeypatch):
    task = staged("press enter")
    execute = Mock()
    monkeypatch.setattr(cu, "_execute", execute)
    with pytest.raises(HTTPException):
        cu._step(approval(task))
    assert cu._step(approval(task, decision="done"))["state"] == "complete"
    execute.assert_not_called()
    task = staged('open "Firefox"')
    with pytest.raises(HTTPException):
        cu._step(approval(task, decision="done"))


def test_clipboard_is_manual_until_user_confirms(monkeypatch):
    task = staged('type "hello"')
    monkeypatch.setattr(cu.shutil, "which", lambda _: "/mock/wl-copy")
    monkeypatch.setattr(
        cu, "_execute", Mock(return_value=("manual", "Text copied. Paste it yourself."))
    )
    assert cu._step(approval(task))["steps"][0]["state"] == "manual"
    with pytest.raises(HTTPException):
        cu._step(approval(task))
    assert cu._step(approval(task, decision="done"))["state"] == "complete"


def test_failure_no_automatic_retry(monkeypatch):
    task = staged()
    execute = Mock(side_effect=RuntimeError("native failure"))
    monkeypatch.setattr(cu, "_execute", execute)
    assert cu._step(approval(task))["state"] == "failed"
    with pytest.raises(HTTPException):
        cu._step(approval(task))
    assert execute.call_count == 1


def test_expired_and_replaced_plan_refuse_approval():
    task = staged()
    task.created -= 601
    with pytest.raises(HTTPException):
        cu._step(approval(task))
    task = staged()
    staged()
    assert task.state == "cancelled"
    with pytest.raises(HTTPException):
        cu._step(approval(task))


def test_cancel_before_request_reserves_tombstone(client):
    task_id = "cancelled-before-request-123"
    assert (
        client.post(
            "/v1/computer/cancel",
            json={"conversation_id": "chat-one", "task_id": task_id},
        ).status_code
        == 200
    )
    view = client.post(
        "/v1/computer/plan", json=request(request_id=task_id).model_dump()
    ).json()
    assert view["state"] == "cancelled" and view["steps"] == []


def test_delayed_plan_cannot_resurrect_after_cancel(monkeypatch):
    async def run():
        started, finish = asyncio.Event(), asyncio.Event()

        async def delayed(*_):
            started.set()
            await finish.wait()
            return 'open "Firefox"', 8192, 8192

        monkeypatch.setattr(cu, "_plan_text", delayed)
        monkeypatch.setattr(cu, "_check", lambda *_, **__: None)
        req = request(request_id="delayed-plan-request-123")
        job = asyncio.create_task(
            cu.plan(
                req,
                SimpleNamespace(
                    app=SimpleNamespace(state=SimpleNamespace(engine=None))
                ),
            )
        )
        await started.wait()
        cu.cancel(
            cu.CancelRequest(conversation_id="chat-one", task_id=req.request_id), None
        )
        finish.set()
        assert (await job)["state"] == "cancelled"

    asyncio.run(run())


def test_cancel_during_running_step_stops_future_steps(client, monkeypatch):
    task = staged()
    started, finish = threading.Event(), threading.Event()

    def delayed(_):
        started.set()
        assert finish.wait(5)
        return "done", "Opened Firefox."

    monkeypatch.setattr(cu, "_execute", delayed)
    with ThreadPoolExecutor() as pool:
        job = pool.submit(cu._step, approval(task))
        try:
            assert started.wait(5)
            with pytest.raises(HTTPException):
                cu._step(approval(task, index=1))
            client.post(
                "/v1/computer/cancel",
                json={"conversation_id": "chat-one", "task_id": task.id},
            )
        finally:
            finish.set()
        assert job.result()["state"] == "cancelled"
    with pytest.raises(HTTPException):
        cu._step(approval(task, index=1))


def test_screen_consent_and_vision_enforced_before_inference(client):
    data = request().model_dump() | {"screenshot": "AAAA", "screen_consent": True}
    assert client.post("/v1/computer/plan", json=data).status_code == 422


def test_local_image_not_routed_to_engine_or_cloud(client, monkeypatch):
    monkeypatch.setattr(cu, "_vision", AsyncMock(return_value=True))
    monkeypatch.setattr(cu, "_loopback_ollama", lambda: "http://127.0.0.1:11434")
    picture = io.BytesIO()
    Image.new("RGB", (100, 80)).save(picture, format="JPEG")
    received = []

    class LocalClient:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def post(self, url, **kwargs):
            received.append((url, kwargs["json"]))
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"message": {"content": "point 10 20"}},
            )

    monkeypatch.setattr(cu.httpx, "AsyncClient", LocalClient)
    result = client.post(
        "/v1/computer/plan",
        json=request().model_dump()
        | {
            "screenshot": base64.b64encode(picture.getvalue()).decode(),
            "screen_consent": True,
        },
    )
    assert result.status_code == 200 and result.json()["used_screen"] is True
    assert received[0][0] == "http://127.0.0.1:11434/api/chat"
    assert "images" in received[0][1]["messages"][1]
    client.app.state.engine.generate.assert_not_called()
    cu._cloud.assert_not_called()


def test_redacts_task_before_model(client):
    result = client.post(
        "/v1/computer/plan",
        json=request().model_dump() | {"task": "Explain password: hunter2"},
    ).json()
    assert "hunter2" not in result["task"]
    messages = client.app.state.engine.generate.call_args.args[0]
    assert "hunter2" not in messages[-1].content


def test_stopped_late_request_does_not_replace_new_plan(client):
    task_id = "stopped-late-request-123"
    client.post(
        "/v1/computer/cancel", json={"conversation_id": "chat-one", "task_id": task_id}
    )
    newer = staged()
    assert cu._reserve(request(request_id=task_id)).state == "cancelled"
    assert newer.state == "ready"
    assert (
        client.get("/v1/computer/task?conversation_id=chat-one").json()["task"]["id"]
        == newer.id
    )


def test_capacity_rejection_preserves_current_plan(monkeypatch):
    task = staged()
    monkeypatch.setattr(cu, "MAX_TASKS", 1)
    with pytest.raises(HTTPException):
        cu._reserve(request())
    assert task.state == "ready"


def test_tombstone_capacity_still_allows_known_task_stop(client):
    task = staged()
    cu._CANCELLED.update(
        {("unknown", str(i)): cu.time.monotonic() for i in range(cu.MAX_TASKS * 4)}
    )
    response = client.post(
        "/v1/computer/cancel", json={"conversation_id": "chat-one", "task_id": task.id}
    )
    assert response.status_code == 200 and task.state == "cancelled"


@pytest.mark.parametrize("remote", [True, False])
def test_vision_rejects_cloud_models_even_on_loopback(monkeypatch, remote):
    monkeypatch.setattr(cu, "_loopback_ollama", lambda: "http://127.0.0.1:11434")

    class Client:
        def __init__(self, **kwargs):
            assert not kwargs["trust_env"] and not kwargs["follow_redirects"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def get(self, *_):
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"models": [{"name": "vision-local"}]},
            )

        async def post(self, *_args, **_kwargs):
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {
                    "capabilities": ["vision"],
                    "details": {"format": "gguf"},
                    "model_info": {"general.architecture": "test"},
                    **(
                        {
                            "remote_host": "https://remote.example",
                            "remote_model": "remote",
                        }
                        if remote
                        else {}
                    ),
                },
            )

    monkeypatch.setattr(cu.httpx, "AsyncClient", Client)
    assert asyncio.run(REAL_VISION("vision-local")) is not remote


def test_host_origin_and_content_type_guard(client):
    for headers in [{"Host": "evil.example"}, {"Origin": "https://evil.example"}]:
        assert (
            client.get(
                "/v1/computer/task?conversation_id=chat-one", headers=headers
            ).status_code
            == 403
        )
    assert client.post(
        "/v1/computer/plan", content="{}", headers={"Content-Type": "text/plain"}
    ).status_code in {415, 422}
    assert (
        client.post(
            "/v1/computer/plan",
            json=request().model_dump(),
            headers={"Origin": "http://127.0.0.1"},
        ).status_code
        == 200
    )

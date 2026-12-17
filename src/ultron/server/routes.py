"""Route handlers for the OpenAI-compatible API server."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import uuid
import weakref
from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ultron.core.paths import get_config_dir
from ultron.core.types import Message, Role, ToolCall
from ultron.server import assistant_prefs
from ultron.server.model_capabilities import is_embed_only_model
from ultron.server.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    ComplexityInfo,
    DeltaMessage,
    ModelListResponse,
    ModelObject,
    StreamChoice,
    UsageInfo,
)

router = APIRouter()


def _to_messages(chat_messages) -> list[Message]:
    """Convert Pydantic ChatMessage objects to core Message objects."""
    messages = []
    for m in chat_messages:
        role = Role(m.role) if m.role in {r.value for r in Role} else Role.USER
        messages.append(
            Message(
                role=role,
                content=m.content or "",
                name=m.name,
                tool_calls=[
                    ToolCall(
                        id=tool_call.get("id", ""),
                        name=tool_call.get("function", {}).get("name", ""),
                        arguments=tool_call.get("function", {}).get("arguments", "{}"),
                    )
                    for tool_call in (m.tool_calls or [])
                ]
                or None,
                tool_call_id=m.tool_call_id,
            )
        )
    return messages


def _ensure_identity_prompt(messages: list[Message], app_config) -> list[Message]:
    """Return one leading system message, adding identity when needed.

    The desktop UI's chat backend posts only user/assistant turns to
    ``/v1/chat/completions`` (see ``frontend/.../Chat/InputArea.tsx``), so
    nothing grounds the model's identity. Without a system prompt the model
    answers from its training identity (e.g. "I'm Claude", "I am Qwen"),
    which is what #540 reported. The CLI paths inject this via
    ``SystemPromptBuilder`` / ``BaseAgent``; the engine-direct server paths
    did not. This mirrors the agent fallback in ``agents/_stubs.py``.

    If any caller-supplied message already carries a system role, the caller
    has supplied their own grounding and we do not add the server identity.
    All system messages are still folded into one leading entry because some
    chat templates reject multiple or mid-history system roles. Internally
    tagged memory context does not count as caller grounding.

    Resolution of the identity text: the config comes from ``app.state`` when
    wired, otherwise ``load_config()``; the prompt itself is assembled by
    ``SystemPromptBuilder`` from ``agent.default_system_prompt`` plus the
    persona files (SOUL.md/MEMORY.md/USER.md), matching
    ``_build_managed_system_prompt`` in ``agent_manager_routes.py``. Config
    resolution is wrapped so a broken/missing config degrades to "no
    injection" rather than crashing the endpoint, but the failure is logged
    (per REVIEW.md — never silently swallow).
    """

    def _is_caller_system_prompt(m: Message) -> bool:
        return m.role == Role.SYSTEM and not m.metadata.get("memory_context")

    system_messages = [message for message in messages if message.role == Role.SYSTEM]
    caller_supplied_system = any(
        _is_caller_system_prompt(message) for message in system_messages
    )
    identity_already_applied = any(
        message.metadata.get("openjarvis_identity_prompt")
        for message in system_messages
    )

    prompt = ""
    if not caller_supplied_system and not identity_already_applied:
        try:
            cfg = app_config
            if cfg is None:
                from ultron.core.config import load_config

                cfg = load_config()

            from ultron.prompt.builder import SystemPromptBuilder

            builder = SystemPromptBuilder(
                agent_template=cfg.agent.default_system_prompt or "",
                memory_files_config=getattr(cfg, "memory_files", None),
                system_prompt_config=getattr(cfg, "system_prompt", None),
            )
            prompt = builder.build()
        except Exception:
            logging.getLogger("ultron.server").debug(
                "Identity system prompt resolution failed; "
                "serving request without identity grounding",
                exc_info=True,
            )

    system_parts = []
    if prompt:
        system_parts.append(prompt)
    system_parts.extend(message.text for message in system_messages if message.text)
    non_system_messages = [
        message for message in messages if message.role != Role.SYSTEM
    ]

    if not system_parts:
        return non_system_messages

    if system_messages:
        first_system = system_messages[0]
        metadata = dict(first_system.metadata)
        if prompt:
            # Preserve the first system message's metadata while tagging the
            # server-built identity so BaseAgent does not build it a second
            # time if this normalized conversation later reaches agent code.
            metadata["openjarvis_identity_prompt"] = True
        combined_system = replace(
            first_system,
            content="\n\n".join(system_parts),
            metadata=metadata,
        )
    else:
        combined_system = Message(
            role=Role.SYSTEM,
            content=prompt,
            metadata={"openjarvis_identity_prompt": True},
        )

    return [combined_system, *non_system_messages]


# The desktop chat UI posts plain messages to /v1/chat/completions. Local
# general models (especially the tiny core-lite fallback) answer coding
# requests like "make a simple website" with generic chatter because nothing
# tells them to write code. Route clear local coding requests (and edits to
# code we just showed) through a coding system prompt on a capable installed
# local model instead of the agent or the tiny default.
_LOCAL_CODE_INTENT = re.compile(
    r"^\W*(?:(?:hey|ok|okay)\s+)?(?:ultron\W+)?"
    r"(?:please\s+|can you\s+|could you\s+|will you\s+|"
    r"i want(?: you)? to\s+|i need(?: you)? to\s+)?"
    r"(?:"
    r"(?:write|create|make|build|generate|implement|develop|code|fix|debug|refactor|"
    r"complete|give me|show me|design)\b.{0,240}\b(?:code|script|program|function|class|"
    r"app|application|web ?site|web ?page|web ?app|site|landing page|homepage|html|css|"
    r"javascript|js|python|py|java|c\+\+|cpp|sql|bash|shell|api|algorithm|game|bot|"
    r"scraper|module|snippet|typescript|go|rust|page|portfolio|blog|dashboard|calculator|todo)\b"
    r"|(?:code|python|javascript|typescript|html|css|sql|bash|c\+\+|java)\s*:"
    r")",
    re.I | re.S,
)
_LOCAL_CODE_FOLLOWUP = re.compile(
    r"\b(?:add|change|update|fix|debug|edit|modify|improve|style|center|resize|"
    r"colour|color|move|show|hide|remove|replace|rewrite|refactor|make|set|use|"
    r"convert|complete|continue|also|instead|again)\b",
    re.I,
)
_LOCAL_CODE_SYSTEM = (
    "You are Ultron's coding assistant running locally on the user's laptop. "
    "When the user asks for code, a website, a script, an app or a change to existing code, "
    "reply with the complete, runnable code in one fenced code block (```language ... ```), "
    "then at most one short sentence. "
    "For a website, landing page or web app, write ONE self-contained HTML file with inline "
    "<style> and <script> (no frameworks, no external files, no build step) that looks polished "
    "and works when opened in a browser; use placeholder content or CSS instead of broken links. "
    "For scripts, use the standard library, keep it simple and correct, and do not invent APIs. "
    "Never reply with only a plan, a question, or a description of what you could write — "
    "always include the actual code. If the request is unclear or has typos, make the smallest "
    "reasonable assumption and still produce the code."
)
_TINY_LOCAL_MODEL = re.compile(
    r"core-lite|(?:^|[:/\-])(?:0\.\d+b|1b)(?:$|[:/\-])", re.I
)


def _is_tiny_local_model(model: str) -> bool:
    return bool(_TINY_LOCAL_MODEL.search(model or ""))


def _local_code_model(engine: Any, requested: str) -> str:
    """Pick an installed local model that can actually produce code."""
    try:
        installed = [str(m) for m in engine.list_models()]
    except Exception:
        installed = []
    if requested and not _is_tiny_local_model(requested) and requested in installed:
        return requested
    env_model = os.environ.get("ULTRON_CODER_MODEL", "").strip()
    candidates = [env_model] + [
        "qwen2.5-coder:1.5b",
        "qwen2.5:1.5b",
        "qwen2.5:3b",
        "qwen2.5-coder:3b",
        "qwen2.5-coder:7b",
        "qwen2.5:7b",
        "qwen3:1.7b",
        "qwen2.5-coder:0.5b",
        "qwen2.5-coder:latest",
        "qwen3.5:2b",
        "llama3.2:1b",
        "qwen2.5:0.5b",
    ]
    for candidate in candidates:
        if candidate and candidate in installed:
            return candidate
    return requested


def _local_code_history(chat_messages, *, limit: int = 8, max_chars: int = 7000):
    """Recent user/assistant turns for the coding prompt, trimmed for CPU speed."""
    from ultron.server.models import ChatMessage

    clean = [
        (m.role, (m.content or "").strip())
        for m in chat_messages
        if m.role in ("user", "assistant") and (m.content or "").strip()
    ]
    kept: list[ChatMessage] = []
    total = 0
    for role, text in reversed(clean):
        cut = text[:4000]
        if kept and total + len(cut) > max_chars:
            break
        kept.append(ChatMessage(role=role, content=cut))
        total += len(cut)
        if len(kept) >= limit:
            break
    kept.reverse()
    return [
        ChatMessage(role="system", content=assistant_prefs.named(_LOCAL_CODE_SYSTEM)),
        *kept,
    ]


def _local_code_shortcut(engine: Any, model: str, chat_messages):
    """Return ``(model, messages)`` for a local coding request, else ``None``."""
    if not chat_messages:
        return None
    from ultron.server.cloud_router import is_cloud_model

    if is_cloud_model(model):
        return None
    last_user_idx = -1
    for i in range(len(chat_messages) - 1, -1, -1):
        m = chat_messages[i]
        if m.role == "user" and (m.content or "").strip():
            last_user_idx = i
            break
    if last_user_idx < 0:
        return None
    last_user = chat_messages[last_user_idx].content.strip()
    last_assistant = ""
    for i in range(last_user_idx - 1, -1, -1):
        m = chat_messages[i]
        if m.role == "assistant" and (m.content or "").strip():
            last_assistant = m.content
            break
    is_code = bool(_LOCAL_CODE_INTENT.search(last_user))
    is_edit = "```" in last_assistant and bool(_LOCAL_CODE_FOLLOWUP.search(last_user))
    if not (is_code or is_edit):
        return None
    code_model = _local_code_model(engine, model)
    if not code_model:
        return None
    history = chat_messages[: last_user_idx + 1]
    return code_model, _local_code_history(history)


@router.post("/v1/chat/completions")
async def chat_completions(request_body: ChatCompletionRequest, request: Request):
    """Handle chat completion requests (streaming and non-streaming)."""
    engine = request.app.state.engine
    agent = getattr(request.app.state, "agent", None)
    model = request_body.model
    use_server_agent = (
        agent is not None
        and not request_body.tools
        and (not request_body.stream or bool(getattr(agent, "_tools", None)))
    )

    # Detect local coding requests before memory context injection so the
    # shortcut sees the caller's original history.
    code_shortcut = None
    if not request_body.tools and request_body.messages:
        code_shortcut = await asyncio.to_thread(
            _local_code_shortcut, engine, model, request_body.messages
        )

    # Inject memory context into messages before dispatching
    config = getattr(request.app.state, "config", None)
    memory_backend = getattr(request.app.state, "memory_backend", None)
    if (
        config is not None
        and config.agent.context_from_memory
        and request_body.messages
    ):
        try:
            from ultron.tools.storage.context import ContextConfig, inject_context

            memory_service = getattr(request.app.state, "memory_service", None)
            facts = memory_service.list_facts() if memory_service is not None else []

            # Extract query from the last user message
            query_text = ""
            for m in reversed(request_body.messages):
                if m.role == "user" and m.content:
                    query_text = m.content
                    break

            if query_text:
                messages = _to_messages(request_body.messages)
                # Direct engine paths need the server identity folded into
                # memory here so adapters receive one leading system message.
                # Agent paths build that same identity in BaseAgent; injecting
                # it at both layers duplicates the prompt around memory.
                if not use_server_agent:
                    messages = _ensure_identity_prompt(messages, config)
                ctx_cfg = ContextConfig(
                    top_k=config.memory.context_top_k,
                    min_score=config.memory.context_min_score,
                    max_context_tokens=config.memory.context_max_tokens,
                )
                enriched = inject_context(
                    query_text,
                    messages,
                    memory_backend,
                    config=ctx_cfg,
                    facts=facts,
                )
                # Rebuild after identity/context merging so downstream engine
                # adapters always receive exactly one system message.
                from ultron.server.models import ChatMessage

                new_msgs = []
                for msg in enriched:
                    new_msgs.append(
                        ChatMessage(
                            role=msg.role.value,
                            content=msg.content,
                            name=msg.name,
                            tool_calls=[
                                {
                                    "id": tool_call.id,
                                    "type": "function",
                                    "function": {
                                        "name": tool_call.name,
                                        "arguments": tool_call.arguments,
                                    },
                                }
                                for tool_call in (msg.tool_calls or [])
                            ]
                            or None,
                            tool_call_id=getattr(msg, "tool_call_id", None),
                        )
                    )
                request_body.messages = new_msgs
        except Exception:
            logging.getLogger("ultron.server").debug(
                "Memory context injection failed",
                exc_info=True,
            )

    # Run complexity analysis on the last user message
    complexity_info = None
    query_text_for_complexity = ""
    for m in reversed(request_body.messages):
        if m.role == "user" and m.content:
            query_text_for_complexity = m.content
            break
    if query_text_for_complexity:
        try:
            from ultron.learning.routing.complexity import (
                adjust_tokens_for_model,
                score_complexity,
            )

            cr = score_complexity(query_text_for_complexity)
            suggested = adjust_tokens_for_model(
                cr.suggested_max_tokens,
                model,
            )
            complexity_info = ComplexityInfo(
                score=cr.score,
                tier=cr.tier,
                suggested_max_tokens=suggested,
            )
            # Bump max_tokens when complexity suggests more than what
            # the client requested — never reduce below the request value.
            if suggested > request_body.max_tokens:
                request_body.max_tokens = suggested
        except Exception:
            logging.getLogger("ultron.server").debug(
                "Complexity analysis failed",
                exc_info=True,
            )

    # Apply the thinking level (smart/low/high/max): temperature, token
    # budget and a reasoning directive on the final user turn.
    try:
        from ultron.server.thinking import apply_thinking_level

        apply_thinking_level(request_body)
    except Exception:
        logging.getLogger("ultron.server").debug(
            "Thinking level adjustment failed",
            exc_info=True,
        )

    if code_shortcut is not None:
        code_model, code_msgs = code_shortcut
        code_req = request_body.model_copy(
            update={
                "model": code_model,
                "messages": code_msgs,
                "temperature": min(request_body.temperature, 0.4),
                "max_tokens": max(request_body.max_tokens, 1600),
            }
        )
        bus = getattr(request.app.state, "bus", None)
        if request_body.stream:
            return await _handle_stream(
                engine,
                code_model,
                code_req,
                complexity_info,
                trace_store=getattr(request.app.state, "trace_store", None),
                app_config=config,
                bus=bus,
                memory_service=getattr(request.app.state, "memory_service", None),
            )
        response = await asyncio.to_thread(
            _handle_direct,
            engine,
            code_model,
            code_req,
            bus=bus,
            complexity_info=complexity_info,
            app_config=config,
        )
        _remember_exchange(
            getattr(request.app.state, "memory_service", None),
            query_text_for_complexity,
            response,
            bus=bus,
            source="server.chat",
        )
        return response

    if request_body.stream:
        # When the client passes `tools`, stream the model's raw
        # OpenAI-compat function-calling decision directly from the engine
        # (bypassing the agent) — the streaming mirror of the non-streaming
        # #454 fix. Routing client-supplied tools through a server-side agent
        # would execute the agent's different tool set and drop the raw tool
        # call the caller expects (#414).
        #
        # Without client-supplied tools, keep streaming requests on the
        # configured server agent so its server-side tool loop is available
        # to the desktop UI and other stream:true clients (#735). Fall back to
        # direct token streaming when no tool-bearing agent is configured.
        if request_body.tools:
            return await _handle_stream_tools(
                engine,
                model,
                request_body,
                complexity_info,
                app_config=config,
                bus=getattr(request.app.state, "bus", None),
                memory_service=getattr(request.app.state, "memory_service", None),
            )
        if use_server_agent:
            return await _handle_agent_stream(
                agent,
                model,
                request_body,
                complexity_info,
                trace_store=getattr(request.app.state, "trace_store", None),
                bus=getattr(request.app.state, "bus", None),
                memory_service=getattr(request.app.state, "memory_service", None),
            )
        return await _handle_stream(
            engine,
            model,
            request_body,
            complexity_info,
            trace_store=getattr(request.app.state, "trace_store", None),
            app_config=config,
            bus=getattr(request.app.state, "bus", None),
            memory_service=getattr(request.app.state, "memory_service", None),
        )

    # Non-streaming: use agent if available, otherwise direct engine call.
    #
    # EXCEPTION: when the client explicitly passed `tools`, they're asking
    # for raw OpenAI-compat function-calling — return the model's
    # tool_call decision verbatim. Routing through `_handle_agent` would
    # call `agent.run(input_text)`, which IGNORES `request_body.tools`,
    # runs the agent's own internal tool loop with its own (different)
    # tool spec, and returns only `result.content` — so the model's
    # tool_calls vanish and the user sees a generic acknowledgement
    # (e.g. "Understood. If you have another request...") that the
    # agent's re-prompted LLM produced. See #414.
    #
    # If a future caller needs agent orchestration WITH client-supplied
    # tools (e.g. injecting MCP tools through this endpoint and wanting
    # the agent to execute them), add an explicit opt-in header rather
    # than removing this guard — silent re-routing is what produced #414.
    # ``_handle_agent`` (sync ``agent.run()``) and ``_handle_direct`` (sync
    # ``engine.generate()``) both make blocking upstream calls; run them in a
    # worker thread so a slow/wedged non-streaming request can't stall the
    # event loop and every other concurrent request with it.
    if use_server_agent:
        response = await asyncio.to_thread(
            _handle_agent,
            agent,
            model,
            request_body,
            complexity_info,
            trace_store=getattr(request.app.state, "trace_store", None),
            bus=getattr(request.app.state, "bus", None),
        )
    else:
        bus = getattr(request.app.state, "bus", None)
        response = await asyncio.to_thread(
            _handle_direct,
            engine,
            model,
            request_body,
            bus=bus,
            complexity_info=complexity_info,
            app_config=config,
        )

    # Hand the completed exchange to the background memory service.
    _remember_exchange(
        getattr(request.app.state, "memory_service", None),
        query_text_for_complexity,
        response,
        bus=getattr(request.app.state, "bus", None),
        source="server.chat",
    )
    return response


def _response_content(response) -> str:
    """Extract assistant text from an OpenAI-compatible response object."""
    content = ""
    choices = getattr(response, "choices", None)
    if choices:
        content = getattr(choices[0].message, "content", "") or ""
    return content


def _record_completed_exchange(
    memory_service,
    user_text: str,
    assistant_text: str,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Publish or submit a completed exchange without blocking a reply."""
    if not user_text:
        return
    try:
        if bus is not None:
            from ultron.memory import publish_completed_exchange

            publish_completed_exchange(
                bus,
                user_text,
                assistant_text,
                source=source,
            )
        elif memory_service is not None:
            memory_service.submit(user_text, assistant_text)
    except Exception:  # noqa: BLE001 — memory is best-effort, never fail a reply
        logging.getLogger("ultron.server").debug(
            "Memory submit failed",
            exc_info=True,
        )


def _remember_exchange(
    memory_service,
    user_text: str,
    response,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Record a completed non-streaming exchange."""
    _record_completed_exchange(
        memory_service,
        user_text,
        _response_content(response),
        bus=bus,
        source=source,
    )


def _engine_key_for_model(engine: Any, model: str) -> str | None:
    """Resolve the engine that advertised *model* through wrapper layers."""
    from ultron.engine.multi import MultiEngine
    from ultron.security.guardrails import GuardrailsEngine
    from ultron.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    while current is not None:
        if isinstance(current, MultiEngine):
            return current.engine_key_for(model)
        if isinstance(current, InstrumentedEngine):
            current = current._inner
            continue
        if isinstance(current, GuardrailsEngine):
            current = current._engine
            continue
        engine_id = getattr(current, "engine_id", None)
        return engine_id if isinstance(engine_id, str) else None
    return None


def _local_engine_advertises(
    engine: Any, model: str, *, known_models: set[str] | None = None
) -> bool:
    """Whether a non-cloud engine behind *engine* lists *model* verbatim.

    Local OpenAI-compatible servers such as LM Studio advertise
    ``publisher/model`` IDs (e.g. ``qwen/qwen3-4b-2507``) that look like
    OpenRouter IDs to :func:`~openjarvis.server.cloud_router.is_cloud_model`.
    When a local engine lists the exact ID, it owns the model.
    """
    from ultron.engine.multi import MultiEngine
    from ultron.security.guardrails import GuardrailsEngine
    from ultron.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    mapped_owner = False
    while True:
        if isinstance(current, InstrumentedEngine):
            current = current._inner
        elif isinstance(current, GuardrailsEngine):
            current = current._engine
        elif isinstance(current, MultiEngine):
            key = current.engine_key_for(model)
            current = next((eng for k, eng in current._engines if k == key), None)
            if current is None:
                return False
            mapped_owner = True
        else:
            break
    if getattr(current, "is_cloud", False) is True:
        return False
    if mapped_owner:
        return True
    if known_models is not None:
        return model in known_models
    try:
        return model in current.list_models()
    except Exception:
        logging.getLogger("ultron.server").debug(
            "Local model discovery failed; keeping ambiguous provider IDs local"
        )
        return "/" in model


def _uses_direct_cloud_router(engine: Any, model: str) -> bool:
    """Whether *model* should bypass the configured engine for direct cloud."""
    from ultron.server.cloud_router import get_provider, is_cloud_model

    if not is_cloud_model(model):
        return False
    engine_key = _engine_key_for_model(engine, model)
    if engine_key == "litellm":
        return False
    if engine_key == "nim":
        # Bare org/model IDs belong to the configured NIM backend. Explicit
        # cloud-provider namespaces and native cloud IDs retain their route.
        # Do not make a blocking model-list HTTP request on every chat turn.
        provider = get_provider(model)
        return "/" not in model or model.startswith(f"{provider}/")
    provider = get_provider(model)
    if model.startswith(f"{provider}/"):
        return True
    return not _local_engine_advertises(engine, model)


def _handle_direct(
    engine,
    model: str,
    req: ChatCompletionRequest,
    bus=None,
    complexity_info=None,
    app_config=None,
) -> ChatCompletionResponse:
    """Direct engine call without agent."""
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    kwargs: dict[str, Any] = {}
    if req.tools:
        kwargs["tools"] = req.tools
    if bus:
        from ultron.telemetry.instrumented_engine import InstrumentedEngine
        from ultron.telemetry.wrapper import instrumented_generate

        # `app.state.engine` may already be an InstrumentedEngine (the
        # common case when telemetry is wired in). If we then wrap it
        # with `instrumented_generate`, BOTH layers fire a
        # TELEMETRY_RECORD per call:
        #
        #   - InstrumentedEngine.generate() publishes a FULL record
        #     (energy_joules, GPU stats, token_counting_version, ...).
        #   - instrumented_generate() publishes a BARE record (timing +
        #     tokens only; no energy meter, no version stamp).
        #
        # The doubled count was the dominant driver of the bimodal
        # Wh/token distribution on the public leaderboard.
        #
        # The fix below is NOT "unwrap and call instrumented_generate":
        # that would have replaced "doubled records" with "every
        # request emits only a bare record with no energy / no version",
        # which the leaderboard's `current_methodology_only=True` filter
        # would then drop entirely. Instead, when the engine is already
        # an InstrumentedEngine, skip the wrapper and call `generate`
        # directly — InstrumentedEngine publishes the full per-record
        # event itself with energy + version intact. Only fall back to
        # the lightweight wrapper for engines that aren't already
        # instrumented.
        if isinstance(engine, InstrumentedEngine):
            result = engine.generate(
                messages,
                model=model,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                **kwargs,
            )
        else:
            result = instrumented_generate(
                engine,
                messages,
                model=model,
                bus=bus,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                **kwargs,
            )
    else:
        result = engine.generate(
            messages,
            model=model,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            **kwargs,
        )
    content = result.get("content", "")
    usage = result.get("usage", {})

    choice_msg = ChoiceMessage(role="assistant", content=content)
    # Include tool calls if present
    tool_calls = result.get("tool_calls")
    if tool_calls:
        choice_msg.tool_calls = [
            {
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc.get("name", ""),
                    "arguments": tc.get("arguments", "{}"),
                },
            }
            for tc in tool_calls
        ]

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=choice_msg,
                finish_reason=result.get("finish_reason", "stop"),
            )
        ],
        usage=UsageInfo(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        ),
        complexity=complexity_info,
    )


# _handle_agent runs on a worker thread (via asyncio.to_thread) for both
# the streaming and non-streaming routes, so concurrent requests against
# the same shared agent execute on real OS threads and can genuinely
# interleave. A lock per agent *instance* serializes the
# override-run-restore critical section below so one request's temporary
# `model` override can never be read as another's "original" value (#759).
# Key by object identity rather than by the agent itself: custom agents may be
# unhashable or may not support weak references.  The values are weak so this
# registry retains neither the agent nor an idle lock.  A caller keeps the lock
# alive from lookup through the full override/run/restore critical section.
_agent_model_locks: "weakref.WeakValueDictionary[int, threading.Lock]" = (
    weakref.WeakValueDictionary()
)
_agent_model_locks_guard = threading.Lock()


def _get_agent_model_lock(agent: Any) -> threading.Lock:
    """Return the lock serializing model overrides for *agent*, creating it
    on first use. One lock per agent instance, not global, so unrelated
    agents don't serialize against each other."""
    agent_id = id(agent)
    with _agent_model_locks_guard:
        lock = _agent_model_locks.get(agent_id)
        if lock is None:
            lock = threading.Lock()
            _agent_model_locks[agent_id] = lock
        return lock


def _handle_agent(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
) -> ChatCompletionResponse:
    """Run through agent.

    When *trace_store* is set, the agent run is wrapped in a
    ``TraceCollector`` (mirroring ``system/orchestrator.py``) so every
    completion records a ``Trace`` to ``traces.db``. Previously this endpoint
    called ``agent.run()`` raw, so the server never produced traces:
    ``traces.db`` stayed empty and spec_search's cold-start gate
    (``check_readiness``, min 20 traces) could never open.
    """
    from ultron.agents._stubs import AgentContext

    # Build context from prior messages
    ctx = AgentContext()
    if len(req.messages) > 1:
        prior = _to_messages(req.messages[:-1])
        for m in prior:
            ctx.conversation.add(m)

    # Last message is the input
    input_text = req.messages[-1].content if req.messages else ""

    # Override agent model for this request if the caller specified one.
    # Locked for the full override-run-restore cycle (#759): only the
    # override/restore lines racing wouldn't be enough, since agent.run()
    # itself reads self._model throughout the call.
    with _get_agent_model_lock(agent):
        original_model = agent._model
        if model:
            agent._model = model
        try:
            if trace_store is not None:
                from ultron.traces.collector import TraceCollector

                collector = TraceCollector(agent, store=trace_store, bus=bus)
                result = collector.run(input_text, context=ctx)
            else:
                result = agent.run(input_text, context=ctx)
        finally:
            agent._model = original_model

    usage = UsageInfo(
        prompt_tokens=result.metadata.get("prompt_tokens", 0),
        completion_tokens=result.metadata.get("completion_tokens", 0),
        total_tokens=result.metadata.get("total_tokens", 0),
    )

    # Include audio metadata if the agent produced audio (e.g. morning digest)
    audio_meta = None
    audio_path = result.metadata.get("audio_path", "")
    if audio_path:
        from pathlib import Path

        from ultron.server.models import AudioMeta

        if Path(audio_path).exists():
            audio_meta = AudioMeta(url="/api/digest/audio")

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=ChoiceMessage(
                    role="assistant",
                    content=result.content,
                    audio=audio_meta,
                ),
                finish_reason="stop",
            )
        ],
        usage=usage,
        complexity=complexity_info,
    )


async def _handle_agent_stream(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
    memory_service=None,
):
    """Run the configured agent and return its result as an SSE response.

    Agents own the tool-execution loop, which is synchronous today.  Run that
    loop in a worker thread and stream its final answer once complete.  This
    keeps ``stream:true`` clients (including the desktop UI) on the same agent
    and configured toolkit as non-streaming requests instead of bypassing the
    agent and silently dropping server-side tools.

    Requests that explicitly supply OpenAI ``tools`` continue to use
    ``_handle_stream_tools`` so their raw tool-call deltas are preserved.
    """
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    query_text = ""
    for message in reversed(req.messages):
        if message.role == "user" and message.content:
            query_text = message.content
            break

    async def generate():
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        try:
            response = await asyncio.to_thread(
                _handle_agent,
                agent,
                model,
                req,
                complexity_info,
                trace_store=trace_store,
                bus=bus,
            )
        except Exception as exc:
            logging.getLogger("ultron.server").error(
                "Agent stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"Sorry, an error occurred: {exc}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        content = _response_content(response)
        if content:
            content_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[StreamChoice(delta=DeltaMessage(content=content))],
            )
            yield f"data: {content_chunk.model_dump_json()}\n\n"

        import json as _json

        finish_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(delta=DeltaMessage(), finish_reason="stop"),
            ],
        )
        finish_data = _json.loads(finish_chunk.model_dump_json())
        finish_data["usage"] = response.usage.model_dump()
        if complexity_info is not None:
            finish_data["complexity"] = complexity_info.model_dump()
        yield f"data: {_json.dumps(finish_data)}\n\n"

        _record_completed_exchange(
            memory_service,
            query_text,
            content,
            bus=bus,
            source="server.chat.stream",
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream_tools(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    app_config=None,
    bus=None,
    memory_service=None,
):
    """Stream a raw OpenAI-compat function-calling response via SSE.

    Used when the client passes `tools` together with `stream:true`.  Sources
    tool_calls from ``engine.stream_full()`` (which forwards the tools to the
    backend and parses tool_calls out of the streamed response) and emits them
    as SSE deltas, bypassing the agent entirely.  This is the streaming mirror
    of the non-streaming ``_handle_direct`` tool path.

    Engines without a tool-aware ``stream_full`` override fall back to the
    base-class default (content tokens + a ``stop`` finish_reason, no
    tool_calls) — identical to the prior plain-stream behaviour, so this never
    regresses non-tool-capable engines.
    """
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _m.content
            break

    async def generate():
        full_content = ""
        # Send the role chunk first (OpenAI convention).
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        finish_reason = "stop"
        try:
            async for sc in engine.stream_full(
                messages,
                model=model,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                tools=req.tools,
            ):
                if sc.content:
                    full_content += sc.content
                    content_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[StreamChoice(delta=DeltaMessage(content=sc.content))],
                    )
                    yield f"data: {content_chunk.model_dump_json()}\n\n"
                if sc.tool_calls:
                    tc_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[
                            StreamChoice(delta=DeltaMessage(tool_calls=sc.tool_calls))
                        ],
                    )
                    yield f"data: {tc_chunk.model_dump_json()}\n\n"
                if sc.finish_reason:
                    finish_reason = sc.finish_reason
        except Exception as exc:
            import logging

            logging.getLogger("ultron.server").error(
                "Tool stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"\n\nError during generation: {exc}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(), finish_reason=finish_reason)],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())
        # Tag the finish chunk with the engine label, matching _handle_stream
        # so UI/telemetry consumers see the same field on the tools path.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = telemetry_engine
        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()
        yield f"data: {_json.dumps(finish_dict)}\n\n"
        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    app_config=None,
    bus=None,
    memory_service=None,
):
    """Stream response using SSE format.

    This no-agent fallback streams straight from the engine, bypassing the
    ``TraceCollector``. When *trace_store* is set we accumulate the streamed
    tokens and record a minimal ``Trace`` once the stream completes
    successfully.
    """
    import time

    from ultron.server.cloud_router import stream_cloud, stream_local

    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # Last user message — recorded as the trace query.
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _m.content
            break

    # Route directly to the right backend — bypasses engine routing entirely
    # so broken MultiEngine state can never misdirect requests.
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )

    async def generate():
        started_at = time.time()
        full_content = ""
        # Start with the configured route, then correct it below if the
        # MultiEngine safety path deliberately bypasses that route.
        actual_telemetry_engine = telemetry_engine
        # Send role chunk first
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(role="assistant"),
                )
            ],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        try:
            # Cloud models → direct cloud API (reads keys from disk).
            # Local models → engine.stream() first so mock engines work in
            # tests.  Fall back to stream_local() only when the engine would
            # mis-route the request to a cloud backend (MultiEngine routing
            # confusion), which is detected by checking the routed engine's
            # is_cloud attribute.
            if use_cloud:
                token_iter = stream_cloud(
                    model, messages, req.temperature, req.max_tokens
                )
            else:
                # Use engine.stream() by default (preserves mock-engine
                # compatibility in tests).  Only fall back to stream_local()
                # when a real MultiEngine would mis-route the local model to a
                # cloud backend — detected via isinstance so mocks are not
                # accidentally matched.
                _use_local_fallback = False
                try:
                    from ultron.engine.multi import MultiEngine

                    _inner = getattr(engine, "_inner", engine)
                    if isinstance(_inner, MultiEngine):
                        _routed = _inner._engine_for(model)
                        if _routed is not None and getattr(_routed, "is_cloud", False):
                            _use_local_fallback = True
                except Exception:
                    pass
                if _use_local_fallback:
                    actual_telemetry_engine = "ollama"
                    token_iter = stream_local(
                        model, messages, req.temperature, req.max_tokens
                    )
                else:
                    token_iter = engine.stream(
                        messages,
                        model=model,
                        temperature=req.temperature,
                        max_tokens=req.max_tokens,
                    )
            async for token in token_iter:
                full_content += token
                chunk = ChatCompletionChunk(
                    id=chunk_id,
                    model=model,
                    choices=[
                        StreamChoice(
                            delta=DeltaMessage(content=token),
                        )
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"
        except Exception as exc:
            # Surface errors as a content chunk so the frontend can
            # display them instead of silently failing.
            import logging

            logging.getLogger("ultron.server").error(
                "Stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"\n\nError during generation: {exc}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Record a trace for the completed stream (best-effort; never breaks
        # the response). Mirrors the agent path so streamed chats also
        # populate traces.db.
        if trace_store is not None and full_content:
            from ultron.traces.collector import record_response_trace

            record_response_trace(
                trace_store,
                query=query_text,
                result=full_content,
                model=model,
                engine=actual_telemetry_engine,
                started_at=started_at,
                ended_at=time.time(),
            )

        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )

        # Send finish chunk with usage data if available
        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(),
                    finish_reason="stop",
                )
            ],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())

        # Tag the finish chunk with the backend that actually yielded tokens,
        # including the explicit local fallback around a stale MultiEngine map.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = actual_telemetry_engine

        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()

        yield f"data: {_json.dumps(finish_dict)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/v1/models")
async def list_models(request: Request) -> ModelListResponse:
    """List selectable engine models for the installed-model picker.

    Direct cloud models live in the Cloud Models tab. Models advertised by a
    configured LiteLLM engine remain here because LiteLLM owns their routing
    and may use provider-qualified IDs that resemble OpenRouter IDs.
    """
    from ultron.server.cloud_router import is_cloud_model, list_local_models

    # Prefer engine.list_models() so mock engines work in tests.
    # Filter out direct-cloud model IDs that may appear via MultiEngine, but
    # retain provider-qualified IDs owned by configured engines like LiteLLM or NIM.
    # Fall back to direct Ollama query only when the engine returns nothing.
    engine = request.app.state.engine
    all_ids = await asyncio.to_thread(engine.list_models)
    known_models = set(all_ids)
    model_ids = [
        m
        for m in all_ids
        if not is_cloud_model(m)
        or _engine_key_for_model(engine, m) in ("litellm", "nim")
        or _local_engine_advertises(engine, m, known_models=known_models)
    ]
    if not model_ids:
        model_ids = await list_local_models()

    # Keep embed-only models out of the chat model picker. They still work for
    # memory/retrieval via the embedder path; putting them in /v1/models made
    # the UI auto-select nomic-embed-text and fail every generation with 400.
    model_ids = [m for m in model_ids if not is_embed_only_model(m)]

    # Put the server's configured model first. The web UI auto-selects
    # chatModels[0] when it has no stored preference, so without this the
    # picker lands on whatever the engine happens to list first (e.g. a 1B
    # model) instead of [intelligence] default_model.
    active_model = getattr(request.app.state, "model", "")
    if active_model and active_model in model_ids:
        model_ids = [active_model] + [m for m in model_ids if m != active_model]

    return ModelListResponse(
        data=[
            ModelObject(
                id=mid,
                owned_by=(
                    _engine_key_for_model(engine, mid)
                    if _engine_key_for_model(engine, mid) in ("litellm", "nim")
                    else "openjarvis"
                ),
            )
            for mid in model_ids
        ],
    )


def _unwrap_engines(engine: Any, depth: int = 0) -> list[Any]:
    """Flatten MultiEngine and InstrumentedEngine wrappers into leaf engines."""
    if engine is None or depth > 5:
        return []
    out: list[Any] = [engine]
    inner = getattr(engine, "_inner", None)
    if inner is not None and inner is not engine:
        out.extend(_unwrap_engines(inner, depth + 1))
    wrapped = getattr(engine, "_engine", None)
    if wrapped is not None and wrapped is not engine:
        out.extend(_unwrap_engines(wrapped, depth + 1))
    for item in getattr(engine, "_engines", []) or []:
        sub = item[1] if isinstance(item, (tuple, list)) and len(item) == 2 else item
        out.extend(_unwrap_engines(sub, depth + 1))
    return out


def _ollama_host(app) -> str | None:
    """Find the Ollama backend host, including inside wrapper engines."""
    for eng in _unwrap_engines(getattr(app.state, "engine", None)):
        if (
            getattr(eng, "engine_id", "") == "ollama"
            or "ollama" in type(eng).__name__.lower()
        ):
            host = (
                getattr(eng, "_host", None)
                or getattr(eng, "host", None)
                or getattr(eng, "_default_host", None)
            )
            if host:
                return str(host).rstrip("/")
    # Bundled Ollama fallback (the server itself can always reach it even when
    # browsers cannot, and wrapper engines may not expose the inner Ollama).
    env_host = (os.environ.get("OLLAMA_HOST") or "").strip()
    if env_host:
        return env_host.rstrip("/")
    return "http://127.0.0.1:11434"


def _has_ollama_engine(app) -> bool:
    for eng in _unwrap_engines(getattr(app.state, "engine", None)):
        if (
            getattr(eng, "engine_id", "") == "ollama"
            or "ollama" in type(eng).__name__.lower()
        ):
            return True
    return False


@router.post("/v1/models/pull/start")
async def start_model_pull(request: Request):
    """Queue a model download and return its job (progress via /v1/models/pulls)."""
    from ultron.server import model_pulls

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    raw = str((body or {}).get("model", "") if isinstance(body, dict) else "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="'model' field is required")
    if not _has_ollama_engine(request.app):
        raise HTTPException(
            status_code=501,
            detail="Model pulling is only supported with the Ollama engine",
        )
    try:
        normalized = model_pulls.normalize_model_ref(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    host = _ollama_host(request.app) or "http://127.0.0.1:11434"
    job = await asyncio.to_thread(model_pulls.start_pull, normalized, host)
    return {"status": "ok", "model": job.get("model", normalized), "job": job}


@router.get("/v1/models/pulls")
async def list_model_pulls(request: Request):
    """Recent/active manual model download jobs with live progress."""
    from ultron.server import model_pulls

    jobs = await asyncio.to_thread(model_pulls.list_jobs)
    return {"jobs": jobs}


@router.get("/v1/models/hf/search")
async def search_hf_models(request: Request, q: str = "", category: str = ""):
    """Search Hugging Face GGUF repositories (curated fallback when offline)."""
    from ultron.server import model_pulls

    if category:
        return await asyncio.to_thread(model_pulls.search_hf, q, category)
    return await asyncio.to_thread(model_pulls.search_hf, q)


@router.get("/v1/models/strata/catalog")
async def get_strata_catalog(request: Request, q: str = "", category: str = ""):
    """Read-only Strata model family catalog (MIT-adapted reference)."""
    from ultron.server import strata_catalog

    return await asyncio.to_thread(strata_catalog.catalog, q, category)


@router.get("/v1/models/presets")
async def get_model_presets(request: Request, preset: str = ""):
    """Assistant presets (Gemini Neon, ChatGPT-Astra-6), live HF modules and system fit."""
    from ultron.server import model_presets

    return await asyncio.to_thread(model_presets.recommendations, preset)


@router.get("/v1/models/hf/scan")
async def scan_hf_models(request: Request, refresh: bool = False):
    """Automatic Hugging Face scan: top downloaded and largest GGUF modules."""
    from ultron.server import model_presets

    return await asyncio.to_thread(model_presets.scan_hf, refresh)


@router.post("/v1/models/pull")
async def pull_model(request: Request):
    """Pull / download a model from the Ollama registry."""
    body = await request.json()
    model_name = body.get("model", "").strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="'model' field is required")
    try:
        from ultron.server.model_pulls import normalize_model_ref

        model_name = normalize_model_ref(model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    host = _ollama_host(request.app)
    if host is None:
        raise HTTPException(
            status_code=501,
            detail="Model pulling is only supported with the Ollama engine",
        )

    import httpx as _httpx

    try:
        async with _httpx.AsyncClient(base_url=host, timeout=600.0) as client:
            resp = await client.post(
                "/api/pull",
                json={"name": model_name, "stream": False},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "ok", "model": model_name}


@router.post("/v1/models/preload")
async def preload_model(request: Request):
    """Warm a local Ollama model (keep it loaded) without generating tokens."""
    body = await request.json()
    model_name = str(body.get("model", "")).strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="'model' field is required")

    host = _ollama_host(request.app)
    if host is None:
        # Cloud / custom engines load on first use; nothing to warm here.
        return {"status": "skipped", "model": model_name}

    import httpx as _httpx

    try:
        async with _httpx.AsyncClient(base_url=host, timeout=180.0) as client:
            resp = await client.post(
                "/api/generate",
                json={"model": model_name, "prompt": "", "keep_alive": "30m"},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "ok", "model": model_name}


@router.delete("/v1/models/{model_name:path}")
async def delete_model(model_name: str, request: Request):
    """Delete a model from Ollama."""
    host = _ollama_host(request.app)
    if host is None:
        raise HTTPException(status_code=501, detail="Only supported with Ollama engine")

    import httpx as _httpx

    try:
        async with _httpx.AsyncClient(base_url=host, timeout=30.0) as client:
            resp = await client.request(
                "DELETE",
                "/api/delete",
                json={"name": model_name},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "deleted", "model": model_name}


_CLOUD_KEY_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "MINIMAX_API_KEY",
    "ATLASCLOUD_API_KEY",
)

_OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
_OPENROUTER_MODELS_TTL = 600.0
_OPENROUTER_MODELS_CACHE: dict[str, Any] = {"at": 0.0, "models": [], "source": ""}
_OPENROUTER_FEATURED = (
    "openrouter/auto",
    "openrouter/free",
    "openai/gpt-4o",
    "anthropic/claude-sonnet-4.5",
    "google/gemini-2.5-pro",
    "deepseek/deepseek-r1-0528",
    "meta-llama/llama-3.3-70b-instruct",
    "qwen/qwen3-235b-a22b-2507",
    "mistralai/mistral-large",
)
_OPENROUTER_FALLBACK = (
    ("openrouter/auto", "Auto — OpenRouter picks the best model"),
    ("openrouter/free", "Free — free-tier router"),
    ("openai/gpt-4o", "OpenAI GPT-4o"),
    ("anthropic/claude-sonnet-4.5", "Anthropic Claude Sonnet 4.5"),
    ("google/gemini-2.5-pro", "Google Gemini 2.5 Pro"),
    ("deepseek/deepseek-r1-0528", "DeepSeek R1"),
    ("meta-llama/llama-3.3-70b-instruct", "Meta Llama 3.3 70B Instruct"),
    ("mistralai/mistral-large", "Mistral Large"),
    ("qwen/qwen3-235b-a22b-2507", "Qwen3 235B A22B"),
)


def _cloud_keys_path():
    return get_config_dir() / "cloud-keys.env"


def _read_cloud_keys_file() -> dict[str, str]:
    path = _cloud_keys_path()
    keys: dict[str, str] = {}
    if not path.exists():
        return keys
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        keys[k.strip()] = val
    return keys


def _write_cloud_keys_file(keys: dict[str, str]) -> None:
    path = _cloud_keys_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Cloud provider API keys for Ultron. Local only — never uploaded."]
    for name in sorted(keys):
        value = keys[name]
        if not value:
            continue
        clean = value.replace("\r", "").replace("\n", "")
        lines.append(f"{name}={clean}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _cloud_key_status() -> dict[str, bool]:
    from ultron.server.cloud_router import _load_keys

    loaded = _load_keys()
    names = set(_CLOUD_KEY_NAMES) | {
        name for name in loaded if name.endswith("_API_KEY")
    }
    return {name: bool(loaded.get(name)) for name in sorted(names)}


async def _set_cloud_key(request: Request, key_name: str, value: str) -> dict[str, Any]:
    if key_name not in _CLOUD_KEY_NAMES:
        raise HTTPException(
            status_code=400, detail=f"Unsupported cloud key: {key_name}"
        )
    value = value.strip()
    keys = _read_cloud_keys_file()
    if value:
        keys[key_name] = value
        os.environ[key_name] = value
    else:
        keys.pop(key_name, None)
        os.environ.pop(key_name, None)
    _write_cloud_keys_file(keys)
    reload_result = await _reload_cloud_engine(request, {key_name: value})
    return {
        "status": "ok",
        "key_name": key_name,
        "set": bool(value),
        "cloud": reload_result,
        "keys": _cloud_key_status(),
    }


@router.get("/v1/cloud/keys")
async def get_cloud_keys():
    """Return which cloud provider keys are configured (never the values)."""
    return {"keys": _cloud_key_status()}


@router.post("/v1/cloud/keys")
async def save_cloud_key(request: Request):
    """Save (or remove, when value is empty) a cloud API key locally."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object expected")
    key_name = str(body.get("key_name") or body.get("keyName") or "").strip()
    raw_value = body.get("value", "")
    value = "" if raw_value is None else str(raw_value)
    if not key_name:
        raise HTTPException(status_code=400, detail="'key_name' is required")
    return await _set_cloud_key(request, key_name, value)


@router.delete("/v1/cloud/keys/{key_name}")
async def delete_cloud_key(key_name: str, request: Request):
    return await _set_cloud_key(request, key_name, "")


def _custom_provider_public(
    provider: dict[str, Any], status: dict[str, bool]
) -> dict[str, Any]:
    key_name = provider.get("key_name") or f"CUSTOM_{provider['id'].upper()}_API_KEY"
    return {**provider, "key_name": key_name, "has_key": bool(status.get(key_name))}


def _custom_providers_payload() -> list[dict[str, Any]]:
    from ultron.server import custom_providers

    status = _cloud_key_status()
    return [
        _custom_provider_public(provider, status)
        for provider in custom_providers.list_providers()
    ]


@router.get("/v1/cloud/providers")
async def list_custom_providers():
    """List custom OpenAI-compatible providers (never API key values)."""
    return {"providers": _custom_providers_payload()}


@router.post("/v1/cloud/providers")
async def save_custom_provider(request: Request):
    """Create or update a custom OpenAI-compatible provider."""
    from ultron.server import custom_providers

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object expected")
    try:
        provider = custom_providers.upsert_provider(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    provider_id = provider["id"]
    key_name = custom_providers.key_name_for(provider_id)
    raw_key = body.get("api_key", "")
    api_key = "" if raw_key is None else str(raw_key).strip()
    submitted: dict[str, str] | None = None
    if api_key:
        if any(ch in api_key for ch in ("\r", "\n")):
            raise HTTPException(
                status_code=400, detail="'api_key' contains invalid characters"
            )
        keys = _read_cloud_keys_file()
        keys[key_name] = api_key
        _write_cloud_keys_file(keys)
        os.environ[key_name] = api_key
        submitted = {key_name: api_key}
    elif bool(body.get("clear_key")):
        keys = _read_cloud_keys_file()
        keys.pop(key_name, None)
        _write_cloud_keys_file(keys)
        os.environ.pop(key_name, None)
        submitted = {key_name: ""}

    reload_result = await _reload_cloud_engine(request, submitted)
    providers = _custom_providers_payload()
    return {
        "status": "ok",
        "provider": next((p for p in providers if p["id"] == provider_id), provider),
        "providers": providers,
        "keys": _cloud_key_status(),
        "cloud": reload_result,
    }


@router.delete("/v1/cloud/providers/{provider_id}")
async def delete_custom_provider(provider_id: str, request: Request):
    """Remove a custom provider and delete its locally stored API key."""
    from ultron.server import custom_providers

    provider = custom_providers.get_provider(provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail="Custom provider not found")
    custom_providers.delete_provider(provider_id)
    key_name = custom_providers.key_name_for(provider_id)
    keys = _read_cloud_keys_file()
    keys.pop(key_name, None)
    _write_cloud_keys_file(keys)
    os.environ.pop(key_name, None)
    reload_result = await _reload_cloud_engine(request, {key_name: ""})
    return {
        "status": "deleted",
        "id": provider_id,
        "providers": _custom_providers_payload(),
        "keys": _cloud_key_status(),
        "cloud": reload_result,
    }


def _openrouter_route_id(model_id: str) -> str:
    if model_id.startswith("openrouter/"):
        return model_id
    return f"openrouter/{model_id}"


def _openrouter_price(value: Any) -> float | None:
    try:
        price = float(value) * 1_000_000
    except (TypeError, ValueError):
        return None
    if price < 0 or price != price:
        return None  # OpenRouter uses -1 for dynamic/pricing-not-applicable models
    return round(price, 6)


async def _fetch_openrouter_models_live() -> list[dict[str, Any]]:
    import httpx as _httpx

    from ultron.server.cloud_router import _load_keys

    api_key = _load_keys().get("OPENROUTER_API_KEY", "")
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout = _httpx.Timeout(20.0, connect=6.0)
    async with _httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(_OPENROUTER_MODELS_URL, headers=headers)
        resp.raise_for_status()
        payload = resp.json()
    models: list[dict[str, Any]] = []
    for item in payload.get("data", []) or []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        arch = item.get("architecture") or {}
        outputs = arch.get("output_modalities")
        if outputs is not None and list(outputs) != ["text"]:
            # Skip image/audio/video generators that can't chat, but keep the
            # OpenRouter router meta-models (openrouter/auto etc.) even though
            # OpenRouter advertises image output for them too.
            if not (mid.startswith("openrouter/") and "text" in list(outputs)):
                continue
        pricing = item.get("pricing") or {}
        prompt_price = _openrouter_price(pricing.get("prompt"))
        completion_price = _openrouter_price(pricing.get("completion"))
        request_price = _openrouter_price(pricing.get("request"))
        prices = (prompt_price, completion_price, request_price)
        free = any(p is not None for p in prices) and all((p or 0) == 0 for p in prices)
        models.append(
            {
                "id": mid,
                "model_id": _openrouter_route_id(mid),
                "name": str(item.get("name") or mid),
                "description": str(item.get("description") or "")[:260],
                "context_length": item.get("context_length") or 0,
                "prompt_price": prompt_price,
                "completion_price": completion_price,
                "free": free,
            }
        )
    if not models:
        raise ValueError("OpenRouter returned no chat models")
    order = {mid: i for i, mid in enumerate(_OPENROUTER_FEATURED)}
    models.sort(
        key=lambda m: (
            order.get(m["id"], len(order)),
            m["name"].lower(),
        )
    )
    return models


def _openrouter_fallback_models() -> list[dict[str, Any]]:
    return [
        {
            "id": mid,
            "model_id": _openrouter_route_id(mid),
            "name": label,
            "description": "Built-in fallback entry (live OpenRouter list unavailable).",
            "context_length": 0,
            "prompt_price": None,
            "completion_price": None,
            "free": mid == "openrouter/free",
        }
        for mid, label in _OPENROUTER_FALLBACK
    ]


@router.get("/v1/cloud/openrouter/models")
async def list_openrouter_models(refresh: bool = False):
    """List OpenRouter chat models (live catalog, cached, with offline fallback)."""
    import time as _time

    now = _time.time()
    cache = _OPENROUTER_MODELS_CACHE
    if (
        not refresh
        and cache.get("models")
        and now - float(cache.get("at") or 0) < _OPENROUTER_MODELS_TTL
    ):
        return {
            "models": cache["models"],
            "source": cache.get("source", "openrouter"),
            "cached": True,
            "count": len(cache["models"]),
        }
    warning = ""
    try:
        models = await _fetch_openrouter_models_live()
        source = "openrouter"
    except Exception as exc:
        warning = str(exc)[:200] or exc.__class__.__name__
        if cache.get("models"):
            return {
                "models": cache["models"],
                "source": cache.get("source", "openrouter"),
                "cached": True,
                "count": len(cache["models"]),
                "warning": warning,
            }
        models = _openrouter_fallback_models()
        source = "fallback"
    _OPENROUTER_MODELS_CACHE.update(at=now, models=models, source=source)
    result: dict[str, Any] = {
        "models": models,
        "source": source,
        "cached": False,
        "count": len(models),
    }
    if warning:
        result["warning"] = warning
    return result


async def _reload_cloud_engine(
    request: Request, submitted_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    """Reload cloud keys and (re-)initialize the cloud engine."""
    if submitted_keys is not None:
        for key, value in submitted_keys.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
    else:
        # Compatibility fallback for non-desktop/manual configurations.
        for key, value in _read_cloud_keys_file().items():
            if value:
                os.environ[key] = value

    # Try to build a fresh CloudEngine.
    try:
        from ultron.engine.cloud import CloudEngine
        from ultron.engine.multi import MultiEngine

        cloud = CloudEngine()
        if not cloud.health():
            return {
                "status": "no_cloud",
                "message": "No cloud models available (check API keys)",
            }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    # Locate the innermost engine, working through InstrumentedEngine layers.
    outer = request.app.state.engine
    inner = getattr(outer, "_inner", outer)

    if isinstance(inner, MultiEngine):
        # Replace or insert the cloud entry in the existing MultiEngine.
        new_engines = [(k, e) for k, e in inner._engines if k != "cloud"]
        new_engines.append(("cloud", cloud))
        inner._engines = new_engines
        inner._refresh_map()
    else:
        # Wrap the existing engine (which may be security-wrapped) with a new
        # MultiEngine that includes the cloud engine.
        engine_name = getattr(request.app.state, "engine_name", "local")
        new_multi = MultiEngine([(engine_name, inner), ("cloud", cloud)])
        if hasattr(outer, "_inner"):
            outer._inner = new_multi
        else:
            request.app.state.engine = new_multi
        request.app.state.engine_name = "multi"

    return {"status": "ok", "message": "Cloud engine reloaded"}


@router.post("/v1/cloud/reload")
async def reload_cloud_engine(request: Request):
    """Hot-reload cloud API keys and (re-)initialize the cloud engine.

    Called by the desktop app immediately after the user saves a cloud API
    key so that cloud models become available without a full app restart.
    """
    submitted_keys: dict[str, str] | None = None
    try:
        body = await request.json()
        raw_keys = body.get("keys") if isinstance(body, dict) else None
        if isinstance(raw_keys, dict):
            submitted_keys = {
                str(k): str(v)
                for k, v in raw_keys.items()
                if str(k).endswith("_API_KEY")
            }
    except Exception:
        submitted_keys = None

    return await _reload_cloud_engine(request, submitted_keys)


@router.get("/v1/savings")
async def savings(request: Request):
    """Return savings summary compared to cloud providers.

    Only includes telemetry from the current server session so that
    counters start at zero each time a new model + agent is launched.
    """
    from ultron.core.config import DEFAULT_CONFIG_DIR
    from ultron.server.savings import compute_savings, savings_to_dict
    from ultron.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        empty = compute_savings(0, 0, 0)
        return savings_to_dict(empty)

    session_start = getattr(request.app.state, "session_start", None)

    agg = TelemetryAggregator(db_path)
    try:
        # current_methodology_only excludes pre-fix legacy rows from
        # the leaderboard's per-token efficiency numerator/denominator
        # — see the comment on _time_filter for the bimodal-Wh/token
        # background.
        summary = agg.summary(since=session_start, current_methodology_only=True)
        # Exclude cloud model tokens from savings — only local
        # inference counts toward cost savings.
        _cloud_prefixes = (
            "gpt-",
            "o1-",
            "o3-",
            "o4-",
            "claude-",
            "gemini-",
            "openrouter/",
            "atlascloud/",
            "MiniMax-",
            "custom/",
        )
        local_models = [
            m
            for m in summary.per_model
            if not any(m.model_id.startswith(p) for p in _cloud_prefixes)
        ]
        result = compute_savings(
            prompt_tokens=sum(m.prompt_tokens for m in local_models),
            completion_tokens=sum(m.completion_tokens for m in local_models),
            total_calls=sum(m.call_count for m in local_models),
            session_start=session_start if session_start else 0.0,
            prompt_tokens_evaluated=sum(
                m.prompt_tokens_evaluated for m in local_models
            ),
        )
        return savings_to_dict(result)
    finally:
        agg.close()


@router.post("/v1/telemetry/reset")
async def reset_telemetry():
    """Clear all stored telemetry records.

    Useful after updating token-counting methodology — clears
    historical records that were computed under the old rules so
    that the savings dashboard and leaderboard submissions start
    fresh with corrected values.
    """
    from ultron.core.config import DEFAULT_CONFIG_DIR
    from ultron.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        return {"status": "ok", "records_cleared": 0}

    agg = TelemetryAggregator(db_path)
    try:
        count = agg.clear()
    finally:
        agg.close()
    return {"status": "ok", "records_cleared": count}


@router.get("/v1/info")
async def server_info(request: Request):
    """Return server configuration: model, agent, engine."""
    agent = getattr(request.app.state, "agent", None)
    agent_id = getattr(agent, "agent_id", None) if agent else None
    # Fall back to configured agent name if agent didn't instantiate
    if agent_id is None:
        agent_id = getattr(request.app.state, "agent_name", None)
    return {
        "model": getattr(request.app.state, "model", ""),
        "agent": agent_id,
        "engine": getattr(request.app.state, "engine_name", ""),
    }


@router.get("/health")
async def health(request: Request):
    """Health check endpoint."""
    engine = request.app.state.engine
    healthy = engine.health()
    if not healthy:
        raise HTTPException(status_code=503, detail="Engine unhealthy")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Channel endpoints
# ---------------------------------------------------------------------------


@router.get("/v1/channels")
async def list_channels(request: Request):
    """List available messaging channels."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"channels": [], "message": "Channel bridge not configured"}
    channels = bridge.list_channels()
    return {"channels": channels, "status": bridge.status().value}


@router.post("/v1/channels/send")
async def channel_send(request: Request):
    """Send a message to a channel."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="Channel bridge not configured")

    body = await request.json()
    channel_name = body.get("channel", "")
    content = body.get("content", "")
    conversation_id = body.get("conversation_id", "")

    if not channel_name or not content:
        raise HTTPException(
            status_code=400,
            detail="'channel' and 'content' are required",
        )

    ok = bridge.send(channel_name, content, conversation_id=conversation_id)
    if not ok:
        raise HTTPException(status_code=502, detail="Failed to send message")
    return {"status": "sent", "channel": channel_name}


@router.get("/v1/channels/status")
async def channel_status(request: Request):
    """Return channel bridge connection status."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"status": "not_configured"}
    return {"status": bridge.status().value}


# ---------------------------------------------------------------------------
# Security scan endpoint
# ---------------------------------------------------------------------------


@router.get("/v1/security/scan")
async def security_scan():
    """Run a read-only security environment audit and return findings."""
    from ultron.cli.scan_cmd import PrivacyScanner

    scanner = PrivacyScanner()
    results = await asyncio.to_thread(scanner.run_all)
    return {
        "has_warnings": any(r.status == "warn" for r in results),
        "has_failures": any(r.status == "fail" for r in results),
        "findings": [
            {
                "name": r.name,
                "status": r.status,
                "message": r.message,
                "platform": r.platform,
            }
            for r in results
        ],
    }


__all__ = ["router"]

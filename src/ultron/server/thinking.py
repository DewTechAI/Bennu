"""Thinking levels (smart / low / high / max) for chat completions.

The request field ``thinking_level`` adjusts temperature, token budget and a
reasoning directive on the final user turn. ``smart`` picks a level from the
task text so simple chat stays fast while coding, math and multi-step tasks
get more room to think. Native Ollama ``think`` stays disabled (its thinking
tokens are hidden from ``content`` and can empty a reply); the directive works
across local and cloud engines.
"""

from __future__ import annotations

import re
from typing import Any

THINKING_LEVELS = ("smart", "low", "high", "max")

_DIRECTIVES = {
    "low": "",
    "high": (
        "Think carefully before answering. Work through the problem step by "
        "step internally, check your reasoning, then give a clear final answer."
    ),
    "max": (
        "Think very deeply before answering. Break the problem into parts, "
        "check every assumption, verify logic and edge cases, and compare "
        "alternatives if useful. Then give your most accurate, well-checked "
        "final answer with the reasoning summarized."
    ),
}

_SIMPLE_RE = re.compile(
    r"^(?:hi|hello|hey|yo|thanks|thank you|ok|okay|yes|no|"
    r"good (?:morning|afternoon|evening)|how are you|what'?s up)[\s!.,?]*$",
    re.I,
)
_HIGH_RE = re.compile(
    r"```|"
    r"\b(?:code|coding|program|script|function|class|debug|bug|error|fix|"
    r"refactor|implement|algorithm|compile|regex|sql|api|python|javascript|"
    r"typescript|react|css|html|rust|java|c\+\+|explain|calculate|compute|"
    r"solve|equation|math|analy[sz]e|compare|contrast|plan|strategy|design|"
    r"research|summari[sz]e|summary|report|essay|outline)\b|"
    r"\b(?:write|build|create|develop)\b.*\b(?:app|website|site|script|"
    r"program|function|class|api|server|tool|game|page|component)\b",
    re.I,
)
_MAX_RE = re.compile(
    r"\b(?:prove|theorem|derivation|step[- ]by[- ]step|architecture|"
    r"distributed|optimi[sz]e|optimi[sz]ation|complexity|trade[- ]?offs?|"
    r"comprehensive|in[- ]depth|detailed (?:plan|analysis|guide)|"
    r"all edge cases)\b",
    re.I,
)


def classify_task(text: str) -> str:
    """Pick high/low/max for a ``smart`` request from the user's text."""
    t = str(text or "").strip()
    if not t:
        return "low"
    if len(t) <= 60 and _SIMPLE_RE.match(t):
        return "low"
    if len(t) <= 80 and re.match(
        r"^(?:what|who|when|where|which)\s+(?:is|are|was|were)\s+.+\?$", t, re.I
    ):
        return "low"
    score = 0
    if "```" in t:
        score += 2
    if len(_HIGH_RE.findall(t)) >= 1:
        score += 2
    if _MAX_RE.search(t):
        score += 4
    if len(t) > 600:
        score += 2
    elif len(t) > 220:
        score += 1
    if t.count("?") >= 2:
        score += 1
    if re.search(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+\S", t):
        score += 1
    if score >= 4:
        return "max"
    if score >= 2 or len(t) >= 120:
        return "high"
    return "low"


def resolve_level(level: str | None, text: str = "") -> str | None:
    """Return ``low``/``high``/``max`` or None when no valid level is set."""
    key = str(level or "").strip().lower()
    if key not in THINKING_LEVELS:
        return None
    if key == "smart":
        return classify_task(text)
    return key


def adjust_params(level: str, temperature: float, max_tokens: int) -> tuple[float, int]:
    if level == "high":
        return (
            min(temperature, 0.5),
            min(16384, max(max_tokens, round(max_tokens * 1.5), 2048)),
        )
    if level == "max":
        return (
            min(temperature, 0.3),
            min(32768, max(max_tokens * 2, 4096)),
        )
    return temperature, max_tokens


def apply_thinking_level(req: Any) -> dict[str, Any]:
    """Mutate a ChatCompletionRequest in place for its thinking level.

    Returns ``{"requested", "level", "temperature", "max_tokens", "applied"}``.
    Unknown/empty levels leave the request untouched.
    """
    requested = str(getattr(req, "thinking_level", "") or "").strip().lower()
    base = {
        "requested": requested,
        "level": None,
        "temperature": getattr(req, "temperature", 0.7),
        "max_tokens": getattr(req, "max_tokens", 1024),
        "applied": False,
    }
    if requested not in THINKING_LEVELS:
        return base

    last_user = None
    for message in reversed(getattr(req, "messages", []) or []):
        if getattr(message, "role", "") == "user":
            text = str(getattr(message, "content", "") or "")
            if text.strip():
                last_user = message
                break
    source_text = (
        str(getattr(last_user, "content", "") or "") if last_user is not None else ""
    )
    level = resolve_level(requested, source_text)
    if level is None:
        return base

    req.temperature, req.max_tokens = adjust_params(
        level,
        float(getattr(req, "temperature", 0.7)),
        int(getattr(req, "max_tokens", 1024)),
    )
    directive = _DIRECTIVES.get(level, "")
    if directive and last_user is not None:
        content = str(getattr(last_user, "content", "") or "").rstrip()
        last_user.content = f"{content}\n\n(Reasoning guidance: {directive})"
    return {
        "requested": requested,
        "level": level,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "applied": True,
    }

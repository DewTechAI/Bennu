"""Bennu's dependency-free, deliberately restricted Freefall command adapter.

Adapted grammar/value contracts from Freefall commands.py and instant.py at
https://github.com/walidboulanouar/freefall
commit 4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee. This is not the upstream
Brain or SafetyGate. Linux policy and execution are implemented separately.
Unknown lines fail closed; drawing, held input, element IDs and code execution
are not supported. A parsed command is NEVER permission to execute it.

MIT License

Copyright (c) 2026 Freefall contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

MAX_STEPS = 12
MAX_OUTPUT = 12_000
MAX_TYPE_CHARS = 2_000
_PREFIX = re.compile(r"^\s*(?:[-*•>]\s+|\d+[.)]\s+)?")
_SMART = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_STRING = {"open": 200, "type": MAX_TYPE_CHARS, "say": 500, "done": 500, "note": 500}
_COUNTS = {"move": 2, "click": 2, "double": 2, "drag": 4, "scroll": 4}


@dataclass(frozen=True)
class Command:
    verb: str
    args: dict[str, Any]
    raw: str


@dataclass(frozen=True)
class Rejected:
    raw: str
    reason: str


def quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _string(text: str) -> str:
    # Accept single quotes as upstream does; never evaluate expressions.
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1]
    value = json.loads(text)
    if not isinstance(value, str):
        raise ValueError("Expected quoted text")
    return value


def parse_line(
    line: str, *, width: int = 8192, height: int = 8192
) -> Command | Rejected | None:
    raw = _PREFIX.sub("", line.strip()).strip()
    if not raw or raw.startswith("```"):
        return None
    raw = raw.strip("`").translate(_SMART)
    if len(raw) > 4096:
        return Rejected(raw[:80], "Command is too long")
    parts = raw.split(maxsplit=1)
    verb, rest = parts[0].lower(), parts[1].strip() if len(parts) > 1 else ""
    verb = {
        "doubleclick": "double",
        "hotkey": "press",
        "finish": "done",
        "write": "type",
    }.get(verb, verb)
    try:
        if verb in _STRING:
            text = _string(rest)
            if not text.strip() or len(text) > _STRING[verb] or "\x00" in text:
                raise ValueError("Empty, oversized or invalid text")
            if verb == "open" and any(ord(c) < 32 for c in text):
                raise ValueError("App/URL must be one line")
            return Command(verb, {"text": text}, f"{verb} {quote(text)}")
        if verb == "point" and rest.startswith(('"', "'")):
            text = _string(rest)
            if not text.strip() or len(text) > 200:
                raise ValueError("Invalid target label")
            return Command(verb, {"text": text}, f"point {quote(text)}")
        if verb == "press":
            keys = rest.lower().split("+")
            if not 1 <= len(keys) <= 4 or any(
                not re.fullmatch(r"[a-z0-9_-]{1,20}", k) for k in keys
            ):
                raise ValueError(
                    "Use a key or key+key chord; element IDs are unsupported"
                )
            return Command(verb, {"keys": keys}, "press " + "+".join(keys))
        if verb == "wait":
            ms = int(rest)
            if not 0 <= ms <= 10_000:
                raise ValueError("Wait must be 0–10000 ms")
            return Command(verb, {"ms": ms}, f"wait {ms}")
        if verb in _COUNTS or verb == "point":
            values = rest.replace(",", " ").split()
            button = "left"
            if verb == "click" and values and values[-1] in {"left", "right", "middle"}:
                button = values.pop()
            if len(values) != _COUNTS.get(verb, 2):
                raise ValueError("Wrong coordinate count")
            if any(not re.fullmatch(r"-?\d{1,5}", v) for v in values):
                raise ValueError("Coordinates must be integers")
            nums = [int(v) for v in values]
            points = nums[:4] if verb == "drag" else nums[:2]
            for i in range(0, len(points), 2):
                if not (0 <= points[i] < width and 0 <= points[i + 1] < height):
                    raise ValueError("Point outside screenshot bounds")
            if verb == "scroll" and any(abs(v) > 4000 for v in nums[2:]):
                raise ValueError("Scroll exceeds limit")
            args: dict[str, Any] = {"coords": nums}
            suffix = ""
            if verb == "click":
                args["button"] = button
                suffix = f" {button}" if button != "left" else ""
            return Command(verb, args, verb + " " + " ".join(map(str, nums)) + suffix)
        raise ValueError("Unsupported command; use guidance instead")
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return Rejected(raw[:4096], str(exc))


class LineParser:
    """Incremental parsing for compatibility; consumers must still stage a plan."""

    def __init__(self, *, width: int = 8192, height: int = 8192):
        self.buffer = ""
        self.total = 0
        self.width, self.height = width, height

    def feed(self, chunk: str) -> list[Command | Rejected]:
        self.total += len(chunk)
        if self.total > MAX_OUTPUT:
            raise ValueError("Plan exceeds output limit")
        self.buffer += chunk
        out: list[Command | Rejected] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            result = parse_line(line, width=self.width, height=self.height)
            if result is not None:
                out.append(result)
        return out

    def flush(self) -> list[Command | Rejected]:
        result = parse_line(self.buffer, width=self.width, height=self.height)
        self.buffer = ""
        return [] if result is None else [result]


def parse_all(text: str, *, width: int = 8192, height: int = 8192) -> list[Command]:
    parser = LineParser(width=width, height=height)
    lines = parser.feed(text) + parser.flush()
    if not lines or len(lines) > MAX_STEPS:
        raise ValueError(f"A plan must contain 1–{MAX_STEPS} commands")
    rejected = next((line for line in lines if isinstance(line, Rejected)), None)
    if rejected:
        raise ValueError(f"Invalid plan: {rejected.reason}")
    return [line for line in lines if isinstance(line, Command)]


def instant(text: str) -> str | None:
    """Only an unambiguous single intent may bypass model planning."""
    text = re.sub(r"^\s*(?:please\s+)?", "", text, flags=re.I).strip()
    if re.search(r"\b(?:and then|then|and also|followed by)\b|[\r\n]", text, re.I):
        return None
    if re.match(r"^(?:open|launch)\s+", text, re.I):
        target = (
            re.sub(r"^(?:open|launch)\s+", "", text, flags=re.I).strip().rstrip(".")
        )
        if " and " not in target.lower() and 0 < len(target) <= 200:
            return "open " + quote(target.strip("\"'"))
    search = re.match(
        r"^(?:search(?:\s+(?:the\s+)?(?:web|google|internet|online))?|google)\s+(?:for\s+)?(.+)$",
        text,
        re.I,
    )
    if search:
        query = search.group(1).strip().rstrip(".")
        if query and not re.search(r"[\r\n]", query):
            url = "https://www.google.com/search?q=" + quote_plus(query)
            if len(url) <= 190:
                return "open " + quote(url)
    if re.match(r"^type\s+", text, re.I):
        target = re.sub(r"^type\s+", "", text, flags=re.I)
        if 0 < len(target) <= MAX_TYPE_CHARS:
            return "type " + quote(target.strip("\"'"))
    return None

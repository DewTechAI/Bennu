"""Local assistant preferences shared by the HUD, Chat and tools.

Stored as a small JSON file under ``~/.config/ultron`` (override with
``ULTRON_CONFIG_DIR``) so the name and permission gates survive restarts and
are never sent anywhere:

- ``name``: what the assistant calls itself (default ``Bennu``). Used in
  system prompts, the voice HUD, wake word and notifications.
- ``online_messaging``: ``ask`` (default; confirm each Telegram/email/iMessage
  send), ``allow`` (send without asking) or ``block`` (never send online).
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

DEFAULT_NAME = "Bennu"
_ONLINE_MODES = ("ask", "allow", "block")
_NAME_CLEAN = re.compile(r"[^\w .'\-]", re.UNICODE)
_LOCK = threading.Lock()


def _path() -> Path:
    root = Path(os.environ.get("ULTRON_CONFIG_DIR", "~/.config/ultron")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root / "assistant.json"


def _clean_name(value: Any) -> str:
    name = _NAME_CLEAN.sub("", str(value or ""))
    name = re.sub(r"\s+", " ", name).strip()[:32]
    return name or DEFAULT_NAME


def load() -> dict[str, Any]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    mode = str(data.get("online_messaging") or "ask").strip().lower()
    if mode not in _ONLINE_MODES:
        mode = "ask"
    return {
        "name": _clean_name(data.get("name")),
        "online_messaging": mode,
    }


def save(
    *,
    name: str | None = None,
    online_messaging: str | None = None,
) -> dict[str, Any]:
    with _LOCK:
        data = load()
        if name is not None:
            data["name"] = _clean_name(name)
        if online_messaging is not None:
            mode = str(online_messaging).strip().lower()
            if mode not in _ONLINE_MODES:
                raise ValueError("online_messaging must be ask, allow or block")
            data["online_messaging"] = mode
        p = _path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        tmp.replace(p)
        return data


def assistant_name() -> str:
    return str(load()["name"])


def online_messaging_mode() -> str:
    return str(load()["online_messaging"])


def named(text: str) -> str:
    """Swap the default name for the configured one in a prompt or message."""
    name = assistant_name()
    if not text or name == "Ultron":
        return text
    return re.sub(r"\bUltron\b", name, text)


__all__ = [
    "DEFAULT_NAME",
    "assistant_name",
    "load",
    "named",
    "online_messaging_mode",
    "save",
]

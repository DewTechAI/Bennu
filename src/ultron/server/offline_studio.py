"""Ultron Offline Studio: coding, typing and messaging for the local brain.

One module that lets the offline assistant do the everyday "ChatGPT-like"
work on the laptop without any cloud service:

- ``write_code``  save generated code into ``~/UltronWorkspace`` (or a visible
  folder in the user's home). Overwrites ask for confirmation first.
- ``run_code``    run a command/script in the workspace (always confirmed).
- ``type_text``   type into the focused window. Uses wtype/ydotool when
  installed, xdotool on X11/XWayland windows, and otherwise copies the text
  to the clipboard (GNOME Wayland blocks synthetic keystrokes from apps).
- ``send_message`` desktop notification offline; Telegram or Gmail when those
  credentials are configured (external sends are confirmed first).

Same interface/approval model as linux_control.py: read-only/low-risk actions
run directly, risky or external ones return ``{"confirm": ...}`` and are run
by ``execute()`` only after the user says yes.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ultron.server import assistant_prefs

logger = logging.getLogger(__name__)

WORKSPACE = (
    Path(os.environ.get("ULTRON_WORKSPACE", "~/UltronWorkspace")).expanduser().resolve()
)


def _fn(
    name: str,
    desc: str,
    props: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {},
                **({"required": required} if required else {}),
            },
        },
    }


_S = {"type": "string"}

TOOLS = [
    _fn(
        "write_code",
        "Save code to a file in the user's UltronWorkspace (or a visible folder under home). "
        "Relative paths are relative to ~/UltronWorkspace. Overwriting an existing file asks first.",
        {"path": _S, "content": _S, "language": _S},
        ["content"],
    ),
    _fn(
        "run_code",
        "Run a shell command or script inside ~/UltronWorkspace (e.g. 'python3 hello.py'). "
        "Always asks the user to confirm before running.",
        {"command": _S},
        ["command"],
    ),
    _fn(
        "type_text",
        "Type text into whatever window is focused on the user's desktop. If the desktop blocks "
        "synthetic typing (GNOME Wayland) the text is copied to the clipboard for a Ctrl+V paste.",
        {"text": _S},
        ["text"],
    ),
    _fn(
        "send_message",
        "Send a message for the user: desktop notification offline by default, or Telegram / Gmail "
        "when configured (follows Settings → Permissions: ask first, allow, or block). 'to' is a recipient name, chat id or email.",
        {"to": _S, "text": _S, "channel": _S},
        ["text"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}

_LANG_EXT = {
    "python": ".py",
    "py": ".py",
    "javascript": ".js",
    "js": ".js",
    "typescript": ".ts",
    "ts": ".ts",
    "tsx": ".tsx",
    "jsx": ".jsx",
    "html": ".html",
    "css": ".css",
    "json": ".json",
    "sql": ".sql",
    "bash": ".sh",
    "shell": ".sh",
    "sh": ".sh",
    "java": ".java",
    "c": ".c",
    "cpp": ".cpp",
    "c++": ".cpp",
    "go": ".go",
    "rust": ".rs",
    "rs": ".rs",
    "markdown": ".md",
    "md": ".md",
}


def _show(path: Path) -> str:
    try:
        return str(path).replace(str(Path.home()), "~", 1)
    except Exception:
        return str(path)


def _slug(text: str, limit: int = 28) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    skip = {
        "write",
        "create",
        "make",
        "build",
        "generate",
        "implement",
        "code",
        "python",
        "javascript",
        "script",
        "program",
        "ultron",
        "please",
        "that",
        "this",
        "with",
        "using",
        "for",
        "and",
        "the",
        "a",
        "an",
        "to",
        "in",
        "of",
    }
    keep = [w for w in words if w not in skip][:4] or ["code"]
    return "_".join(keep)[:limit].strip("_") or "code"


def _safe_path(raw: str, language: str = "", fallback: str = "") -> Path:
    """Resolve a write target; only workspace or visible folders in home."""
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    name = str(raw or "").strip().strip('"').strip("'")
    ext = _LANG_EXT.get((language or "").strip().lower(), "")
    if not name:
        stem = _slug(fallback or "code")
        stamp = time.strftime("%H%M%S")
        name = f"{stem}_{stamp}{ext or '.py'}"
    p = Path(name).expanduser()
    if not p.is_absolute():
        p = WORKSPACE / p
    p = p.resolve()
    if p.exists() and p.is_dir():
        raise ValueError("that path is a folder, not a file")
    home = Path.home().resolve()
    if not (p == home or home in p.parents):
        raise ValueError("I can only write files inside your home folder")
    rel = p.relative_to(home) if home in p.parents else Path()
    if p != WORKSPACE and WORKSPACE not in p.parents:
        # Outside the workspace: refuse hidden/sensitive folders (.ssh, .config, ...)
        if any(part.startswith(".") for part in rel.parts):
            raise ValueError("I won't write into hidden or system folders")
    if not p.suffix and ext:
        p = p.with_suffix(ext)
    return p


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if content.endswith("\n") else content + "\n"
    path.write_text(text, encoding="utf-8")


def _lines(text: str) -> int:
    return len(text.strip().splitlines()) or 1


def save_code(said: str, code: str, language: str = "") -> str:
    """Save a generated code block (used by the brain's offline coding path)."""
    m = re.search(
        r"([\w.-]+\.(?:py|js|jsx|ts|tsx|html|css|json|sql|sh|java|c|cpp|go|rs|md))\b",
        said or "",
        re.I,
    )
    raw = m.group(1) if m else ""
    p = _safe_path(raw, language, fallback=said)
    _write(p, code)
    return _show(p)


# -- typing ---------------------------------------------------------------------


def _set_clipboard(text: str) -> bool:
    for cmd in (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard", "-i"],
    ):
        if not shutil.which(cmd[0]):
            continue
        try:
            # xclip forks a daemon that keeps stdout/stderr open; don't capture
            # them (subprocess.run would wait until the timeout even though the
            # clipboard was set) and detach the helper from our session.
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                start_new_session=True,
                env=os.environ.copy(),
            )
            p.communicate(input=text, timeout=5)
            if p.returncode == 0:
                return True
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
            continue
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if ps:
        try:
            r = subprocess.run(
                [
                    ps,
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
                ],
                input=text,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if r.returncode == 0:
                return True
        except Exception:
            pass
    return False


def _type_text(text: str) -> str:
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")

    if shutil.which("wtype"):
        try:
            r = subprocess.run(
                ["wtype", "--", text],
                capture_output=True,
                text=True,
                timeout=20,
                env=env,
            )
            if r.returncode == 0:
                return f"Typed {len(text)} characters into the active window."
        except Exception:
            pass

    if shutil.which("ydotool"):
        try:
            r = subprocess.run(
                ["ydotool", "type", "--", text],
                capture_output=True,
                text=True,
                timeout=20,
                env=env,
            )
            if r.returncode == 0:
                return f"Typed {len(text)} characters into the active window."
        except Exception:
            pass

    # X11 / XWayland focused window? On GNOME Wayland xdotool cannot see which
    # Wayland window is focused, so synthetic keys could land in a stale X11
    # window; use the clipboard fallback there instead of guessing.
    on_wayland = (
        bool(env.get("WAYLAND_DISPLAY")) or env.get("XDG_SESSION_TYPE") == "wayland"
    )
    if not on_wayland and shutil.which("xdotool") and env.get("DISPLAY"):
        focused = ""
        try:
            r = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowname"],
                capture_output=True,
                text=True,
                timeout=3,
                env=env,
            )
            focused = (r.stdout or "").strip()
        except Exception:
            focused = ""
        if focused and "guard window" not in focused.lower():
            try:
                r = subprocess.run(
                    [
                        "xdotool",
                        "type",
                        "--delay",
                        "12",
                        "--clearmodifiers",
                        "--",
                        text,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env=env,
                )
                if r.returncode == 0:
                    return f"Typed {len(text)} characters into {focused}."
            except Exception:
                pass

    if _set_clipboard(text):
        return (
            "This desktop doesn't let apps type into other windows directly, so I copied the "
            "text to your clipboard — press Ctrl+V to paste it."
        )
    return (
        "I couldn't type into the active window or reach the clipboard on this desktop."
    )


# -- messaging ------------------------------------------------------------------


def _notify(title: str, text: str) -> bool:
    if not shutil.which("notify-send"):
        return False
    try:
        r = subprocess.run(
            ["notify-send", "-a", assistant_prefs.assistant_name(), title, text],
            capture_output=True,
            text=True,
            timeout=5,
            env=os.environ.copy(),
        )
        return r.returncode == 0
    except Exception:
        return False


def _email_ready() -> bool:
    return bool(
        os.environ.get("GMAIL_ADDRESS", "").strip()
        and os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    )


def _telegram_token() -> str:
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()


def _telegram_chat(to: str) -> str:
    if re.fullmatch(r"-?\d+", to or ""):
        return to
    return os.environ.get("ULTRON_TELEGRAM_CHAT_ID", "").strip()


def _send_telegram(chat: str, text: str) -> str:
    import httpx

    r = httpx.post(
        f"https://api.telegram.org/bot{_telegram_token()}/sendMessage",
        json={"chat_id": chat, "text": text},
        timeout=20,
    )
    r.raise_for_status()
    return "Sent the Telegram message."


# -- dispatch -------------------------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    """Run a tool. Returns a result or {"confirm": ..., "action": ..., "args": ...}."""
    from ultron.server.assistant_tools import _asked

    if name == "write_code":
        content = str(args.get("content") or "")
        if not content.strip():
            return "No code was given to write."
        try:
            p = _safe_path(
                str(args.get("path") or ""),
                str(args.get("language") or ""),
                fallback=said,
            )
        except ValueError as exc:
            return f"I can't write that file: {exc}."
        if p.exists():
            try:
                if p.read_text(encoding="utf-8", errors="replace").rstrip(
                    "\n"
                ) == content.rstrip("\n"):
                    return f"{_show(p)} already has that exact code ({_lines(content)} lines)."
            except Exception:
                pass
            return {
                "confirm": f"{_show(p)} already exists. Say yes to overwrite it with the new code, or cancel.",
                "action": "write_code",
                "args": {"path": str(p), "content": content},
            }
        _write(p, content)
        return f"Saved {_show(p)} ({_lines(content)} lines)."

    if name == "run_code":
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return "Nothing to run."
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        return {
            "confirm": f"I'm about to run this in {_show(WORKSPACE)}:\n{cmd[:300]}\n"
            "Say yes to run it, or cancel.",
            "action": "run_code",
            "args": {"command": cmd},
        }

    if name == "type_text":
        text = str(args.get("text") or "")
        if not text:
            return "Nothing to type."
        if not _asked(said, r"\b(type|typing|enter|write|fill|input)\b"):
            return "Only type into the active window when the user asks."
        return _type_text(text)

    if name == "send_message":
        text = str(args.get("text") or "").strip()
        to = str(args.get("to") or "").strip()
        channel = str(args.get("channel") or "auto").strip().lower()
        if not text:
            return "Nothing to send."
        if not _asked(
            said,
            r"\b(send|message|text|notify|tell|email|mail|telegram|whatsapp|sms|dm|ping)\b",
        ):
            return "Only send messages when the user asks."

        if channel in ("email", "gmail") or (
            channel == "auto" and "@" in to and _email_ready()
        ):
            if assistant_prefs.online_messaging_mode() == "block":
                return (
                    "Online messaging is blocked in Settings → Permissions. "
                    "Change it to Ask first or Allow there."
                )
            if not _email_ready():
                return (
                    "Gmail is not set up: add GMAIL_ADDRESS and GMAIL_APP_PASSWORD "
                    "to the environment first."
                )
            if "@" not in to:
                return "Tell me the email address to send it to."
            if assistant_prefs.online_messaging_mode() == "allow":
                from ultron.server import ultron_brain

                try:
                    ultron_brain.send_email(
                        to,
                        f"Message from {assistant_prefs.assistant_name()}",
                        text,
                    )
                except Exception as exc:
                    return f"I couldn't send that email: {exc}"
                return f"Sent the email to {to}."
            return {
                "confirm": f'I\'m about to email {to}: "{text[:200]}". Say yes to send it, or cancel.',
                "action": "send_message",
                "args": {"channel": "email", "to": to, "text": text},
            }

        if channel == "telegram" or (
            channel == "auto" and _telegram_token() and _telegram_chat(to)
        ):
            if assistant_prefs.online_messaging_mode() == "block":
                return (
                    "Online messaging is blocked in Settings → Permissions. "
                    "Change it to Ask first or Allow there."
                )
            if not _telegram_token():
                return "Telegram is not set up: add TELEGRAM_BOT_TOKEN first."
            chat = _telegram_chat(to) or to
            if not chat:
                return "Tell me the Telegram chat id (or set ULTRON_TELEGRAM_CHAT_ID)."
            if assistant_prefs.online_messaging_mode() == "allow":
                try:
                    return _send_telegram(chat, text)
                except Exception as exc:
                    return f"I couldn't send that Telegram message: {exc}"
            return {
                "confirm": f'I\'m about to send a Telegram message to {chat}: "{text[:200]}". '
                "Say yes to send it, or cancel.",
                "action": "send_message",
                "args": {"channel": "telegram", "chat": chat, "text": text},
            }

        if channel in ("telegram", "email", "gmail"):
            return f"{channel.title()} is not set up on this machine."

        title = f"Message for {to}" if to else assistant_prefs.assistant_name()
        if _notify(title, text):
            extra = "" if channel == "notify" else " (Telegram/email aren't set up)"
            return f"Done. I showed a desktop notification{' for ' + to if to else ''}: {text[:200]}{extra}"
        return "I couldn't show a notification on this desktop."

    return f"Unknown offline studio tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    """Run a user-approved action prepared by run()."""
    if action == "write_code":
        p = Path(args["path"]).expanduser()
        content = str(args.get("content") or "")
        _write(p, content)
        return f"Saved {_show(p)} ({_lines(content)} lines)."

    if action == "run_code":
        cmd = str(args["command"])
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(
                cmd,
                shell=True,  # nosec B602  # nosemgrep - user-approved local command
                cwd=str(WORKSPACE),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                env=os.environ.copy(),
            )
        except subprocess.TimeoutExpired:
            return "That timed out after 30 seconds."
        except Exception as exc:
            return f"I couldn't run that: {exc}"
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        if len(out) > 4000:
            out = out[:4000] + "\n… (truncated)"
        return f"Exit code {r.returncode}.\n{out or '(no output)'}"

    if action == "send_message":
        if assistant_prefs.online_messaging_mode() == "block":
            return "Online messaging is blocked in Settings → Permissions, so I didn't send it."
        channel = args.get("channel", "")
        if channel == "email":
            from ultron.server import ultron_brain

            ultron_brain.send_email(
                args["to"],
                f"Message from {assistant_prefs.assistant_name()}",
                args.get("text", ""),
            )
            return f"Sent the email to {args['to']}."
        if channel == "telegram":
            try:
                return _send_telegram(args["chat"], args.get("text", ""))
            except Exception as exc:
                return f"I couldn't send that Telegram message: {exc}"
        _notify(assistant_prefs.assistant_name(), args.get("text", ""))
        return "Done."

    return f"Unknown offline studio action {action}"


if __name__ == "__main__":  # small read-only self-check
    print("workspace:", WORKSPACE)
    print("tools:", sorted(NAMES))
    print("type_text (dry check):", _type_text("hello from ultron")[:100])

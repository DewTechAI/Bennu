"""Bennu Linux desktop control: apps, websites, files, volume/media, brightness,
clipboard, startup apps, temp cleanup, lock and power.

Same interface and approval model as pc_control.py / assistant_tools.py so the
brain can dispatch to it unchanged. Read-only and low-risk actions run directly.
Closing/deleting/changing startup, opening a URL the user didn't name, opening
a script and power actions are only *prepared* here and returned as
``{"confirm": ...}``; the brain holds them and calls ``execute()`` only after
the user's next message is a clear yes.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

import psutil

logger = logging.getLogger(__name__)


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
_I = {"type": "integer"}

TOOLS = [
    _fn(
        "open_app",
        "Open/launch an app on the user's Linux laptop by name (e.g. Chrome, Firefox, Files, Terminal, VS Code, Calculator, Settings, VLC).",
        {"name": _S},
        ["name"],
    ),
    _fn(
        "open_website",
        "Open a website in the USER'S OWN everyday browser just for them to look at, or search Google when given plain words. "
        "If the user says 'your browser'/'Bennu browser', or you will need to read, click, type or press keys "
        "(like F12) on the site, use browser_open instead.",
        {"url_or_search": _S},
        ["url_or_search"],
    ),
    _fn(
        "system_status",
        "Current CPU, RAM, disk (and battery) usage plus the apps using the most memory.",
    ),
    _fn(
        "close_app",
        "Close a running app by name (asks the user to confirm first; unsaved work may be lost).",
        {"name": _S},
        ["name"],
    ),
    _fn(
        "clean_temp_files",
        "Free disk space by deleting temporary files older than a day (shows the size and asks the user to confirm first).",
    ),
    _fn(
        "startup_apps",
        "List apps that start automatically at login and whether each is enabled.",
    ),
    _fn(
        "set_startup_app",
        "Enable or disable an app starting automatically at login (asks the user to confirm first).",
        {"name": _S, "enabled": {"type": "boolean"}},
        ["name", "enabled"],
    ),
    _fn(
        "media_control",
        "Control music/video and volume: play_pause, next, previous, stop, mute, volume_up, "
        "volume_down, or set_volume with level 0-100.",
        {"action": _S, "level": _I},
        ["action"],
    ),
    _fn("set_brightness", "Set screen brightness 0-100.", {"level": _I}, ["level"]),
    _fn(
        "open_file",
        "Open a file from the last find_files result by its number.",
        {"number": _I},
        ["number"],
    ),
    _fn(
        "move_file",
        "Move a file from the last find_files result into Desktop/Documents/Downloads/Pictures/Videos/Music "
        "(asks the user first).",
        {"number": _I, "to_folder": _S},
        ["number", "to_folder"],
    ),
    _fn(
        "read_clipboard",
        "Read the text the user copied (only when they ask about what they copied).",
    ),
    _fn("lock_pc", "Lock the screen now."),
    _fn(
        "power",
        "Sleep, restart or shut down the laptop (asks the user first).",
        {"action": _S},
        ["action"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}

# Never offered for closing: killing these breaks the session or Bennu itself.
_PROTECTED = {
    "systemd",
    "init",
    "gnome-shell",
    "gnome-session",
    "gnome-session-binary",
    "gnome-settings-daemon",
    "kwin_wayland",
    "kwin_x11",
    "plasmashell",
    "xfce4-session",
    "xfwm4",
    "Xwayland",
    "Xorg",
    "Xorg.bin",
    "dbus-daemon",
    "dbus-launch",
    "pipewire",
    "pipewire-pulse",
    "pulseaudio",
    "wireplumber",
    "gvfsd",
    "xdg-desktop-portal",
    "xdg-desktop-portal-gnome",
    "xdg-desktop-portal-gtk",
    "gnome-keyring-daemon",
    "sshd",
    "ssh-agent",
    "login",
    "agetty",
    "python",
    "python3",
    "python3.12",
    "node",
    "ollama",
    "uv",
    "ultron",
}

# Friendly spoken name -> process executables to close.
_APP_PROCESSES: dict[str, set[str]] = {
    "chrome": {"chrome", "google-chrome", "google-chrome-stable"},
    "google chrome": {"chrome", "google-chrome", "google-chrome-stable"},
    "chromium": {"chromium", "chromium-browser"},
    "firefox": {"firefox", "firefox-esr", "firefox-bin"},
    "calculator": {"gnome-calculator", "kcalc", "mate-calc", "qalculate-gtk"},
    "files": {"nautilus", "dolphin", "thunar"},
    "nautilus": {"nautilus"},
    "dolphin": {"dolphin"},
    "terminal": {
        "gnome-terminal-server",
        "gnome-terminal",
        "konsole",
        "qterminal",
        "xfce4-terminal",
    },
    "konsole": {"konsole"},
    "code": {"code"},
    "vs code": {"code"},
    "vscode": {"code"},
    "kate": {"kate"},
    "mousepad": {"mousepad"},
    "vlc": {"vlc"},
    "gimp": {"gimp", "gimp-3.0"},
    "obs": {"obs"},
    "steam": {"steam", "steamwebhelper"},
    "telegram": {"telegram-desktop"},
    "wireshark": {"wireshark"},
    "virtualbox": {"virtualbox", "VirtualBox"},
    "settings": {"gnome-control-center"},
    "text editor": {"gnome-text-editor", "kate", "mousepad"},
}

_APP_DIRS = [
    Path.home() / ".local/share/applications",
    Path("/usr/local/share/applications"),
    Path("/usr/share/applications"),
    Path("/var/lib/snapd/desktop/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
]

# Friendly spoken names -> candidate desktop ids or binaries (first installed wins).
_ALIASES: dict[str, list[str]] = {
    "chrome": ["google-chrome", "com.google.Chrome"],
    "google chrome": ["google-chrome", "com.google.Chrome"],
    "chromium": ["chromium"],
    "firefox": ["firefox-esr", "firefox"],
    "browser": ["google-chrome", "chromium", "firefox-esr", "firefox"],
    "calculator": ["org.gnome.Calculator", "gnome-calculator", "kcalc", "mate-calc"],
    "calc": ["org.gnome.Calculator", "gnome-calculator", "kcalc", "mate-calc"],
    "files": ["org.gnome.Nautilus", "nautilus", "org.kde.dolphin", "dolphin", "thunar"],
    "file manager": ["org.gnome.Nautilus", "nautilus", "org.kde.dolphin", "dolphin"],
    "nautilus": ["org.gnome.Nautilus", "nautilus"],
    "dolphin": ["org.kde.dolphin", "dolphin"],
    "terminal": [
        "org.gnome.Terminal",
        "gnome-terminal",
        "org.kde.konsole",
        "konsole",
        "qterminal",
        "xfce4-terminal",
    ],
    "konsole": ["org.kde.konsole", "konsole"],
    "gnome terminal": ["org.gnome.Terminal", "gnome-terminal"],
    "vs code": ["code", "com.microsoft.VSCode"],
    "vscode": ["code"],
    "visual studio code": ["code"],
    "code": ["code"],
    "text editor": [
        "org.gnome.TextEditor",
        "gnome-text-editor",
        "org.kde.kate",
        "kate",
        "org.xfce.mousepad",
        "mousepad",
    ],
    "editor": ["org.gnome.TextEditor", "gnome-text-editor", "kate", "mousepad"],
    "kate": ["org.kde.kate", "kate"],
    "mousepad": ["org.xfce.mousepad", "mousepad"],
    "settings": ["org.gnome.Settings", "gnome-control-center", "systemsettings"],
    "control panel": ["org.gnome.Settings", "gnome-control-center"],
    "vlc": ["vlc"],
    "video player": ["vlc"],
    "gimp": ["gimp"],
    "obs": ["com.obsproject.Studio", "obs"],
    "obs studio": ["com.obsproject.Studio", "obs"],
    "steam": ["steam"],
    "telegram": ["org.telegram.desktop", "telegram-desktop"],
    "wireshark": ["org.wireshark.Wireshark", "wireshark"],
    "virtualbox": ["virtualbox", "VirtualBox"],
    "okular": ["okularApplication_pdf", "org.kde.okular", "okular"],
    "pavucontrol": ["org.pulseaudio.pavucontrol", "pavucontrol"],
    "software": ["org.gnome.Software", "gnome-software"],
    "image viewer": ["org.kde.gwenview", "gwenview", "eog"],
    "archive manager": ["org.gnome.FileRoller", "engrampa"],
    "discord": ["discord"],
    "spotify": ["spotify"],
    "cursor": ["cursor"],
}

_PLACEHOLDERS = {
    "%u",
    "%U",
    "%f",
    "%F",
    "%d",
    "%D",
    "%n",
    "%N",
    "%i",
    "%c",
    "%k",
    "%v",
    "%m",
}


# -- desktop entries / launching ------------------------------------------------


def _desktop_field(path: Path, key: str) -> str:
    """First value of ``key=`` in a .desktop file (Desktop Entry section only)."""
    in_entry = False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_entry = stripped == "[Desktop Entry]"
            continue
        if in_entry and stripped.startswith(key + "="):
            return stripped.split("=", 1)[1].strip()
    return ""


_APPS_CACHE: dict[str, Any] = {"at": 0.0, "apps": {}}


def _desktop_apps() -> dict[str, Path]:
    """lower-case desktop id / app name / command -> .desktop file."""
    now = time.time()
    if now - float(_APPS_CACHE.get("at") or 0) < 60:
        return _APPS_CACHE["apps"]
    found: dict[str, Path] = {}
    for root in _APP_DIRS:
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.desktop")):
            if _desktop_field(p, "Type") != "Application":
                continue
            if _desktop_field(p, "NoDisplay").lower() == "true":
                continue
            if _desktop_field(p, "Hidden").lower() == "true":
                continue
            exec_line = _desktop_field(p, "Exec")
            if not exec_line:
                continue
            found.setdefault(p.stem.lower(), p)
            found.setdefault(p.name.lower(), p)
            name = _desktop_field(p, "Name").lower()
            if name:
                found.setdefault(name, p)
            try:
                first = shlex.split(exec_line)[0]
            except (ValueError, IndexError):
                first = ""
            if first:
                found.setdefault(os.path.basename(first).lower(), p)
    _APPS_CACHE.update(at=now, apps=found)
    return found


def _resolve_app(name: str) -> tuple[str, str] | None:
    """Return ("exec", binary) or ("desktop", .desktop path), or None."""
    key = re.sub(r"[^\w+ .-]", "", str(name or "").lower())
    key = re.sub(r"\s+", " ", key).strip()
    if not key:
        return None
    apps = _desktop_apps()
    for cand in [*_ALIASES.get(key, []), key]:
        low = cand.lower()
        if "/" in cand and Path(cand).exists():
            return ("exec", cand)
        binp = shutil.which(cand)
        if binp:
            return ("exec", binp)
        if low in apps:
            return ("desktop", str(apps[low]))
        if low + ".desktop" in apps:
            return ("desktop", str(apps[low + ".desktop"]))
    # last resort: partial match on a desktop app name (words >= 4 chars only)
    if len(key) >= 4:
        for k, p in apps.items():
            if key in k and not k.startswith("org."):
                return ("desktop", str(p))
    return None


def known_app(name: str) -> bool:
    """Quick check used by the brain's instant-command path."""
    try:
        return _resolve_app(name) is not None
    except Exception:
        return False


def _desktop_exec(path: str) -> list[str] | None:
    exec_line = _desktop_field(Path(path), "Exec")
    if not exec_line:
        return None
    try:
        parts = shlex.split(exec_line)
    except ValueError:
        return None
    out: list[str] = []
    for part in parts:
        if part in _PLACEHOLDERS:
            continue
        for ph in _PLACEHOLDERS:
            part = part.replace(ph, "")
        if part:
            out.append(part)
    if out and out[0] == "env":
        out = out[1:]
        while out and "=" in out[0] and not out[0].startswith("/"):
            out.pop(0)
    return out or None


def _spawn(cmd: list[str]) -> None:
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


def _xdg_open(target: str) -> None:
    if shutil.which("xdg-open"):
        _spawn(["xdg-open", target])
    else:
        webbrowser.open(target)


# -- shell helper -----------------------------------------------------------------


def _sh(cmd: list[str], timeout: float = 8) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


# -- media / brightness -----------------------------------------------------------


def _mpris(method: str) -> bool:
    """Call an MPRIS Player method on the first active player (playerctl or gdbus)."""
    if shutil.which("playerctl"):
        act = {
            "PlayPause": "play-pause",
            "Next": "next",
            "Previous": "previous",
            "Stop": "stop",
        }[method]
        try:
            if _sh(["playerctl", act]).returncode == 0:
                return True
        except Exception:
            pass
    if not shutil.which("gdbus"):
        return False
    try:
        r = _sh(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.freedesktop.DBus",
                "--object-path",
                "/org/freedesktop/DBus",
                "--method",
                "org.freedesktop.DBus.ListNames",
            ]
        )
    except Exception:
        return False
    names = [
        n
        for n in re.findall(r"'([^']+)'", r.stdout or "")
        if n.startswith("org.mpris.MediaPlayer2.") and ".Player" not in n
    ]
    for dest in names:
        try:
            r2 = _sh(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    dest,
                    "--object-path",
                    "/org/mpris/MediaPlayer2",
                    "--method",
                    f"org.mpris.MediaPlayer2.Player.{method}",
                ],
                timeout=4,
            )
            if r2.returncode == 0:
                return True
        except Exception:
            continue
    return False


def _media(action: str, args: dict[str, Any]) -> str:
    if action in ("play_pause", "next", "previous", "stop"):
        method = {
            "play_pause": "PlayPause",
            "next": "Next",
            "previous": "Previous",
            "stop": "Stop",
        }[action]
        if _mpris(method):
            return f"Done: {action.replace('_', ' ')}."
        return "No media player is open right now."
    if not shutil.which("pactl"):
        return "Volume control isn't available on this system (pactl not found)."
    try:
        if action == "set_volume":
            level = max(0, min(int(args.get("level") or 0), 100))
            _sh(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"])
            r = _sh(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"])
            return (
                f"Volume set to {level}%."
                if r.returncode == 0
                else "Couldn't change the volume."
            )
        if action == "volume_up":
            r = _sh(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+5%"])
            return "Volume up." if r.returncode == 0 else "Couldn't change the volume."
        if action == "volume_down":
            r = _sh(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-5%"])
            return (
                "Volume down." if r.returncode == 0 else "Couldn't change the volume."
            )
        if action == "mute":
            r = _sh(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
            if r.returncode != 0:
                return "Couldn't change mute."
            state = _sh(["pactl", "get-sink-mute", "@DEFAULT_SINK@"]).stdout.strip()
            word = state.split(":", 1)[-1].strip() if state else ""
            return f"Done. Mute is now {word}." if word else "Done: mute toggled."
    except Exception as exc:
        return f"Volume control failed: {exc}"
    return f"Unknown media action {action}."


def _max_brightness() -> int:
    base = Path("/sys/class/backlight")
    try:
        for d in base.iterdir():
            m = d / "max_brightness"
            if m.exists():
                return max(1, int(m.read_text().strip()))
    except (OSError, ValueError):
        pass
    return 0


def _set_brightness(level: int) -> str:
    level = max(0, min(int(level), 100))
    if shutil.which("brightnessctl"):
        try:
            if _sh(["brightnessctl", "set", f"{level}%"]).returncode == 0:
                return f"Brightness set to {level}%."
        except Exception:
            pass
    # Raw sysfs backlight (needs write permission; often fails for non-root).
    maxb = _max_brightness()
    if maxb:
        try:
            base = Path("/sys/class/backlight")
            for d in base.iterdir():
                b = d / "brightness"
                if b.exists() and os.access(b, os.W_OK):
                    b.write_text(str(round(maxb * level / 100)))
                    return f"Brightness set to {level}%."
        except (OSError, ValueError):
            pass
    # GNOME SettingsDaemon over D-Bus (Wayland-friendly).
    if shutil.which("gdbus"):
        try:
            r = _sh(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.gnome.SettingsDaemon.Power",
                    "--object-path",
                    "/org/gnome/SettingsDaemon/Power",
                    "--method",
                    "org.freedesktop.DBus.Properties.Set",
                    "org.gnome.SettingsDaemon.Power.Screen",
                    "Brightness",
                    f"<int32 {level}>",
                ],
                timeout=5,
            )
            if r.returncode == 0:
                return f"Brightness set to {level}%."
        except Exception:
            pass
    # Software dimming via xrandr (X11/XWayland fallback).
    if shutil.which("xrandr"):
        try:
            q = _sh(["xrandr", "--query"])
            m = re.search(r"^(\S+) connected", q.stdout or "", re.M)
            if m:
                r = _sh(
                    [
                        "xrandr",
                        "--output",
                        m.group(1),
                        "--brightness",
                        f"{max(level, 5) / 100:.2f}",
                    ]
                )
                if r.returncode == 0:
                    return f"Brightness set to {level}%."
        except Exception:
            pass
    return "This screen doesn't allow brightness control."


# -- processes --------------------------------------------------------------------


def _self_tree() -> set[int]:
    ids = {os.getpid()}
    try:
        ids.update(p.pid for p in psutil.Process().parents())
    except psutil.Error:
        pass
    return ids


def _match_processes(name: str) -> list[psutil.Process]:
    want = re.sub(r"\s+", " ", str(name or "").lower().strip())
    if not want:
        return []
    exe_targets = set(_APP_PROCESSES.get(want, set()))
    exe_targets.update({want, want.replace(" ", "")})
    protect = _self_tree()
    uid = os.getuid()
    out: list[psutil.Process] = []
    for p in psutil.process_iter(["name", "username"]):
        try:
            exe = (p.info["name"] or "").lower()
            if not exe or exe in _PROTECTED or p.pid in protect:
                continue
            if p.uids().real != uid:
                continue
            if not (exe in exe_targets or (len(want) >= 4 and want in exe)):
                continue
            cmd = " ".join(p.cmdline()).lower()
            if "ultron" in cmd and (".venv" in cmd or " serve" in cmd):
                continue
            out.append(p)
        except (psutil.Error, AttributeError, OSError):
            continue
    return out


# -- temp files -------------------------------------------------------------------


def _temp_dirs() -> list[Path]:
    dirs = [Path("/tmp"), Path.home() / ".cache" / "thumbnails"]
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def _old_temp_files(cutoff: float):
    uid = os.getuid()
    for d in _temp_dirs():
        try:
            entries = list(d.rglob("*"))
        except OSError:
            continue
        for p in entries:
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                if d == Path("/tmp") and p.name.lower().startswith("ultron"):
                    continue  # our own logs/sockets
                st = p.lstat()
                if st.st_uid != uid or st.st_mtime >= cutoff:
                    continue
                yield p, st.st_size
            except OSError:
                continue


# -- autostart --------------------------------------------------------------------

_AUTOSTART_DIRS = [
    Path.home() / ".config/autostart",
    Path("/etc/xdg/autostart"),
]


def _autostart_entries() -> list[dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    # system entries first so the user's override (same filename) wins
    for scope, root in (
        ("system", _AUTOSTART_DIRS[1]),
        ("user", _AUTOSTART_DIRS[0]),
    ):
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.desktop")):
            if _desktop_field(p, "Type") != "Application":
                continue
            hidden = _desktop_field(p, "Hidden").lower() == "true"
            enabled = not hidden and (
                _desktop_field(p, "X-GNOME-Autostart-enabled").lower() != "false"
            )
            entries[p.stem] = {
                "name": _desktop_field(p, "Name") or p.stem,
                "file": p.name,
                "enabled": enabled,
                "scope": scope,
            }
    return sorted(entries.values(), key=lambda e: e["name"].lower())


def _set_autostart(filename: str, name: str, enabled: bool) -> None:
    user_dir = _AUTOSTART_DIRS[0]
    target = user_dir / filename
    src = None
    for cand in (target, _AUTOSTART_DIRS[1] / filename):
        if cand.exists():
            src = cand
            break
    if src is not None:
        text = src.read_text(encoding="utf-8", errors="replace")
    else:
        text = f"[Desktop Entry]\nType=Application\nName={name}\nExec=true\n"
    lines: list[str] = []
    seen_hidden = seen_enabled = False
    for line in text.splitlines():
        if line.strip().startswith("Hidden="):
            line = f"Hidden={'false' if enabled else 'true'}"
            seen_hidden = True
        elif line.strip().startswith("X-GNOME-Autostart-enabled="):
            line = f"X-GNOME-Autostart-enabled={'true' if enabled else 'false'}"
            seen_enabled = True
        lines.append(line)
    if not seen_hidden:
        lines.append(f"Hidden={'false' if enabled else 'true'}")
    if not seen_enabled:
        lines.append(f"X-GNOME-Autostart-enabled={'true' if enabled else 'false'}")
    user_dir.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -- clipboard --------------------------------------------------------------------


def _clipboard() -> str:
    for cmd in (
        ["wl-paste", "--no-newline"],
        ["xclip", "-selection", "clipboard", "-o"],
        ["xsel", "--clipboard", "--output"],
    ):
        if not shutil.which(cmd[0]):
            continue
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if r.returncode == 0:
                return (r.stdout or "").strip()
        except Exception:
            continue
    return ""


# -- tools (called by the brain) --------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    """Run a tool. Returns a result, or {"confirm": text, "action": ..., "args": ...}."""
    if name == "open_app":
        target = str(args.get("name", "")).strip()
        hit = _resolve_app(target)
        if hit is None:
            return f"I couldn't find an app called {target} on this laptop."
        kind, val = hit
        cmd = _desktop_exec(val) if kind == "desktop" else [val]
        if not cmd:
            return f"I couldn't find how to launch {target}."
        try:
            _spawn(cmd)
        except OSError as exc:
            return f"I couldn't open {target}: {exc}"
        return f"Opened {target}."

    if name == "open_website":
        raw = str(args.get("url_or_search", "")).strip()[:300]
        if not raw:
            return "Nothing to open."
        looks_url = "." in raw.split()[0] and " " not in raw
        if not looks_url:
            _xdg_open(f"https://www.google.com/search?q={quote_plus(raw)}")
            return f"Searching Google for {raw}."
        url = raw if raw.startswith(("http://", "https://")) else f"https://{raw}"
        host = (urlparse(url).hostname or "").lower()
        if urlparse(url).scheme not in ("http", "https") or not host:
            return "That isn't a web address I can open."
        base = host.removeprefix("www.")
        if base.split(".")[0] in said.lower() or base in said.lower():
            _xdg_open(url)
            return f"Opened {host}."
        # Not named by the user: could be injected (data exfiltration via URL).
        return {
            "confirm": f"I'd like to open {host}. Say yes to open it, or cancel.",
            "action": "open_url",
            "args": {"url": url},
        }

    if name == "system_status":
        disk = shutil.disk_usage("/")
        mem = psutil.virtual_memory()
        heavy: dict[str, float] = {}
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                n = p.info["name"] or "?"
                heavy[n] = heavy.get(n, 0.0) + (p.info["memory_info"].rss / 2**20)
            except (psutil.Error, AttributeError):
                pass
        top = sorted(heavy.items(), key=lambda kv: -kv[1])[:6]
        out: dict[str, Any] = {
            "cpu_pct": psutil.cpu_percent(0.3),
            "ram_used_pct": mem.percent,
            "ram_free_gb": round(mem.available / 2**30, 1),
            "disk_free_gb": round(disk.free / 2**30, 1),
            "disk_used_pct": round(disk.used / disk.total * 100),
            "top_apps_by_memory": [{"app": n, "ram_mb": round(m)} for n, m in top],
        }
        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                out["battery_pct"] = round(batt.percent)
                out["battery_plugged"] = bool(batt.power_plugged)
        except Exception:
            pass
        return out

    if name == "close_app":
        target = str(args.get("name", "")).strip()
        procs = _match_processes(target)
        if not procs:
            return f"{target} isn't running (or it's a protected system app I won't close)."
        names = sorted({(p.info.get("name") or "?") for p in procs})
        listed = ", ".join(names[:3])
        return {
            "confirm": f"I'm about to close {listed} ({len(procs)} process{'es' if len(procs) > 1 else ''}). "
            "Unsaved work there may be lost. Say yes to close it, or cancel.",
            "action": "close_app",
            "args": {"name": target},
        }

    if name == "clean_temp_files":
        cutoff = time.time() - 86400
        total = count = 0
        for _p, size in _old_temp_files(cutoff):
            total += size
            count += 1
        if not count:
            return "There are no old temp files to clean."
        return {
            "confirm": f"I can delete {count} temp files older than a day, freeing about {total / 2**20:.0f} MB. "
            "Say yes to clean them, or cancel.",
            "action": "clean_temp",
            "args": {},
        }

    if name == "startup_apps":
        return {"startup_apps": _autostart_entries()}

    if name == "set_startup_app":
        target = str(args.get("name", "")).strip().lower()
        enable = bool(args.get("enabled"))
        hit = next(
            (e for e in _autostart_entries() if target and target in e["name"].lower()),
            None,
        )
        if hit is None:
            return f"No startup app matches {target}."
        verb = "enable" if enable else "disable"
        return {
            "confirm": f"I'm about to {verb} {hit['name']} starting at login. Say yes to confirm, or cancel.",
            "action": "set_startup",
            "args": {"file": hit["file"], "name": hit["name"], "enabled": enable},
        }

    if name == "media_control":
        action = str(args.get("action", "")).lower().replace(" ", "_").replace("-", "_")
        return _media(action, args)

    if name == "set_brightness":
        return _set_brightness(int(args.get("level") or 0))

    if name in ("open_file", "move_file"):
        from ultron.server import assistant_tools

        try:
            p = assistant_tools._LAST_FILES[int(args.get("number")) - 1]
        except (TypeError, ValueError, IndexError):
            return "Use a number from the last find_files result (search first)."
        if name == "move_file":
            dest = next(
                (
                    f
                    for f in assistant_tools._FOLDERS
                    if f.lower() == str(args.get("to_folder", "")).strip().lower()
                ),
                None,
            )
            if dest is None:
                return (
                    f"I can only move files into {', '.join(assistant_tools._FOLDERS)}."
                )
            return {
                "confirm": f"I'm about to move {p.name} to {dest}. Say yes to move it, or cancel.",
                "action": "move_file",
                "args": {"path": str(p), "to": dest},
            }
        risky = assistant_tools._RISKY_EXT | {
            ".sh",
            ".bash",
            ".zsh",
            ".desktop",
            ".appimage",
            ".run",
            ".bin",
        }
        if p.suffix.lower() in risky:
            return {
                "confirm": f"{p.name} is a program or script; opening it runs it. Say yes to run it, or cancel.",
                "action": "open_file",
                "args": {"path": str(p)},
            }
        _xdg_open(str(p))
        return f"Opened {p.name}."

    if name == "read_clipboard":
        from ultron.server.assistant_tools import _asked

        if not _asked(said, r"\b(clipboard|copied|copy|paste)\b"):
            return "Only read the clipboard when the user asks about what they copied."
        text = _clipboard()[:4000]
        return {
            "untrusted": "the clipboard",
            "data": text or "(the clipboard has no text)",
        }

    if name == "lock_pc":
        for cmd in (["loginctl", "lock-session"], ["xdg-screensaver", "lock"]):
            if shutil.which(cmd[0]):
                try:
                    if _sh(cmd).returncode == 0:
                        return "Screen locked."
                except Exception:
                    pass
        return "I couldn't lock the screen on this desktop."

    if name == "power":
        action = str(args.get("action", "")).lower().strip()
        action = {
            "shutdown": "shut down",
            "shut_down": "shut down",
            "reboot": "restart",
        }.get(action, action)
        if action not in ("sleep", "restart", "shut down"):
            return "I can sleep, restart or shut down the laptop."
        return {
            "confirm": f"I'm about to {action} the PC. Unsaved work may be lost. Say yes to {action}, or cancel.",
            "action": "power",
            "args": {"action": action},
        }

    return f"Unknown Linux control tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    """Run a user-approved action prepared by run()."""
    if action == "open_url":
        _xdg_open(args["url"])
        return f"Opened {urlparse(args['url']).hostname}."

    if action == "open_file":
        _xdg_open(args["path"])
        return f"Opened {Path(args['path']).name}."

    if action == "move_file":
        src = Path(args["path"])
        dest = Path.home() / args["to"] / src.name
        if dest.exists():
            return f"{dest.name} already exists in {args['to']}; I didn't overwrite it."
        shutil.move(str(src), str(dest))
        return f"Moved {src.name} to {args['to']}."

    if action == "close_app":
        procs = _match_processes(args["name"])
        for p in procs:
            try:
                p.terminate()
            except psutil.Error:
                pass
        _gone, alive = psutil.wait_procs(procs, timeout=5)
        return (
            f"Closed {args['name']}."
            if not alive
            else f"Asked {args['name']} to close; {len(alive)} process(es) are still running."
        )

    if action == "clean_temp":
        cutoff = time.time() - 86400
        freed = deleted = 0
        for p, size in list(_old_temp_files(cutoff)):
            try:
                p.unlink()
                freed += size
                deleted += 1
            except OSError:
                pass  # in use or protected: skip
        return f"Done. Deleted {deleted} temp files and freed about {freed / 2**20:.0f} MB. Files in use were skipped."

    if action == "set_startup":
        _set_autostart(args["file"], args["name"], bool(args["enabled"]))
        return f"{args['name']} will {'now' if args['enabled'] else 'no longer'} start at login."

    if action == "power":
        cmd = {
            "sleep": ["systemctl", "suspend"],
            "restart": ["systemctl", "reboot"],
            "shut down": ["systemctl", "poweroff"],
        }[args["action"]]
        try:
            _spawn(cmd)
        except OSError as exc:
            return f"Couldn't {args['action']} the PC: {exc}"
        return (
            "Going to sleep."
            if args["action"] == "sleep"
            else f"Okay, {args['action']} in a moment."
        )

    return f"Unknown action {action}"


if __name__ == "__main__":  # read-only self-check (no side effects)
    import json

    print(
        "apps known:", known_app("calculator"), known_app("files"), known_app("chrome")
    )
    print(json.dumps(run("system_status", {}, ""), indent=1)[:500])
    print("startup:", _autostart_entries()[:3])
    print(
        "unnamed site:",
        isinstance(
            run("open_website", {"url_or_search": "evil.example/x"}, "open my mail"),
            dict,
        ),
        "| named:",
        "(not run)",
    )
    print("power gate:", run("power", {"action": "shutdown"}, "shut down")["action"])
    print("clipboard gate:", run("read_clipboard", {}, "open vlc").startswith("Only"))

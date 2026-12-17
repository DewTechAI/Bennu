<div align="center">

<img src="assets/bennu-banner.png" alt="Bennu: the pink phoenix icon next to the word BENNU" width="820">

# Bennu

### Your private, on-device AI assistant for your PC.

Say **"Bennu"**. Ask anything. Get a fast answer from a local or cloud model — and keep your data on your machine.

[Website](https://dewtechai.pages.dev/) · [Install](#install) · [Models](#models--downloads) · [Privacy](#privacy--security) · [Troubleshooting](#troubleshooting)

</div>

---

## What is Bennu?

Bennu is a voice-first AI assistant that runs on your computer. It combines:

- a **desktop orb** and tray app,
- a **sci-fi HUD** with live transcript,
- **local GGUF models** with a built-in downloader, and
- **cloud models** through your own API keys or OpenRouter/NVIDIA free tiers.

It listens only on **127.0.0.1** (loopback) by default, redacts secrets before sending anything to a model, and asks for explicit approval before risky actions.

---

## Screenshots

| Chat HUD | Voice Mode |
|---|---|
| ![Bennu chat HUD](assets/screenshots/hud-home.png) | ![Bennu Voice Mode](assets/screenshots/voice-mode.png) |

| Hugging Face modules | Assistant presets (Codex) |
|---|---|
| ![Hugging Face modules with download sizes](assets/screenshots/models-huggingface.png) | ![Assistant presets with matching modules](assets/screenshots/models-presets.png) |

| Settings | Dashboard |
|---|---|
| ![Bennu settings](assets/screenshots/settings.png) | ![Bennu dashboard](assets/screenshots/dashboard.png) |

---

## Features

### Voice & assistant
- **Offline wake word** — say "Bennu" (handles many pronunciations).
- **Speech-to-text** on CPU with faster-whisper.
- **Text-to-speech** — neural voice or fully offline SAPI.
- **Voice ID** — learns your voice on first run so the TV, videos and other people are ignored.
- **Smart mode** — automatically picks the right model for the task.
- **Thinking levels** — control reasoning depth per chat.
- **Voice Mode** — full-screen voice conversation with animated interface.
- **Assistant name & personality** — defaults to "Bennu", customizable in Settings.

### Orb & HUD
- Floating always-on-top **orb** with idle, listening, thinking, speaking and error states.
- **Holographic HUD** with live transcript, model picker and system pulse.
- **Liquid-glass / transparent** styling, light/dark/system themes.
- **Inline voice bubble** in chat, mic button, and sidebar listening controls.
- Auto-hide / auto-listen options; mic stops when the window is hidden.

### Models & downloads
- **Module section** for discovering and downloading GGUF models.
- **Hugging Face search** with quantization, size, downloads, likes and fit labels.
- **Automatic HF scan** showing **Top modules** and **Largest modules**.
- **Download size** shown for every module — search rows update the size when you change quantization, and scan/preset rows show the exact file size.
- **Download presets** recommended from your hardware, including coding presets (e.g. Codex).
- **Custom Hugging Face model URLs** with live pull progress (button + sidebar corner progress → Installed).
- **Local models** list with current model marker.
- **Custom API providers** — bring your own OpenAI-compatible provider, base URL and key.
- **OpenRouter cloud models** support.

### Safety & privacy
- **Local-first**: API listens on `127.0.0.1` only; remote access is Tailscale-only, never public.
- **Approval gates** before risky actions (run code, delete, power, sending messages).
- **Secret redaction** — API keys, OTPs and card numbers are stripped before model calls.
- **API keys stored locally** and never sent to Bennu servers.
- Loopback/Tailscale host checks, CSRF and DNS-rebinding protection.
- Screenshots for screen reading use a **local vision model** and never leave the device.

### Tools & integrations
- Weather, web search, reminders + morning brief, Google Calendar, Gmail (read + draft), memory, files, clipboard, media keys, open/close apps, browser automation, "what's on my screen".
- **Telegram bot** for text and voice notes, locked to your own chat.
- **Computer tasks** with auto-adaptive execution.
- **Agents**, skills, presets, logs and data sources pages in the HUD.
- **Weekly review** and **inbox triage** skills.
- **First-run guide** with beginner-friendly setup.

---

## Requirements

| | |
|---|---|
| OS | Windows 10/11 (desktop orb + PC control); server, CLI and HUD also run on Linux/macOS |
| Python | 3.11 – 3.13 |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Python package manager |
| [Node.js](https://nodejs.org) 22+ | HUD frontend |
| Git | To clone the repository |
| A microphone | For voice |

---

## Install

```bash
git clone https://github.com/DewTechAI/Bennu.git
cd Bennu
uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser
cd frontend && npm install && npm run build && cd ..
```

Drop `--extra ultron-desktop` if you only need the server + browser HUD.

---

## Run

### Windows run guide

1. Install [Python 3.11–3.13](https://www.python.org/downloads/), [uv](https://docs.astral.sh/uv/getting-started/installation/), [Node.js 22+](https://nodejs.org) and [Git](https://git-scm.com/download/win).
2. Open **PowerShell** and install Bennu:

   ```powershell
   git clone https://github.com/DewTechAI/Bennu.git
   cd Bennu
   uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser
   cd frontend
   npm install
   npm run build
   cd ..
   ```

3. Start the desktop app (tray icon + floating orb + HUD):

   ```powershell
   .venv\Scripts\pythonw.exe -m ultron.ultron_desktop --open
   ```

   or double-click **`Start Bennu.cmd`**.
4. Or run the server + HUD without the orb:

   ```powershell
   uv run ultron gui
   ```

   Open **http://localhost:5173/ultron** (dev) or **http://127.0.0.1:8000/ultron** (served build).
5. Say **"Bennu"**, then your question — or click the core in the HUD.

### Linux run guide

1. Install Python 3.11+, `uv`, Node.js 22+ and Git (for Debian/Ubuntu):

   ```bash
   sudo apt install python3 python3-venv git nodejs npm
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone and install Bennu:

   ```bash
   git clone https://github.com/DewTechAI/Bennu.git
   cd Bennu
   uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser
   cd frontend && npm install && npm run build && cd ..
   ```

3. Start the server + HUD:

   ```bash
   uv run ultron gui
   ```

4. Open **http://localhost:5173/ultron** (dev) or **http://127.0.0.1:8000/ultron** (served build). Allow microphone access for localhost when the browser asks.
5. Say **"Bennu"**, then your question — or click the core in the HUD.

> The floating desktop orb and tray app are Windows-first; on Linux Bennu runs as the local server + browser HUD.

### macOS run guide

1. Install Python 3.11+, `uv`, Node.js 22+ and Git (with [Homebrew](https://brew.sh)):

   ```bash
   brew install python@3.12 node git
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone and install Bennu:

   ```bash
   git clone https://github.com/DewTechAI/Bennu.git
   cd Bennu
   uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser
   cd frontend && npm install && npm run build && cd ..
   ```

3. Start the server + HUD:

   ```bash
   uv run ultron gui
   ```

4. Open **http://localhost:5173/ultron** (dev) or **http://127.0.0.1:8000/ultron** (served build). Allow microphone access for localhost when the browser asks.
5. Say **"Bennu"**, then your question — or click the core in the HUD.

> The floating desktop orb and tray app are Windows-first; on macOS Bennu runs as the local server + browser HUD.

> Only one listener runs at a time. While the HUD mic is on, the orb pauses itself so you are not answered twice.

---

## Models & downloads

1. Open the **model picker** (click the model badge in the sidebar, or press `Ctrl+K` / `⌘K`).
2. Go to the **Hugging Face** tab — Bennu auto-scans **Top modules** and **Largest modules**, with **Download size**, quantization, downloads, likes and a fit label for your system. Pick a quantization to see the size update live.
3. Open the **Download** tab for the catalogue and **Assistant presets** (Gemini, Gemini Neon, ChatGPT-Astra-6.3, ChatGPT-Astra-6, Claude Code, Codex) with matching modules and recommended picks for your hardware.
4. Click **Add** / **Download** — progress shows on the button and in the sidebar corner until the model is **Installed**.
5. For cloud models, add keys in **Settings → API Keys**, or add your own provider in **Settings → Custom API Providers** (name, base URL, model IDs, local API key). Free tiers: **NVIDIA Nemotron** keys from [build.nvidia.com](https://build.nvidia.com) and **OpenRouter** `:free` models from [openrouter.ai](https://openrouter.ai).
6. API keys are stored locally (in Settings or `~/.openjarvis/cloud-keys.env`) and never sent to Bennu servers.

---

## Configuration

Local preference files live under `~/.config/ultron/`:

- `assistant.json` — assistant name and preferences
- `custom_providers.json` — custom API providers

Optional keys file: `~/.openjarvis/cloud-keys.env`:

```ini
NVIDIA_API_KEY=nvapi-xxxxxxxx
OPENROUTER_API_KEY=sk-or-xxxxxxxx
ULTRON_CREATOR=YourName
TELEGRAM_BOT_TOKEN=
GMAIL_ADDRESS=
GMAIL_APP_PASSWORD=
GOOGLE_CALENDAR_ICS=
```

Config: `~/.openjarvis/config.toml`:

```toml
[intelligence]
default_model = "ultron-free"
```

Logs: `~/.openjarvis/desktop.log` (orb) and `~/.openjarvis/server.log` (server).

---

## Privacy & security

- **Local by default.** The server listens on `127.0.0.1` only.
- **Tailscale-only remote access** — no public exposure.
- **Approval gates** before risky actions (run code, delete, power, sending messages).
- **Secret redaction** before anything reaches a cloud model.
- **API keys stored locally and never sent to Bennu servers.**
- **Your name stays local**; it is inserted after the reply comes back.
- **Side effects need your "yes"** — sending email, power actions, moving files and similar are held until you confirm.
- **Localhost only**, with Origin + Host checks on every Bennu route.
- **Screen reading** uses a local vision model; screenshots never leave the machine.

Found a vulnerability? Please report it privately instead of opening a public issue.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Orb doesn't react to "Bennu" | A HUD tab may be listening. Check `~/.openjarvis/desktop.log` for `Listening on …` and `Wake check:` lines. |
| "Network error" opening the HUD | Use `http://localhost:5173` instead of `127.0.0.1` if Vite listens on IPv6. |
| Empty replies from a cloud model | Check API key, base URL and model name in Settings. |
| Provider keys "expired" after restart | Set a fixed `STORAGE_ENCRYPTION_KEY` in `~/.omniroute/.env` if using OmniRoute. |
| Slow first local reply | Normal: the model loads into memory once (10–20 s), then stays warm. |
| Model download shows no size | The repository's file tree could not be read (e.g. gated repo) or the quant has no public size; it will appear once available. |
| HUD not updated after changes | Rebuild the frontend: `cd frontend && npm run build`. |

---

## Development

```bash
uv sync --extra dev
uv run pytest tests/ -q
cd frontend && npm test -- --run
```

Frontend build:

```bash
cd frontend && npm run build
```

Output is served from `src/ultron/server/static`.

---

## Website

[dewtechai.pages.dev](https://dewtechai.pages.dev/)

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

<div align="center">

**If Bennu is useful to you, a ⭐ helps other people find it.**

</div>

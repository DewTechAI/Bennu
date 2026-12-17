"""Assistant presets, Hugging Face module discovery and local system check.

The download tab can select an assistant preset (Gemini, Gemini Neon,
ChatGPT-Astra-6.3, ChatGPT-Astra-6, Claude Code or Codex). Each preset searches
Hugging Face for matching GGUF modules, inspects the local machine (CPU cores,
RAM and GPU), and marks which modules fit. Matching repositories are community
uploads found on Hugging Face; they are not official Google, OpenAI, Anthropic
or Codex releases, and no exact ChatGPT-Astra-6.3 upload exists there.

Scanning (`scan_hf`) reads the most downloaded GGUF repositories on Hugging
Face and reports the top and largest single-file modules so the download tab
can show them without any search input. A verified curated catalogue is used
when Hugging Face is unreachable.

Only repository metadata and GGUF file sizes are read. Nothing is downloaded
or executed here, and no README text from Hugging Face is trusted or shown.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from ultron.server.strata_catalog import classify_hf

HF_API = "https://huggingface.co/api/models"
_PRESET_TTL = 300.0
_REPO_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUANT_RE = re.compile(
    r"((?:IQ\d|Q\d)(?:_[A-Za-z0-9]+)+|(?<![A-Za-z0-9])Q\d_\d(?![A-Za-z0-9])|F16|F32|BF16)",
    re.I,
)
_PRESET_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()

PRESETS: list[dict[str, Any]] = [
    {
        "id": "gemini",
        "label": "Gemini",
        "queries": ["gemini-3-pro gguf", "gemini gguf"],
        "note": (
            "Community Hugging Face GGUF reasoning distills and fine-tunes with Gemini "
            "in the name. Official Google Gemini weights are not published on Hugging Face."
        ),
    },
    {
        "id": "gemini-neon",
        "label": "Gemini Neon",
        "queries": ["gemma-4-neon", "gemma4-e2b-neon"],
        "note": (
            "Community Hugging Face GGUF matches named gemma-4-neon / gemma4-e2b-neon "
            "(not official Google Gemini weights)."
        ),
    },
    {
        "id": "chatgpt-astra-6-3",
        "label": "ChatGPT-Astra-6.3",
        "queries": [
            "ChatGPT-Astra-6.3",
            "gpt-astra-6.3",
            "gpt-astra-6.2",
            "ChatGPT-Astra-6",
        ],
        "note": (
            "Official OpenAI ChatGPT/Astra weights are not on Hugging Face, and no exact "
            "ChatGPT-Astra-6.3 GGUF upload was found there. Showing the closest community "
            "gpt-astra-6.x / ChatGPT-Astra-6 matches."
        ),
    },
    {
        "id": "chatgpt-astra-6",
        "label": "ChatGPT-Astra-6",
        "queries": ["ChatGPT-Astra-6", "gpt-astra-6", "gpt-6-astra"],
        "note": (
            "Community Hugging Face GGUF matches named ChatGPT-Astra-6 / gpt-astra-6 "
            "(not official OpenAI weights)."
        ),
    },
    {
        "id": "claude-code",
        "label": "Claude Code",
        "queries": ["Claude Code GGUF", "claude gguf"],
        "note": (
            "Community Claude-distilled and coding GGUF uploads found on Hugging Face. "
            "Official Anthropic Claude weights are not published on Hugging Face."
        ),
    },
    {
        "id": "codex",
        "label": "Codex",
        "queries": ["Codex GGUF", "GPT-5 Codex Distill GGUF", "codex coding gguf"],
        "note": (
            "Community coding GGUF distills named Codex on Hugging Face, used for "
            "offline coding tasks. Official OpenAI Codex weights are not published on "
            "Hugging Face."
        ),
    },
]

# Offline fallback metadata for repositories verified against the Hugging Face
# API; sizes are the GGUF payload sizes in GB.
_CURATED: dict[str, list[dict[str, Any]]] = {
    "gemini-neon": [
        {
            "repo": "Sm0r3s/gemma-4-neon-r2-GGUF",
            "files": [
                ("gemma-4-neon-r2-Q4_K_M.gguf", 16.796),
                ("gemma-4-neon-r2-Q5_K_M.gguf", 19.133),
            ],
            "downloads": 1238,
            "likes": 1,
            "desc": "gemma-4-neon r2 — Gemma 4 26B-A4B community fine-tune (GGUF)",
        },
        {
            "repo": "titan087/gemma4-e2b-neon-veil-rp-v2",
            "files": [
                ("neon-veil-v2-e2b-it.Q4_K_M.gguf", 3.43),
                ("neon-veil-v2-e2b-it.BF16-mmproj.gguf", 0.99),
            ],
            "downloads": 1000,
            "likes": 5,
            "desc": "Gemma 4 E2B Neon Veil v2 — small community fine-tune (GGUF)",
        },
        {
            "repo": "titan087/gemma4-e2b-neon-veil-rp",
            "files": [
                ("neon-veil-e2b-it.Q4_K_M.gguf", 3.43),
                ("neon-veil-e2b-it.Q3_K_M.gguf", 3.2),
                ("neon-veil-e2b-it.Q5_K_M.gguf", 3.63),
                ("neon-veil-e2b-it.Q8_0.gguf", 4.97),
                ("neon-veil-e2b-it.BF16-mmproj.gguf", 0.99),
            ],
            "downloads": 965,
            "likes": 0,
            "desc": "Gemma 4 E2B Neon Veil — small community fine-tune (GGUF)",
        },
        {
            "repo": "akshayrakheja/neon-brass-gemma4-e2b-sft-v2f-c360-gguf",
            "files": [
                ("neon-brass-e2b-sft-v2f-c360_q4_0.gguf", 3.35),
                ("neon-brass-e2b-sft-v2f-c360_q8_0.gguf", 4.95),
            ],
            "downloads": 98,
            "likes": 0,
            "desc": "Gemma 4 E2B Neon Brass — small community fine-tune (GGUF)",
        },
    ],
    "chatgpt-astra-6": [
        {
            "repo": "diablomike20/ChatGPT-Astra-6",
            "files": [
                ("gpt-astra-7-undecillion-7u5go5.gguf", 10.865),
                ("vision-gpt-astra-7.gguf", 0.931),
            ],
            "downloads": 8947,
            "likes": 19,
            "desc": "ChatGPT Astra 6 — community multimodal GGUF bundle",
        },
        {
            "repo": "oroboros-labs/gpt-astra-6.2",
            "files": [("gpt-astra-6.2.gguf", 9.528)],
            "downloads": 4024,
            "likes": 1,
            "desc": "gpt-astra-6.2 — community GPT-Astra GGUF",
        },
        {
            "repo": "aemmeath/NasledieLab-Qwen3.5-0.8B-GPT-6-Astra-Luna-Fable-5.1-Opus-5.5-distill-Karpy-GGUF",
            "files": [
                (
                    "Qwen3.5-0.8B-GPT-6-Astra-Luna-Fable-5.1-Opus-5.5-distill-Karpy.Q4_K_M.gguf",
                    0.53,
                )
            ],
            "downloads": 5917,
            "likes": 0,
            "desc": "Qwen3.5 0.8B GPT-6 Astra distill — tiny community GGUF",
        },
    ],
    "gemini": [
        {
            "repo": "Jackrong/Qwen3.5-9B-Gemini-3.1-Pro-Reasoning-Distill-GGUF",
            "files": [
                ("Qwen3.5-9B.BF16-mmproj.gguf", 0.922),
                ("Qwen3.5-9B.Q3_K_M.gguf", 4.624),
                ("Qwen3.5-9B.Q4_K_M.gguf", 5.737),
                ("Qwen3.5-9B.Q5_K_M.gguf", 6.524),
                ("Qwen3.5-9B.Q6_K.gguf", 7.359),
                ("Qwen3.5-9B.Q8_0.gguf", 9.527),
            ],
            "downloads": 7899,
            "likes": 51,
            "desc": "Qwen3.5 9B Gemini 3.1 Pro reasoning distill — community GGUF",
        },
        {
            "repo": "mradermacher/Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill-i1-GGUF",
            "files": [
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ1_S.gguf", 6.226),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ1_M.gguf", 6.766),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ2_XXS.gguf", 7.666),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ2_XS.gguf", 8.402),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ2_S.gguf", 8.675),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ2_M.gguf", 9.395),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-Q2_K_S.gguf", 9.658),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-Q2_K.gguf", 10.122),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ3_XXS.gguf", 10.734),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ3_XS.gguf", 11.633),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-Q3_K_S.gguf", 12.074),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ3_S.gguf", 12.085),
                ("Qwen3.5-27B-Gemini-3.1-Pro-Reasoning-Distill.i1-IQ3_M.gguf", 12.581),
            ],
            "downloads": 9179,
            "likes": 1,
            "desc": "Qwen3.5 27B Gemini 3.1 Pro reasoning distill — community i1 GGUF",
        },
        {
            "repo": "mradermacher/Gemini-3-Pro-Qwen3.5-35B-A3B-i1-GGUF",
            "files": [
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ1_S.gguf", 7.484),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ1_M.gguf", 8.239),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ2_XXS.gguf", 9.498),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ2_XS.gguf", 10.507),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ2_S.gguf", 10.652),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ2_M.gguf", 11.659),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-Q2_K_S.gguf", 12.152),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-Q2_K.gguf", 12.94),
                ("Gemini-3-Pro-Qwen3.5-35B-A3B.i1-IQ3_XXS.gguf", 13.624),
            ],
            "downloads": 6268,
            "likes": 3,
            "desc": "Gemini 3 Pro Qwen3.5 35B-A3B — community i1 GGUF",
        },
    ],
    "claude-code": [
        {
            "repo": "mradermacher/LFM-3-Coder-Claude-Distill-GGUF",
            "files": [
                ("LFM-3-Coder-Claude-Distill.Q2_K.gguf", 0.75),
                ("LFM-3-Coder-Claude-Distill.Q3_K_S.gguf", 0.855),
                ("LFM-3-Coder-Claude-Distill.Q3_K_M.gguf", 0.915),
                ("LFM-3-Coder-Claude-Distill.Q3_K_L.gguf", 0.967),
                ("LFM-3-Coder-Claude-Distill.IQ4_XS.gguf", 1.011),
                ("LFM-3-Coder-Claude-Distill.Q4_K_S.gguf", 1.056),
                ("LFM-3-Coder-Claude-Distill.Q4_K_M.gguf", 1.1),
                ("LFM-3-Coder-Claude-Distill.Q5_K_S.gguf", 1.233),
                ("LFM-3-Coder-Claude-Distill.Q5_K_M.gguf", 1.259),
                ("LFM-3-Coder-Claude-Distill.Q6_K.gguf", 1.428),
                ("LFM-3-Coder-Claude-Distill.Q8_0.gguf", 1.846),
                ("LFM-3-Coder-Claude-Distill.f16.gguf", 3.467),
            ],
            "downloads": 27774,
            "likes": 29,
            "desc": "LFM 3 Coder Claude Distill — small community coding GGUF",
        },
        {
            "repo": "Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF",
            "files": [
                ("mmproj-BF16.gguf", 0.676),
                ("Qwen3.5-4B.Q2_K.gguf", 1.798),
                ("Qwen3.5-4B.Q3_K_S.gguf", 2.07),
                ("Qwen3.5-4B.Q3_K_M.gguf", 2.257),
                ("Qwen3.5-4B.Q3_K_L.gguf", 2.358),
                ("Qwen3.5-4B.Q4_K_S.gguf", 2.557),
                ("Qwen3.5-4B.Q4_K_M.gguf", 2.708),
                ("Qwen3.5-4B.Q5_K_S.gguf", 2.99),
                ("Qwen3.5-4B.Q5_K_M.gguf", 3.109),
                ("Qwen3.5-4B.Q6_K.gguf", 3.464),
                ("Qwen3.5-4B.Q8_0.gguf", 4.482),
            ],
            "downloads": 86505,
            "likes": 195,
            "desc": "Qwen3.5 4B Claude 4.6 Opus reasoning distilled — small community GGUF",
        },
        {
            "repo": "empero-ai/Qwen3.5-9B-Claude-Code-GGUF",
            "files": [
                ("Qwen3.5-9B-Claude-Code-Q2_K.gguf", 3.827),
                ("Qwen3.5-9B-Claude-Code-Q3_K_M.gguf", 4.624),
                ("Qwen3.5-9B-Claude-Code-Q4_K_M.gguf", 5.629),
                ("Qwen3.5-9B-Claude-Code-Q5_K_M.gguf", 6.468),
                ("Qwen3.5-9B-Claude-Code-Q6_K.gguf", 7.359),
                ("Qwen3.5-9B-Claude-Code-Q8_0.gguf", 9.528),
                ("Qwen3.5-9B-Claude-Code-f16.gguf", 17.921),
            ],
            "downloads": 5662,
            "likes": 17,
            "desc": "Qwen3.5 9B Claude Code — community coding GGUF",
        },
    ],
    "codex": [
        {
            "repo": "TeichAI/Qwen3-8B-GPT-5-Codex-Distill-GGUF",
            "files": [
                ("Qwen3-8B-GPT-5-Codex-Distill.q3_k_s.gguf", 3.77),
                ("Qwen3-8B-GPT-5-Codex-Distill.q3_k_m.gguf", 4.124),
                ("Qwen3-8B-GPT-5-Codex-Distill.q4_k_m.gguf", 5.028),
                ("qwen3-8b.Q8_0.gguf", 8.71),
                ("Qwen3-8B-GPT-5-Codex-Distill.bf16.gguf", 16.388),
                ("qwen3-8b.F16.gguf", 16.388),
            ],
            "downloads": 2198,
            "likes": 2,
            "desc": "Qwen3 8B GPT-5 Codex distill — community coding GGUF",
        },
        {
            "repo": "TeichAI/Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill-GGUF",
            "files": [
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq2_xs.gguf", 1.354),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq2_m.gguf", 1.513),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq3_xs.gguf", 1.814),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.q3_k_s.gguf", 1.887),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq3_m.gguf", 1.963),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.q3_k_m.gguf", 2.076),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq4_xs.gguf", 2.271),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.iq4_nl.gguf", 2.381),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.q4_k_m.gguf", 2.497),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.q8_0.gguf", 4.28),
                ("qwen3-4b-thinking-2507.Q8_0.gguf", 4.28),
                ("Qwen3-4B-Thinking-2507-GPT-5.1-Codex-Max-Distill.bf16.gguf", 8.051),
            ],
            "downloads": 1625,
            "likes": 15,
            "desc": "Qwen3 4B Thinking GPT-5.1 Codex-Max distill — community coding GGUF",
        },
        {
            "repo": "ITLL/Opus4.7-GODs.Ghost.Codex-4B.GGuF",
            "files": [
                ("Opus4.7-Distill-GODsGhost-Codex-4B-Q4_K_M.gguf", 2.708),
                ("Opus4.7-Distill-GODsGhost-Codex-4B-Q5_K_M.gguf", 3.109),
                ("Opus4.7-GODs.Ghost.Codex.Distill.4B-Q8_0.gguf", 4.482),
            ],
            "downloads": 1313,
            "likes": 2,
            "desc": "Opus 4.7 GODs.Ghost Codex 4B — community coding GGUF",
        },
        {
            "repo": "armand0e/Gemma-3-4B-GPT-5-Codex-Distill-GGUF",
            "files": [
                ("Gemma-3-gpt-5-codex-distill-mmproj-bf16.gguf", 0.851),
                ("Gemma-3-gpt-5-codex-distill.Q4_K.gguf", 2.49),
                ("Gemma-3-gpt-5-codex-distill.Q8_0.gguf", 4.13),
                ("Gemma-3-gpt-5-codex-distill.BF16.gguf", 7.768),
                ("Gemma-3-gpt-5-codex-distill.F16.gguf", 7.768),
            ],
            "downloads": 1165,
            "likes": 1,
            "desc": "Gemma 3 4B GPT-5 Codex distill — community coding GGUF",
        },
    ],
}

# No exact ChatGPT-Astra-6.3 GGUF upload exists on Hugging Face; the fallback
# shows the closest verified community gpt-astra-6.x / ChatGPT-Astra-6 uploads.
_CURATED["chatgpt-astra-6-3"] = _CURATED["chatgpt-astra-6"]

# Verified Hugging Face GGUF repositories used when the live scan is offline.
# Sizes are single-file payload sizes in GB from the repository tree.
_SCAN_CURATED: list[dict[str, Any]] = [
    {
        "repo": "unsloth/Qwen3.8-27B-GGUF",
        "files": [
            ("Qwen3.8-27B-UD-IQ1_S.gguf", 6.192),
            ("Qwen3.8-27B-UD-IQ2_XXS.gguf", 7.206),
            ("Qwen3.8-27B-UD-IQ4_XS.gguf", 14.353),
            ("Qwen3.8-27B-UD-Q3_K_XL.gguf", 13.146),
            ("Qwen3.8-27B-Q4_0.gguf", 16.056),
            ("Qwen3.8-27B-UD-Q4_K_M.gguf", 16.564),
            ("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17.659),
            ("Qwen3.8-27B-UD-Q5_K_XL.gguf", 20.977),
            ("Qwen3.8-27B-UD-Q6_K_XL.gguf", 25.299),
            ("Qwen3.8-27B-Q8_0.gguf", 29.047),
            ("Qwen3.8-27B-UD-Q8_K_XL.gguf", 31.458),
        ],
        "downloads": 9454147,
        "likes": 6237,
        "desc": "Qwen3.8 27B — community GGUF (unsloth dynamic quants)",
    },
    {
        "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "files": [
            ("gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf", 9.922),
            ("gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf", 10.547),
            ("gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf", 12.907),
            ("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", 13.597),
            ("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16.948),
            ("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17.011),
            ("gemma-4-26B-A4B-it-UD-Q5_K_XL.gguf", 21.218),
            ("gemma-4-26B-A4B-it-Q8_0.gguf", 26.86),
            ("gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf", 27.636),
        ],
        "downloads": 6188503,
        "likes": 1412,
        "desc": "Gemma 4 26B-A4B IT — community GGUF (unsloth dynamic quants)",
    },
    {
        "repo": "ornith-ai/Ornith-1.5-9B-GGUF",
        "files": [
            ("Ornith-1.5-9B-Q4_K_M.gguf", 5.78),
            ("Ornith-1.5-9B-Q5_K_M.gguf", 6.643),
            ("Ornith-1.5-9B-Q6_K.gguf", 7.559),
            ("Ornith-1.5-9B-Q8_0.gguf", 9.786),
            ("Ornith-1.5-9B-BF16.gguf", 18.407),
        ],
        "downloads": 5073892,
        "likes": 3490,
        "desc": "Ornith 1.5 9B — community GGUF",
    },
    {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "files": [
            ("Qwen3.5-9B-UD-IQ2_XXS.gguf", 3.191),
            ("Qwen3.5-9B-UD-IQ2_M.gguf", 3.649),
            ("Qwen3.5-9B-UD-Q2_K_XL.gguf", 4.122),
            ("Qwen3.5-9B-Q3_K_S.gguf", 4.317),
            ("Qwen3.5-9B-Q3_K_M.gguf", 4.674),
            ("Qwen3.5-9B-UD-Q4_K_XL.gguf", 5.966),
            ("Qwen3.5-9B-Q4_K_M.gguf", 5.681),
            ("Qwen3.5-9B-Q5_K_M.gguf", 6.578),
            ("Qwen3.5-9B-Q6_K.gguf", 7.458),
            ("Qwen3.5-9B-Q8_0.gguf", 9.528),
            ("Qwen3.5-9B-UD-Q8_K_XL.gguf", 12.974),
            ("Qwen3.5-9B-BF16.gguf", 17.921),
        ],
        "downloads": 3287493,
        "likes": 1196,
        "desc": "Qwen3.5 9B — community GGUF (unsloth dynamic quants)",
    },
    {
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "files": [
            ("qwen2.5-coder-7b-instruct-q2_k.gguf", 3.016),
            ("qwen2.5-coder-7b-instruct-q3_k_m.gguf", 3.808),
            ("qwen2.5-coder-7b-instruct-q4_0.gguf", 4.431),
            ("qwen2.5-coder-7b-instruct-q4_k_m.gguf", 4.683),
            ("qwen2.5-coder-7b-instruct-q5_k_m.gguf", 5.445),
            ("qwen2.5-coder-7b-instruct-q6_k.gguf", 6.254),
            ("qwen2.5-coder-7b-instruct-q8_0.gguf", 8.099),
            ("qwen2.5-coder-7b-instruct-fp16.gguf", 15.238),
        ],
        "downloads": 550759,
        "likes": 700,
        "desc": "Qwen2.5 Coder 7B Instruct — official community GGUF for coding",
    },
    {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "files": [
            ("Llama-3.2-3B-Instruct-IQ4_XS.gguf", 1.829),
            ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2.019),
            ("Llama-3.2-3B-Instruct-Q5_K_M.gguf", 2.322),
            ("Llama-3.2-3B-Instruct-Q6_K.gguf", 2.644),
            ("Llama-3.2-3B-Instruct-Q8_0.gguf", 3.422),
            ("Llama-3.2-3B-Instruct-f16.gguf", 6.434),
        ],
        "downloads": 195571,
        "likes": 268,
        "desc": "Llama 3.2 3B Instruct — small GGUF for CPU laptops",
    },
    {
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "files": [
            ("DeepSeek-R1-Distill-Qwen-7B-IQ2_M.gguf", 2.78),
            ("DeepSeek-R1-Distill-Qwen-7B-Q3_K_M.gguf", 3.808),
            ("DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", 4.683),
            ("DeepSeek-R1-Distill-Qwen-7B-Q5_K_M.gguf", 5.445),
            ("DeepSeek-R1-Distill-Qwen-7B-Q6_K.gguf", 6.254),
            ("DeepSeek-R1-Distill-Qwen-7B-Q8_0.gguf", 8.099),
            ("DeepSeek-R1-Distill-Qwen-7B-f16.gguf", 15.238),
            ("DeepSeek-R1-Distill-Qwen-7B-f32.gguf", 30.468),
        ],
        "downloads": 142989,
        "likes": 153,
        "desc": "DeepSeek R1 Distill Qwen 7B — reasoning GGUF",
    },
    {
        "repo": "TeichAI/Qwen3-8B-GPT-5-Codex-Distill-GGUF",
        "files": [
            ("Qwen3-8B-GPT-5-Codex-Distill.q3_k_s.gguf", 3.77),
            ("Qwen3-8B-GPT-5-Codex-Distill.q4_k_m.gguf", 5.028),
            ("qwen3-8b.Q8_0.gguf", 8.71),
            ("Qwen3-8B-GPT-5-Codex-Distill.bf16.gguf", 16.388),
        ],
        "downloads": 2198,
        "likes": 2,
        "desc": "Qwen3 8B GPT-5 Codex distill — community coding GGUF",
    },
]

SCAN_URL = "https://huggingface.co/models?library=gguf&sort=downloads"
_SCAN_ROWS = 6
_SCAN_TTL = 300.0
_SCAN_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
_SCAN_SKIP_RE = re.compile(
    r"uncensored|abliterated|heretic|gsq[-_]?rco|(?:^|[/._-])mtp(?:$|[/._-])", re.I
)
_SCAN_ALLOWED_PIPELINES = {"", "text-generation", "image-text-to-text", "conversational"}
_SCAN_AUX_RE = re.compile(
    r"mmproj|vision|projector|\bmtp\b|-mtp-|_mtp_|imatrix|lora|adapter|dspark", re.I
)


_FIT_LABELS = {
    "fits": "Fits this system",
    "tight": "Tight — close other apps or expect swapping",
    "too_large": "Too large for this system's RAM",
}


def _gb(value: float) -> float:
    return round(float(value), 1)


def system_profile() -> dict[str, Any]:
    """Check local CPU, memory and GPU availability for model fit hints."""
    cpu_cores = os.cpu_count() or 1
    total_gb = 0.0
    avail_gb = 0.0
    try:
        import psutil  # type: ignore

        mem = psutil.virtual_memory()
        total_gb = mem.total / 1e9
        avail_gb = mem.available / 1e9
    except Exception:  # noqa: BLE001
        if platform.system() == "Windows":
            try:
                import ctypes

                class _MemoryStatusEx(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stats = _MemoryStatusEx()
                stats.dwLength = ctypes.sizeof(_MemoryStatusEx)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stats)):
                    total_gb = stats.ullTotalPhys / 1e9
                    avail_gb = stats.ullAvailPhys / 1e9
            except Exception:  # noqa: BLE001
                pass
        else:
            try:
                info: dict[str, int] = {}
                with open("/proc/meminfo", encoding="utf-8") as handle:
                    for line in handle:
                        key, _, rest = line.partition(":")
                        parts = rest.split()
                        if parts and key in ("MemTotal", "MemAvailable"):
                            info[key] = int(parts[0]) * 1024
                total_gb = info.get("MemTotal", 0) / 1e9
                avail_gb = info.get("MemAvailable", info.get("MemTotal", 0)) / 1e9
            except Exception:  # noqa: BLE001
                pass

    gpu: dict[str, Any] | None = None
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if out.returncode == 0 and out.stdout.strip():
                first = out.stdout.strip().splitlines()[0]
                name, _, vram_mb = first.partition(",")
                gpu = {
                    "vendor": "nvidia",
                    "name": name.strip() or "NVIDIA GPU",
                    "vram_gb": _gb(float(vram_mb.strip() or 0) / 1024),
                }
        except Exception:  # noqa: BLE001
            gpu = None

    accelerator = "nvidia" if gpu else "cpu"
    ram_text = f"{_gb(total_gb)} GB RAM ({_gb(avail_gb)} GB free)" if total_gb else "RAM unknown"
    gpu_text = (
        f"{gpu['name']} · {gpu['vram_gb']} GB VRAM"
        if gpu
        else "CPU only (no supported GPU detected)"
    )
    return {
        "platform": platform.system() or "unknown",
        "cpu_cores": cpu_cores,
        "ram_total_gb": _gb(total_gb),
        "ram_available_gb": _gb(avail_gb),
        "gpu": gpu,
        "accelerator": accelerator,
        "label": f"{cpu_cores} CPU cores · {ram_text} · {gpu_text}",
    }


def fit_for(size_gb: float, system: dict[str, Any]) -> str:
    """Classify a GGUF payload size against the checked system memory."""
    total = float(system.get("ram_total_gb") or 0)
    available = float(system.get("ram_available_gb") or 0)
    if total <= 0:
        return "unknown"
    needed = max(0.0, float(size_gb)) * 1.15 + 1.0
    if needed <= available * 0.9:
        return "fits"
    if needed <= total * 0.92:
        return "tight"
    return "too_large"


def _quant_from_name(name: str) -> str:
    match = _QUANT_RE.search(name.rsplit("/", 1)[-1].replace(".gguf", ""))
    return match.group(1).upper() if match else ""


def _hf_search(query: str) -> list[dict[str, Any]]:
    params = {
        "search": query,
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": 8,
    }
    resp = httpx.get(HF_API, params=params, timeout=5.0, follow_redirects=True)
    resp.raise_for_status()
    raw = resp.json()
    if isinstance(raw, dict):
        raw = raw.get("models") or raw.get("data") or []
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        repo = str(item.get("id") or item.get("modelId") or "").strip()
        parts = repo.split("/")
        if len(parts) != 2 or not all(_REPO_PART.fullmatch(p) for p in parts):
            continue
        out.append(
            {
                "repo": repo,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "tags": [str(t) for t in (item.get("tags") or []) if isinstance(t, str)][:8],
            }
        )
    return out


def _repo_files(repo: str) -> list[tuple[str, float]]:
    resp = httpx.get(
        f"{HF_API}/{repo}/tree/main",
        params={"recursive": "true"},
        timeout=5.0,
        follow_redirects=True,
    )
    resp.raise_for_status()
    raw = resp.json()
    files: list[tuple[str, float]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = str(item.get("path") or "")
        if not path.lower().endswith(".gguf"):
            continue
        size = float(item.get("size") or 0) / 1e9
        if size > 0:
            files.append((path, round(size, 3)))
    return files


def _curated_entry(repo: str) -> dict[str, Any] | None:
    for entries in _CURATED.values():
        for entry in entries:
            if entry["repo"] == repo:
                return entry
    return None


def _build_module(
    repo: str,
    files: list[tuple[str, float]],
    *,
    downloads: int = 0,
    likes: int = 0,
    system: dict[str, Any] | None = None,
    desc: str = "",
) -> dict[str, Any] | None:
    """Pick the best-fitting GGUF file from one repository as a module card."""
    if not files:
        return None
    system = system or system_profile()
    curated = _curated_entry(repo)
    # Ignore multimodal projector files when choosing the text model payload.
    main_files = [
        (name, size)
        for name, size in files
        if "mmproj" not in name.lower() and "vision" not in name.lower()
    ] or files
    ranked = []
    for name, size in main_files:
        fit = fit_for(size, system)
        ranked.append((name, size, fit))
    fitting = [item for item in ranked if item[2] == "fits"]
    chosen = max(fitting, key=lambda x: x[1]) if fitting else min(ranked, key=lambda x: x[1])
    name, size, fit = chosen
    quant = _quant_from_name(name)
    primary, categories = classify_hf(repo, desc or (curated or {}).get("desc", ""))
    model_ref = f"hf.co/{repo}" + (f":{quant}" if quant else "")
    return {
        "repo": repo,
        "model": model_ref,
        "quant": quant,
        "file": name,
        "size_gb": round(float(size), 2),
        "downloads": int(downloads or (curated or {}).get("downloads", 0) or 0),
        "likes": int(likes or (curated or {}).get("likes", 0) or 0),
        "desc": desc or (curated or {}).get("desc", "") or "Hugging Face GGUF module",
        "url": f"https://huggingface.co/{repo}",
        "category": primary,
        "categories": categories,
        "fit": fit,
        "fit_label": _FIT_LABELS.get(fit, fit),
        "recommended": fit == "fits",
    }


def _curated_modules(preset_id: str, system: dict[str, Any]) -> list[dict[str, Any]]:
    modules: list[dict[str, Any]] = []
    for entry in _CURATED.get(preset_id, []):
        built = _build_module(
            entry["repo"],
            list(entry.get("files") or []),
            downloads=int(entry.get("downloads") or 0),
            likes=int(entry.get("likes") or 0),
            system=system,
            desc=str(entry.get("desc") or ""),
        )
        if built:
            modules.append(built)
    return modules


def _sort_modules(modules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {"fits": 0, "tight": 1, "too_large": 2, "unknown": 3}
    return sorted(
        modules,
        key=lambda m: (order.get(m.get("fit", "unknown"), 3), -int(m.get("downloads") or 0)),
    )


def _search_preset(preset: dict[str, Any], system: dict[str, Any]) -> dict[str, Any]:
    preset_id = preset["id"]
    found: dict[str, dict[str, Any]] = {}
    live = False
    errors: list[str] = []
    for query in preset.get("queries", []):
        try:
            results = _hf_search(query)
            live = live or bool(results)
            for item in results:
                repo = item["repo"]
                if repo not in found:
                    found[repo] = item
                else:
                    found[repo]["downloads"] = max(
                        found[repo]["downloads"], item.get("downloads", 0)
                    )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{query}: {type(exc).__name__}")

    modules: list[dict[str, Any]] = []
    source = "live" if live else "curated"
    warning = ""
    if found:
        candidates = sorted(
            found.values(), key=lambda x: -int(x.get("downloads") or 0)
        )[:8]

        def inspect(item: dict[str, Any]):
            repo = item["repo"]
            try:
                files = _repo_files(repo)
            except Exception:  # noqa: BLE001
                curated = _curated_entry(repo)
                files = list((curated or {}).get("files") or [])
            return item, files

        with ThreadPoolExecutor(max_workers=min(6, max(1, len(candidates)))) as pool:
            inspected = list(pool.map(inspect, candidates))
        for item, files in inspected:
            built = _build_module(
                item["repo"],
                files,
                downloads=int(item.get("downloads") or 0),
                likes=int(item.get("likes") or 0),
                system=system,
            )
            if built:
                modules.append(built)
    if not modules:
        modules = _curated_modules(preset_id, system)
        if found:
            source = "curated"
        warning = (
            "Live Hugging Face lookup is unavailable right now; showing the "
            "last verified matching modules."
        )
    modules = _sort_modules(modules)
    recommended = [m for m in modules if m.get("recommended")]
    return {
        "id": preset_id,
        "label": preset["label"],
        "note": preset["note"],
        "queries": list(preset.get("queries", [])),
        "source": source,
        "warning": warning,
        "modules": modules,
        "recommended": recommended,
        "recommended_count": len(recommended),
    }


def recommendations(preset: str = "") -> dict[str, Any]:
    """Return system check + preset matches (live HF lookup with fallback)."""
    system = system_profile()
    wanted = preset.strip().lower()
    selected = [p for p in PRESETS if not wanted or p["id"] == wanted]

    def get(preset_def: dict[str, Any]) -> dict[str, Any]:
        key = preset_def["id"]
        now = time.time()
        with _CACHE_LOCK:
            cached = _PRESET_CACHE.get(key)
        if cached and now - cached[0] < _PRESET_TTL:
            # Refresh sizes/fit labels against current memory while reusing repos.
            fresh = dict(cached[1])
            rebuilt = []
            for module in fresh.get("modules", []):
                copy = dict(module)
                copy["fit"] = fit_for(copy.get("size_gb", 0), system)
                copy["fit_label"] = _FIT_LABELS.get(copy["fit"], copy["fit"])
                copy["recommended"] = copy["fit"] == "fits"
                rebuilt.append(copy)
            fresh["modules"] = _sort_modules(rebuilt)
            fresh["recommended"] = [m for m in fresh["modules"] if m.get("recommended")]
            fresh["recommended_count"] = len(fresh["recommended"])
            return fresh
        result = _search_preset(preset_def, system)
        with _CACHE_LOCK:
            _PRESET_CACHE[key] = (now, result)
        return result

    if selected:
        with ThreadPoolExecutor(max_workers=len(selected)) as pool:
            results = list(pool.map(get, selected))
    else:
        results = []
    return {
        "system": system,
        "presets": results,
        "checked_at": int(time.time()),
        "source": "live" if any(r.get("source") == "live" for r in results) else "curated",
    }


def _scan_files(files: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Usable payloads: skip helpers, and sum split shards into one module."""
    usable = [
        (name, size)
        for name, size in files
        if not _SCAN_AUX_RE.search(name) and float(size) >= 0.1
    ] or [
        (name, size)
        for name, size in files
        if "mmproj" not in name.lower() and "vision" not in name.lower()
    ]
    singles: list[tuple[str, float]] = []
    shard_groups: dict[str, list[tuple[str, float]]] = {}
    for name, size in usable:
        if _SHARD_RE.search(name):
            key = f"{os.path.dirname(name)}::{_quant_from_name(name)}"
            shard_groups.setdefault(key, []).append((name, size))
        else:
            singles.append((name, size))
    sharded: list[tuple[str, float]] = []
    for group in shard_groups.values():
        if len(group) < 2:
            # Incomplete shard set: skip rather than advertise a partial module.
            continue
        total = round(sum(float(size) for _, size in group), 3)
        sharded.append((group[0][0], total))
    return singles + sharded


def _scan_curated_entry(repo: str) -> dict[str, Any] | None:
    for entry in _SCAN_CURATED:
        if entry["repo"] == repo:
            return entry
    return None


def _hf_top_gguf(limit: int = 20) -> list[dict[str, Any]]:
    """Read the most downloaded GGUF chat/coding repositories from Hugging Face."""
    params = {
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": max(40, limit * 2),
    }
    resp = httpx.get(HF_API, params=params, timeout=6.0, follow_redirects=True)
    resp.raise_for_status()
    raw = resp.json()
    if isinstance(raw, dict):
        raw = raw.get("models") or raw.get("data") or []
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        repo = str(item.get("id") or item.get("modelId") or "").strip()
        parts = repo.split("/")
        if len(parts) != 2 or not all(_REPO_PART.fullmatch(p) for p in parts):
            continue
        tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
        pipeline = str(item.get("pipeline_tag") or "")
        if pipeline not in _SCAN_ALLOWED_PIPELINES:
            continue
        if _SCAN_SKIP_RE.search(repo + " " + " ".join(tags)):
            continue
        out.append(
            {
                "repo": repo,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
            }
        )
        if len(out) >= limit:
            break
    return out


def _refresh_scan_fit(modules: list[dict[str, Any]], system: dict[str, Any]) -> list[dict[str, Any]]:
    refreshed = []
    for module in modules:
        copy = dict(module)
        copy["fit"] = fit_for(copy.get("size_gb", 0), system)
        copy["fit_label"] = _FIT_LABELS.get(copy["fit"], copy["fit"])
        copy["recommended"] = copy["fit"] == "fits"
        refreshed.append(copy)
    return refreshed


def _scan_curated(system: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    top: list[dict[str, Any]] = []
    largest: list[dict[str, Any]] = []
    for entry in _SCAN_CURATED:
        files = _scan_files(list(entry.get("files") or []))
        if not files:
            continue
        common = {
            "downloads": int(entry.get("downloads") or 0),
            "likes": int(entry.get("likes") or 0),
            "system": system,
            "desc": str(entry.get("desc") or ""),
        }
        built = _build_module(entry["repo"], files, **common)
        if built:
            top.append(built)
        biggest = max(files, key=lambda item: item[1])
        big_mod = _build_module(entry["repo"], [biggest], **common)
        if big_mod:
            big_mod["size_gb"] = round(float(biggest[1]), 2)
            largest.append(big_mod)
    top.sort(key=lambda m: (-int(m.get("downloads") or 0), -float(m.get("size_gb") or 0)))
    largest.sort(key=lambda m: (-float(m.get("size_gb") or 0), -int(m.get("downloads") or 0)))
    return top[:_SCAN_ROWS], largest[:_SCAN_ROWS]


def scan_hf(refresh: bool = False) -> dict[str, Any]:
    """Automatically scan Hugging Face for top and largest GGUF modules."""
    system = system_profile()
    now = time.time()
    if not refresh:
        with _CACHE_LOCK:
            cached = _SCAN_CACHE.get("scan")
        if cached and now - cached[0] < _SCAN_TTL:
            fresh = dict(cached[1])
            fresh["system"] = system
            fresh["top"] = _refresh_scan_fit(fresh.get("top", []), system)
            fresh["largest"] = _refresh_scan_fit(fresh.get("largest", []), system)
            return fresh

    top: list[dict[str, Any]] = []
    largest: list[dict[str, Any]] = []
    source = "curated"
    warning = ""
    scanned = 0
    try:
        candidates = _hf_top_gguf(20)
    except Exception:  # noqa: BLE001
        candidates = []
    if candidates:
        def inspect(item: dict[str, Any]):
            repo = item["repo"]
            try:
                files = _repo_files(repo)
            except Exception:  # noqa: BLE001
                curated = _scan_curated_entry(repo)
                files = list((curated or {}).get("files") or [])
            return item, _scan_files(files)

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(candidates)))) as pool:
            inspected = list(pool.map(inspect, candidates))
        for item, files in inspected:
            if not files:
                continue
            scanned += 1
            common = {
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "system": system,
            }
            built = _build_module(item["repo"], files, **common)
            if built:
                top.append(built)
            biggest = max(files, key=lambda pair: pair[1])
            big_mod = _build_module(item["repo"], [biggest], **common)
            if big_mod:
                big_mod["size_gb"] = round(float(biggest[1]), 2)
                largest.append(big_mod)
        if top:
            source = "live"

    top.sort(key=lambda m: (-int(m.get("downloads") or 0), -float(m.get("size_gb") or 0)))
    largest.sort(key=lambda m: (-float(m.get("size_gb") or 0), -int(m.get("downloads") or 0)))
    top = top[:_SCAN_ROWS]
    largest = largest[:_SCAN_ROWS]
    if not top or not largest:
        curated_top, curated_largest = _scan_curated(system)
        top = top or curated_top
        largest = largest or curated_largest
        if source == "live":
            source = "curated"
        warning = (
            "Live Hugging Face scan is unavailable right now; showing verified "
            "GGUF modules from the last check."
        )

    result = {
        "top": top,
        "largest": largest,
        "source": source,
        "warning": warning,
        "system": system,
        "checked_at": int(time.time()),
        "scanned": scanned,
        "huggingface_url": SCAN_URL,
        "notice": (
            "Go to Hugging Face, pick the module you want, and we'll download "
            "and set it up for you."
        ),
    }
    with _CACHE_LOCK:
        _SCAN_CACHE["scan"] = (now, result)
    return result

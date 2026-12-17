"""Curated Strata model catalog and Hugging Face download categories.

The catalog and provider guidance are adapted from the public Strata project
(https://github.com/Niko1221/Strata), pinned at commit
4f07a6b1821ddb9f367ed113d68341d7761b1ceb (release 0.2.33, engine 0.1.83).
Strata is distributed under the MIT License:

MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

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

This module is a read-only reference/adapter: it lists Strata's supported
model families, packs and provider order so Bennu can organize downloads by
category. It does not install, download or start the Strata GPU engine.
"""

from __future__ import annotations

import re
from typing import Any

STRATA_REPO = "https://github.com/Niko1221/Strata"
STRATA_COMMIT = "4f07a6b1821ddb9f367ed113d68341d7761b1ceb"
STRATA_VERSION = "0.2.33"
STRATA_LICENSE = "MIT"
STRATA_COPYRIGHT = "Copyright (c) 2026 Niko1221 and the Strata contributors"

# Provider preference documented by Strata (an explicit project preference,
# not a measured quality ranking).
STRATA_PROVIDER_ORDER = [
    "ISTA-DASLab",
    "Unsloth",
    "Gyro / agentionai",
    "Other providers",
]

# Shared download categories used by the Hugging Face search and Strata catalog.
HF_CATEGORIES: list[dict[str, str]] = [
    {"id": "all", "label": "All", "desc": "Every matched model"},
    {"id": "coding", "label": "Coding", "desc": "Code generation, edits and debugging"},
    {
        "id": "reasoning",
        "label": "Reasoning",
        "desc": "Step-by-step reasoning and math",
    },
    {
        "id": "vision",
        "label": "Vision",
        "desc": "Image understanding and multimodal chat",
    },
    {"id": "chat", "label": "Chat", "desc": "General conversation and writing"},
    {"id": "embedding", "label": "Embedding", "desc": "Search, RAG and memory vectors"},
    {
        "id": "small",
        "label": "Small (CPU)",
        "desc": "Up to ~3B parameters for CPU-only laptops",
    },
    {
        "id": "strata",
        "label": "Strata picks",
        "desc": "Strata model families (GPU engine required)",
    },
]

_CATEGORY_LABELS = {c["id"]: c["label"] for c in HF_CATEGORIES}
_SMALL_MAX_B = 3.0
_SIZE_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "embedding": (
        "embed",
        "bge-",
        "/bge",
        "e5-",
        "gte-",
        "sentence-transformer",
        "text-embedding",
        "nomic-embed",
    ),
    "vision": (
        "-vl",
        "vision",
        "llava",
        "multimodal",
        "mmproj",
        "internvl",
        "moondream",
        "pixtral",
        "minicpm-v",
        "gemma-3",
        "gemma3",
    ),
    "coding": (
        "coder",
        "code-",
        "code_",
        "codellama",
        "starcoder",
        "devstral",
        "codeqwen",
        "deepseek-coder",
    ),
    "reasoning": (
        "deepseek-r1",
        "-r1",
        "qwq",
        "reason",
        "thinking",
        "math",
        "distill",
        "marco-o1",
    ),
}


def _text(repo: str, desc: str = "", tags: list[str] | None = None) -> str:
    return f"{repo} {desc} {' '.join(tags or [])}".lower()


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def model_small(text: str) -> bool:
    """True when a model name/tag advertises <= 3B parameters."""
    for match in _SIZE_RE.finditer(text):
        try:
            if float(match.group(1)) <= _SMALL_MAX_B:
                return True
        except ValueError:
            continue
    return False


def classify_hf(
    repo: str,
    desc: str = "",
    tags: list[str] | None = None,
    explicit: str = "",
) -> tuple[str, list[str]]:
    """Return (primary category, all matching categories) for a GGUF repo."""
    text = _text(repo, desc, tags)
    cats: list[str] = []
    if explicit and explicit in _CATEGORY_LABELS and explicit not in ("all", "strata"):
        cats.append(explicit)
    # Specific technical matches first; chat is the fallback.
    if _has_word(text, _KEYWORDS["embedding"]) and "embedding" not in cats:
        cats.append("embedding")
    if _has_word(text, _KEYWORDS["vision"]) and "vision" not in cats:
        cats.append("vision")
    if (
        _has_word(text, _KEYWORDS["coding"])
        or re.search(r"(?<![a-z0-9])code(?![a-z0-9])", text)
    ) and "coding" not in cats:
        cats.append("coding")
    if _has_word(text, _KEYWORDS["reasoning"]) and "reasoning" not in cats:
        cats.append("reasoning")
    if not cats:
        cats.append("chat")
    if model_small(text) and "small" not in cats:
        cats.append("small")
    primary = cats[0] if cats else "chat"
    return primary, cats


def category_facets(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Counts for every category chip, always in the shared order."""
    facets: list[dict[str, Any]] = []
    for cat in HF_CATEGORIES:
        cid = cat["id"]
        if cid == "all":
            count = len(models)
        elif cid == "strata":
            count = len(STRATA_FAMILIES)
        else:
            count = sum(
                1
                for m in models
                if cid in (m.get("categories") or [m.get("category", "")])
                or m.get("category") == cid
            )
        facets.append({"id": cid, "label": cat["label"], "count": count})
    return facets


def category_list() -> list[dict[str, str]]:
    return [dict(c) for c in HF_CATEGORIES]


# ---------------------------------------------------------------------------
# Strata model families (read-only reference from the pinned checkout)
# ---------------------------------------------------------------------------

STRATA_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "qwen4-35b-a3b",
        "title": "Qwen4-35B-A3B",
        "category": "chat",
        "categories": ["chat", "coding", "reasoning"],
        "summary": (
            "Strata's flagship 35B-A3B family with Compact, Balanced and Ultra "
            "packs; every pack starts on a 6 GiB graphics card or a 16 GiB Mac."
        ),
        "hardware": "NVIDIA RTX 20/30/40/50, AMD RX 6000/7000/9000 & Strix Halo, Intel Arc (Linux), Apple silicon M1+",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {
                "provider": "Strata",
                "quant": "Compact",
                "size": "11.49 GB",
                "note": "12 GiB graphics card",
            },
            {
                "provider": "Strata",
                "quant": "Balanced",
                "size": "22.64 GB",
                "note": "24 GiB graphics card",
            },
            {
                "provider": "Strata",
                "quant": "Ultra",
                "size": "28.08 GB",
                "note": "32 GiB graphics card",
            },
            {"provider": "Unsloth", "quant": "UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS"},
        ],
        "links": [
            {
                "label": "Strata packs on Hugging Face",
                "url": "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata",
            },
            {
                "label": "Qwen4 guide",
                "url": "https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md",
            },
        ],
    },
    {
        "id": "qwen3.8-flash-next",
        "title": "Qwen3.8-Flash-Next",
        "category": "coding",
        "categories": ["coding", "reasoning", "chat"],
        "summary": (
            "Strata's primary Flash-Next family for chat, coding and tools. A "
            "Coder variant (IQ1_M) is specialized for code and weaker outside it."
        ),
        "hardware": "NVIDIA (Windows/Linux, DGX Spark), AMD (Windows/Linux, Ryzen AI Max), Intel Arc (Linux), Apple silicon M1+",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {
                "provider": "ISTA-DASLab",
                "quant": "Q2_0 / IQ2_XS / IQ3_XXS / IQ3_S",
                "note": "Recommended first; Coder IQ1_M for coding",
            },
            {
                "provider": "Unsloth",
                "quant": "UD-IQ4_XS / UD-Q4_K_XL / UD-Q5_K_XL / UD-Q6_K_XL / Q8_0",
            },
            {
                "provider": "Gyro / agentionai",
                "quant": "Gyro-S / Gyro-M",
                "note": "Memory-saving fallback; slower",
            },
            {
                "provider": "Other",
                "quant": "Swift 1.5, NVFP4 (NVIDIA only), OrcaRouter (manual)",
            },
        ],
        "links": [
            {
                "label": "Model guide",
                "url": "https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md",
            },
            {
                "label": "Quantization guide",
                "url": "https://github.com/Niko1221/Strata/blob/main/docs/QUANTS.md",
            },
        ],
    },
    {
        "id": "hy4-flash",
        "title": "Tencent Hy4-Flash",
        "category": "reasoning",
        "categories": ["reasoning", "chat"],
        "summary": (
            "Tencent Hy4-Flash Strata packs sized by system RAM (SQ-64, SQ-96, "
            "SQ-128) for 8, 12 or 16 GiB graphics cards."
        ),
        "hardware": "NVIDIA and AMD with 8/12/16 GiB graphics cards and 64-128 GiB RAM",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {
                "provider": "Strata",
                "quant": "SQ-64",
                "size": "64 GiB RAM",
                "note": "8, 12 or 16 GiB GPU",
            },
            {
                "provider": "Strata",
                "quant": "SQ-96",
                "size": "96 GiB RAM",
                "note": "8 or 12 GiB GPU",
            },
            {
                "provider": "Strata",
                "quant": "SQ-128",
                "size": "128 GiB RAM",
                "note": "8 or 12 GiB GPU",
            },
        ],
        "links": [
            {
                "label": "Strata packs on Hugging Face",
                "url": "https://huggingface.co/strata-engine/Hy4-Flash-Strata",
            },
        ],
    },
    {
        "id": "qwen3.6-35b-a3b",
        "title": "Qwen3.6-35B-A3B",
        "category": "reasoning",
        "categories": ["reasoning", "coding", "chat"],
        "summary": "Strata's Qwen3.6 MoE family with Unsloth packs; runs on NVIDIA and AMD.",
        "hardware": "NVIDIA and AMD on Windows/Linux (no Intel Arc or Apple silicon)",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {"provider": "Unsloth", "quant": "UD-Q4_K_XL / UD-Q6_K_XL / Q8_0"},
        ],
        "links": [
            {
                "label": "Qwen3.6 guide",
                "url": "https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md",
            },
        ],
    },
    {
        "id": "ornith-1.5-35b-a3b",
        "title": "Ornith-1.5-35B-A3B",
        "category": "coding",
        "categories": ["coding", "reasoning"],
        "summary": (
            "Ornith AI (MIT) model using the same architecture and engine path "
            "as Qwen3.6-35B-A3B; listed in the Qwen3.6 family selector."
        ),
        "hardware": "Same path as Qwen3.6-35B-A3B (NVIDIA and AMD)",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {"provider": "Ornith AI", "quant": "Q4_K_M / Q5_K_M / Q6_K / Q8_0"},
        ],
        "links": [
            {
                "label": "Ornith sizes and setup",
                "url": "https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md#ornith-15-35b-a3b",
            },
        ],
    },
    {
        "id": "inkling-2-mini",
        "title": "Inkling 2 Mini",
        "category": "vision",
        "categories": ["vision", "chat", "coding"],
        "summary": (
            "Thinking Machines Inkling-2-Mini: Strata SQ packs, GSQ-RCO and "
            "Unsloth GGUF builds; a 4 GiB card is enough to start."
        ),
        "hardware": "Strata SQ-20 for 24 GiB, SQ-15 for 16 GiB, SQ-10 for 12 GiB; starts on 4 GiB",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {"provider": "Strata", "quant": "SQ-20", "size": "19.37 GB"},
            {"provider": "Strata", "quant": "SQ-15", "size": "14.35 GB"},
            {"provider": "Strata", "quant": "SQ-10", "size": "10.47 GB"},
            {"provider": "GSQ-RCO", "quant": "IQ3_S", "size": "11.43 GB"},
            {"provider": "Unsloth", "quant": "UD-Q4_K_XL", "size": "17.63 GB"},
        ],
        "links": [
            {
                "label": "Strata packs on Hugging Face",
                "url": "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata",
            },
            {
                "label": "GSQ-RCO GGUF",
                "url": "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
            },
            {
                "label": "Unsloth GGUF",
                "url": "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF",
            },
        ],
    },
    {
        "id": "ling-3.2-air",
        "title": "Ling-3.2-Air",
        "category": "reasoning",
        "categories": ["reasoning", "coding", "chat"],
        "summary": (
            "inclusionAI Ling-3.2-Air (104B-A7.4B, .strata v1.1): one SQ-96 "
            "file for every PC; the engine places experts by available memory. "
            "Runs on NVIDIA, AMD and Apple silicon."
        ),
        "hardware": "NVIDIA, AMD Radeon and Apple silicon (no Intel Arc engine yet)",
        "engine": "Strata engine (GPU required)",
        "packs": [
            {
                "provider": "Strata",
                "quant": "SQ-96",
                "note": "Single .strata build; --tier / --thinking supported",
            },
        ],
        "links": [
            {"label": "Strata repository", "url": STRATA_REPO},
        ],
    },
]


def _match_text(family: dict[str, Any], q: str) -> bool:
    if not q:
        return True
    haystack = " ".join(
        [
            str(family.get("id", "")),
            str(family.get("title", "")),
            str(family.get("summary", "")),
            str(family.get("hardware", "")),
            " ".join(
                str(p.get("quant", "")) + " " + str(p.get("provider", ""))
                for p in family.get("packs", [])
            ),
        ]
    ).lower()
    return all(part in haystack for part in q.lower().split())


def catalog(query: str = "", category: str = "") -> dict[str, Any]:
    """Return the filtered Strata family catalog and attribution metadata."""
    q = str(query or "").strip()[:80]
    cat = str(category or "").strip().lower()
    families = [f for f in STRATA_FAMILIES if _match_text(f, q)]
    if cat and cat not in ("all", "strata"):
        families = [
            f
            for f in families
            if cat in (f.get("categories") or [f.get("category", "")])
            or f.get("category") == cat
        ]
    counts = []
    for entry in HF_CATEGORIES:
        if entry["id"] in ("all", "strata"):
            continue
        if entry["id"] == "small":
            # Strata packs are all far above the 3B CPU-friendly threshold.
            count = 0
        else:
            count = sum(
                1
                for f in STRATA_FAMILIES
                if entry["id"] in (f.get("categories") or [f.get("category", "")])
                or f.get("category") == entry["id"]
            )
        counts.append({"id": entry["id"], "label": entry["label"], "count": count})
    return {
        "families": families,
        "categories": counts,
        "provider_order": list(STRATA_PROVIDER_ORDER),
        "source": {
            "repo": STRATA_REPO,
            "commit": STRATA_COMMIT,
            "version": STRATA_VERSION,
            "license": STRATA_LICENSE,
            "copyright": STRATA_COPYRIGHT,
        },
        "notice": (
            "Strata catalog adapted from the MIT-licensed Strata project "
            f"(v{STRATA_VERSION}, commit {STRATA_COMMIT[:12]}). Read-only reference: "
            "the Strata engine needs a supported GPU and its packs are 10-128 GB, "
            "so Bennu does not install or start Strata and does not pull these "
            "packs through Ollama. Use the other categories for CPU-friendly GGUF downloads."
        ),
    }

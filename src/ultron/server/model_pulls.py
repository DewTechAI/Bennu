"""Model download jobs: custom/Hugging Face references, queue, live progress.

New models are pulled through Ollama's streaming ``/api/pull`` endpoint in a
single background worker so progress can be reported to the UI (download
button + sidebar corner) without blocking the HTTP request. The legacy
``POST /v1/models/pull`` endpoint is untouched for compatibility.

Only explicit model names / Hugging Face references are accepted. Everything
is passed to Ollama as JSON; no shell is involved.
"""

from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import parse_qs

import httpx

from ultron.server.strata_catalog import category_facets, classify_hf

_ACTIVE = ("queued", "starting", "pulling")
_SAFE_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:+-]{0,199}$")
_HF_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?huggingface\.co/([^?#\s]+)(?:\?([^\s#]*))?",
    re.I,
)
_REPO_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUANT_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUANT_IN_FILE = re.compile(
    r"(?:^|[-_.])((?:IQ\d(?:_[A-Z0-9]+)+|Q\d(?:_[A-Z0-9]+)+|F16|F32|BF16))\.gguf$",
    re.I,
)

_JOBS: dict[str, dict[str, Any]] = {}
_ORDER: list[str] = []
_QUEUE: "queue.Queue[tuple[str, str]]" = queue.Queue()
_LOCK = threading.Lock()
_WORKER: threading.Thread | None = None


# ---------------------------------------------------------------------------
# Reference normalization
# ---------------------------------------------------------------------------


def normalize_model_ref(raw: str) -> str:
    """Turn user input into an Ollama model reference.

    Accepts regular Ollama names (``qwen2.5:3b``), ``hf.co/owner/repo:QUANT``
    and Hugging Face links such as
    ``https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF`` or a direct
    ``.../blob/main/model-Q4_K_M.gguf`` link. Hugging Face links normalize to
    ``hf.co/owner/repo[:quant]``.
    """
    text = str(raw or "").strip().strip("\"'").strip()
    if not text:
        raise ValueError("Enter a model name or Hugging Face link.")
    if len(text) > 200:
        raise ValueError("Model reference is too long (200 characters max).")

    url = _HF_URL.match(text)
    if url:
        if url.end() != len(text):
            raise ValueError(
                "Use hf.co/owner/repo:Q4_K_M or a Hugging Face link "
                "(no spaces or trailing text)."
            )
        path, query = url.group(1), url.group(2) or ""
        segments = [s for s in path.strip("/").split("/") if s]
        if len(segments) < 2:
            raise ValueError(
                "Hugging Face link needs owner/repo, e.g. "
                "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF"
            )
        owner, repo = segments[0], segments[1]
        quant = ""
        if ":" in repo:
            repo, quant = repo.split(":", 1)
        if not _REPO_PART.fullmatch(owner) or not _REPO_PART.fullmatch(repo):
            raise ValueError("That Hugging Face repository name looks invalid.")
        if not quant:
            for segment in segments[2:]:
                if segment.lower().endswith(".gguf"):
                    found = _QUANT_IN_FILE.search(segment)
                    if found:
                        quant = found.group(1)
                    break
        if not quant and query:
            values = parse_qs(query).get("quant") or parse_qs(query).get("q")
            if values:
                quant = values[0]
            else:
                # Handle a stray ":quant" suffix on the whole URL.
                tail = text.rsplit(":", 1)[-1]
                if _QUANT_PART.fullmatch(tail) and "/" not in tail:
                    quant = tail
        if quant and not _QUANT_PART.fullmatch(quant):
            raise ValueError("Quantization tag looks invalid (e.g. Q4_K_M).")
        return f"hf.co/{owner}/{repo}" + (f":{quant}" if quant else "")

    if text.lower().startswith("hf.co/"):
        if not _SAFE_REF.fullmatch(text):
            raise ValueError(
                "Use hf.co/owner/repo:Q4_K_M (no spaces or shell characters)."
            )
        body = text[len("hf.co/") :]
        parts = body.split(":", 1)
        repo_parts = [p for p in parts[0].strip("/").split("/") if p]
        if len(repo_parts) < 2 or not all(_REPO_PART.fullmatch(p) for p in repo_parts):
            raise ValueError("Use hf.co/owner/repo:Q4_K_M.")
        if len(parts) == 2 and not _QUANT_PART.fullmatch(parts[1]):
            raise ValueError("Quantization tag looks invalid (e.g. Q4_K_M).")
        return text

    if not _SAFE_REF.fullmatch(text) or text.startswith("-"):
        raise ValueError(
            "Use a model name like qwen2.5:3b or hf.co/owner/repo:Q4_K_M "
            "(no spaces or shell characters)."
        )
    return text


def is_hf_ref(model: str) -> bool:
    return str(model or "").lower().startswith("hf.co/")


# ---------------------------------------------------------------------------
# Hugging Face GGUF discovery
# ---------------------------------------------------------------------------


def _hf_item(
    repo: str,
    *,
    quant: str = "",
    desc: str = "",
    downloads: int = 0,
    likes: int = 0,
    tags: list[str] | None = None,
    category: str = "",
    sizes_gb: dict[str, float] | None = None,
) -> dict[str, Any]:
    primary, categories = classify_hf(repo, desc, tags, explicit=category)
    sizes = {
        str(k).upper(): round(float(v), 2)
        for k, v in (sizes_gb or {}).items()
        if float(v or 0) > 0
    }
    default_quant = (quant or "Q4_K_M").upper()
    size_gb = sizes.get(default_quant)
    return {
        "repo": repo,
        "model": f"hf.co/{repo}",
        "quant": quant,
        "size_gb": size_gb,
        "sizes_gb": sizes,
        "desc": desc,
        "downloads": int(downloads),
        "likes": int(likes),
        "url": f"https://huggingface.co/{repo}",
        "category": primary,
        "categories": categories,
    }


_HF_CURATED: list[dict[str, Any]] = [
    _hf_item(
        "bartowski/Llama-3.2-1B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Llama 3.2 1B — tiny and fast",
    ),
    _hf_item(
        "bartowski/Llama-3.2-3B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Llama 3.2 3B — fast general chat",
    ),
    _hf_item(
        "Qwen/Qwen2.5-3B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Qwen 2.5 3B — balanced chat",
    ),
    _hf_item(
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        quant="Q4_K_M",
        desc="TinyLlama 1.1B — CPU-friendly chat",
    ),
    _hf_item(
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Qwen 2.5 Coder 7B — coding",
    ),
    _hf_item(
        "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Qwen 2.5 Coder 1.5B — small coding model",
    ),
    _hf_item(
        "bartowski/deepseek-coder-6.7b-instruct-GGUF",
        quant="Q4_K_M",
        desc="DeepSeek Coder 6.7B — coding",
    ),
    _hf_item(
        "bartowski/Llama-3.2-11B-Vision-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Llama 3.2 11B Vision — images (large)",
    ),
    _hf_item(
        "lmstudio-community/gemma-3-4b-it-GGUF",
        quant="Q4_K_M",
        desc="Gemma 3 4B — multimodal chat",
    ),
    _hf_item(
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        quant="Q4_K_M",
        desc="Llama 3.1 8B — general assistant",
    ),
    _hf_item(
        "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        quant="Q4_K_M",
        desc="Mistral 7B — general chat",
    ),
    _hf_item(
        "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        quant="Q4_K_M",
        desc="DeepSeek R1 7B — reasoning",
    ),
    _hf_item(
        "bartowski/Phi-4-mini-instruct-GGUF",
        quant="Q4_K_M",
        desc="Phi-4 mini — compact reasoning",
    ),
    _hf_item(
        "nomic-ai/nomic-embed-text-v1.5-GGUF",
        quant="F16",
        desc="Nomic Embed Text v1.5 — embeddings for memory and RAG",
    ),
]
_HF_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_HF_TTL = 300.0
_HF_LOCK = threading.Lock()

# Verified GGUF download sizes (GB) for the offline curated list, read from
# Hugging Face's file tree at build time.
_CURATED_SIZES: dict[str, dict[str, float]] = {
    "bartowski/Llama-3.2-1B-Instruct-GGUF": {
        "Q4_K_M": 0.81,
        "Q4_K_S": 0.78,
        "Q5_K_M": 0.91,
        "Q8_0": 1.32,
        "F16": 2.48,
    },
    "bartowski/Llama-3.2-3B-Instruct-GGUF": {
        "Q4_K_M": 2.02,
        "Q4_K_S": 1.93,
        "Q5_K_M": 2.32,
        "Q8_0": 3.42,
        "F16": 6.43,
    },
    "Qwen/Qwen2.5-3B-Instruct-GGUF": {
        "Q4_K_M": 2.1,
        "Q5_K_M": 2.44,
        "Q8_0": 3.62,
    },
    "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF": {
        "Q4_K_M": 0.67,
        "Q4_K_S": 0.64,
        "Q5_K_M": 0.78,
        "Q8_0": 1.17,
    },
    "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF": {
        "Q4_K_M": 9.36,
        "Q5_K_M": 10.88,
        "Q8_0": 16.2,
    },
    "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF": {
        "Q4_K_M": 0.99,
        "Q4_K_S": 0.94,
        "Q5_K_M": 1.13,
        "Q8_0": 1.65,
        "F16": 3.09,
    },
    "lmstudio-community/gemma-3-4b-it-GGUF": {
        "Q4_K_M": 2.49,
        "Q8_0": 4.13,
    },
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF": {
        "Q4_K_M": 4.92,
        "Q4_K_S": 4.69,
        "Q5_K_M": 5.73,
        "Q8_0": 8.54,
    },
    "bartowski/Mistral-7B-Instruct-v0.3-GGUF": {
        "Q4_K_M": 4.37,
        "Q4_K_S": 4.14,
        "Q5_K_M": 5.14,
        "Q8_0": 7.7,
    },
    "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF": {
        "Q4_K_M": 4.68,
        "Q4_K_S": 4.46,
        "Q5_K_M": 5.44,
        "Q8_0": 8.1,
        "F16": 15.24,
    },
    "nomic-ai/nomic-embed-text-v1.5-GGUF": {
        "Q4_K_M": 0.08,
        "Q4_K_S": 0.08,
        "Q5_K_M": 0.1,
        "Q8_0": 0.15,
        "F16": 0.27,
    },
}
for _entry in _HF_CURATED:
    _entry["sizes_gb"] = dict(_CURATED_SIZES.get(_entry["repo"], {}))
    _entry["size_gb"] = _entry["sizes_gb"].get(
        (_entry.get("quant") or "Q4_K_M").upper()
    )
del _entry

_QUANT_PATH_RE = re.compile(
    r"(?:^|[-_./])((?:IQ\d|Q\d)(?:_[A-Za-z0-9]+)+|Q\d_\d|F16|F32|BF16)(?=$|[-_./])",
    re.I,
)
_GGUF_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
_GGUF_AUX_RE = re.compile(
    r"mmproj|projector|imatrix|lora|adapter|(?:^|[/._-])(?:mtp|dflash)(?:$|[/._-])",
    re.I,
)
_SIZE_TTL = 1800.0
_SIZE_FAIL_TTL = 120.0
_SIZE_CACHE: dict[str, tuple[float, dict[str, float]]] = {}
_SIZE_LOCK = threading.Lock()


def _gguf_sizes_from_tree(raw: Any) -> dict[str, float]:
    """Extract per-quantization download sizes (GB) from a HF file tree."""
    singles: dict[str, float] = {}
    shards: dict[tuple[str, str], list[float]] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = str(item.get("path") or "")
        if not path.lower().endswith(".gguf") or _GGUF_AUX_RE.search(path):
            continue
        try:
            size = float(item.get("size") or 0) / 1e9
        except (TypeError, ValueError):
            continue
        if size < 0.05:
            continue
        match = _QUANT_PATH_RE.search(path[:-5]) or _QUANT_PATH_RE.search(path)
        if not match:
            continue
        quant = match.group(1).upper()
        if _GGUF_SHARD_RE.search(path):
            shards.setdefault((os.path.dirname(path), quant), []).append(size)
        else:
            singles[quant] = max(singles.get(quant, 0.0), size)
    for (_, quant), parts in shards.items():
        if len(parts) < 2:
            continue
        singles[quant] = max(singles.get(quant, 0.0), sum(parts))
    return {quant: round(value, 2) for quant, value in singles.items() if value > 0}


def _fetch_repo_sizes(repo: str) -> dict[str, float]:
    now = time.time()
    with _SIZE_LOCK:
        cached = _SIZE_CACHE.get(repo)
        if cached and now - cached[0] < (_SIZE_TTL if cached[1] else _SIZE_FAIL_TTL):
            return dict(cached[1])
    sizes: dict[str, float] = {}
    try:
        resp = httpx.get(
            f"https://huggingface.co/api/models/{repo}/tree/main",
            params={"recursive": "true"},
            timeout=3.0,
            follow_redirects=True,
        )
        resp.raise_for_status()
        sizes = _gguf_sizes_from_tree(resp.json())
    except Exception:  # noqa: BLE001
        sizes = {}
    with _SIZE_LOCK:
        _SIZE_CACHE[repo] = (time.time(), dict(sizes))
    return sizes


def _attach_sizes(models: list[dict[str, Any]]) -> None:
    repos = [str(m.get("repo") or "") for m in models]
    if not repos:
        return
    with ThreadPoolExecutor(max_workers=min(10, len(repos))) as pool:
        resolved = list(pool.map(_fetch_repo_sizes, repos))
    for model, raw_sizes in zip(models, resolved):
        sizes = {
            str(k).upper(): round(float(v), 2)
            for k, v in (raw_sizes or {}).items()
            if float(v or 0) > 0
        }
        model["sizes_gb"] = sizes
        default_quant = str(model.get("quant") or "Q4_K_M").upper()
        model["size_gb"] = sizes.get(default_quant)


def _curated(query: str) -> list[dict[str, Any]]:
    q = query.strip().lower()
    if not q:
        return [dict(item) for item in _HF_CURATED]
    return [
        dict(item)
        for item in _HF_CURATED
        if q in item["repo"].lower() or q in item["desc"].lower()
    ]


def _search_hf_base(q: str) -> dict[str, Any]:
    key = q.lower()
    now = time.time()
    with _HF_LOCK:
        cached = _HF_CACHE.get(key)
        if cached and now - cached[0] < _HF_TTL:
            return dict(cached[1])

    url = "https://huggingface.co/api/models"
    params = {
        "search": q,
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": 20,
    }
    try:
        resp = httpx.get(url, params=params, timeout=4.0, follow_redirects=True)
        resp.raise_for_status()
        raw = resp.json()
        if isinstance(raw, dict):
            raw = raw.get("models") or raw.get("data") or []
        models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            repo = str(item.get("id") or item.get("modelId") or "").strip()
            if repo in seen:
                continue
            parts = repo.split("/")
            if len(parts) != 2 or not all(_REPO_PART.fullmatch(p) for p in parts):
                continue
            seen.add(repo)
            tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
            desc = ", ".join(tags[:4]) if tags else "GGUF model on Hugging Face"
            models.append(
                _hf_item(
                    repo,
                    quant="Q4_K_M",
                    desc=desc,
                    downloads=int(item.get("downloads") or 0),
                    likes=int(item.get("likes") or 0),
                    tags=tags,
                )
            )
        if models:
            _attach_sizes(models[:24])
            result = {"models": models[:24], "source": "live", "query": q}
            with _HF_LOCK:
                _HF_CACHE[key] = (now, dict(result))
            return result
        raise ValueError("No GGUF models matched the search")
    except Exception as exc:  # noqa: BLE001
        result = {
            "models": _curated(q),
            "source": "curated",
            "query": q,
            "warning": (
                "Live Hugging Face search is unavailable right now "
                f"({type(exc).__name__}); showing curated GGUF models. "
                "You can still paste any Hugging Face link to download it."
            ),
        }
        with _HF_LOCK:
            _HF_CACHE[key] = (now, dict(result))
        return result


def search_hf(query: str = "", category: str = "") -> dict[str, Any]:
    """Search Hugging Face for GGUF repositories, with a curated fallback.

    Live search uses a short timeout so a slow/offline link never stalls the
    UI; results are cached briefly per query. Every result carries a task
    category (coding, reasoning, vision, chat, embedding) and an
    optional ``small`` flag (<=3B, CPU-friendly), and ``category`` filters the
    returned models while ``categories`` reports facet counts.
    """
    q = str(query or "").strip()[:80]
    cat = str(category or "").strip().lower()
    base = _search_hf_base(q)
    models = [dict(m) for m in base.get("models", [])]
    facets = category_facets(models)
    if cat and cat not in ("all", "strata"):
        models = [
            m
            for m in models
            if cat in (m.get("categories") or [m.get("category", "")])
            or m.get("category") == cat
        ]
    result: dict[str, Any] = {
        "models": models,
        "source": base.get("source", "curated"),
        "query": q,
        "category": cat or "all",
        "categories": facets,
        "total": len(models),
    }
    if base.get("warning"):
        result["warning"] = base["warning"]
    return result


# ---------------------------------------------------------------------------
# Pull job manager
# ---------------------------------------------------------------------------


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    return dict(job)


def _prune_locked() -> None:
    finished = [
        jid for jid in _ORDER if jid in _JOBS and _JOBS[jid].get("state") not in _ACTIVE
    ]
    for jid in finished[:-8]:
        _JOBS.pop(jid, None)
        try:
            _ORDER.remove(jid)
        except ValueError:
            pass


def _update(job_id: str, **fields: Any) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        if job.get("state") in ("done", "error") and fields.get("state") in _ACTIVE:
            return
        job.update(fields)
        job["updated_at"] = time.time()


def _fmt_bytes(value: int) -> str:
    v = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.1f} {unit}" if unit not in ("B",) else f"{int(v)} B"
        v /= 1024
    return f"{v:.1f} TB"


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _ensure_worker() -> None:
    global _WORKER
    with _LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(
            target=_worker_loop, name="model-pull-worker", daemon=True
        )
        _WORKER.start()


def _worker_loop() -> None:
    while True:
        job_id, host = _QUEUE.get()
        try:
            _run_pull(job_id, host)
        except Exception as exc:  # noqa: BLE001
            _update(job_id, state="error", message=str(exc)[:200])
        finally:
            _QUEUE.task_done()


def _run_pull(job_id: str, host: str) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        model = str(job.get("model")) if job else ""
    if not model:
        return
    _update(job_id, state="starting", message="Contacting Ollama...")
    layers: dict[str, tuple[int, int]] = {}
    last_t = time.time()
    last_done = 0
    speed = 0.0
    url = f"{host.rstrip('/')}/api/pull"
    timeout = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
    try:
        with httpx.stream(
            "POST", url, json={"name": model, "stream": True}, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                line = str(raw_line or "").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                err = data.get("error")
                if err:
                    _update(job_id, state="error", message=str(err)[:200])
                    return
                status = str(data.get("status") or "")
                if status.lower() == "success":
                    _update(
                        job_id,
                        state="done",
                        percent=100,
                        installed=True,
                        message="Installed",
                        speed="",
                        eta="",
                    )
                    return
                total = data.get("total")
                if total is not None:
                    try:
                        total_i = max(0, int(total))
                        done_i = max(0, int(data.get("completed") or 0))
                    except (TypeError, ValueError):
                        continue
                    digest = str(data.get("digest") or status or "layer")
                    layers[digest] = (done_i, total_i)
                    done_bytes = sum(v[0] for v in layers.values())
                    total_bytes = sum(v[1] for v in layers.values())
                    now = time.time()
                    elapsed = now - last_t
                    if elapsed >= 0.4 and done_bytes >= last_done:
                        instant = (done_bytes - last_done) / elapsed
                        if instant > 0:
                            speed = instant
                        last_t, last_done = now, done_bytes
                    percent = (
                        min(100, int(done_bytes * 100 / total_bytes))
                        if total_bytes > 0
                        else 0
                    )
                    _update(
                        job_id,
                        state="pulling",
                        percent=percent,
                        downloaded=_fmt_bytes(done_bytes),
                        total=_fmt_bytes(total_bytes),
                        speed=f"{_fmt_bytes(int(speed))}/s" if speed > 0 else "",
                        eta=(
                            _fmt_eta((total_bytes - done_bytes) / speed)
                            if speed > 0 and total_bytes > done_bytes
                            else ""
                        ),
                        message=status[:120] or "Downloading...",
                    )
                elif status:
                    low = status.lower()
                    patch: dict[str, Any] = {"message": status[:120]}
                    if any(w in low for w in ("pull", "download", "verif", "writ")):
                        patch["state"] = "pulling"
                    _update(job_id, **patch)
        # A clean stream end without an explicit error counts as success.
        _update(
            job_id,
            state="done",
            percent=100,
            installed=True,
            message="Installed",
            speed="",
            eta="",
        )
    except Exception as exc:  # noqa: BLE001
        _update(job_id, state="error", message=f"{type(exc).__name__}: {exc}"[:200])


def start_pull(raw_model: str, host: str) -> dict[str, Any]:
    """Queue a pull (or return the active job for the same model)."""
    model = normalize_model_ref(raw_model)
    with _LOCK:
        for job in _JOBS.values():
            if job.get("model") == model and job.get("state") in _ACTIVE:
                return _snapshot(job)
        job_id = uuid.uuid4().hex[:10]
        now = time.time()
        job: dict[str, Any] = {
            "id": job_id,
            "model": model,
            "state": "queued",
            "percent": 0,
            "downloaded": "",
            "total": "",
            "speed": "",
            "eta": "",
            "message": "Queued",
            "installed": False,
            "created_at": now,
            "updated_at": now,
        }
        _JOBS[job_id] = job
        _ORDER.append(job_id)
        _prune_locked()
        snapshot = _snapshot(job)
    _ensure_worker()
    _QUEUE.put((job_id, host))
    return snapshot


def list_jobs() -> list[dict[str, Any]]:
    with _LOCK:
        _prune_locked()
        return [_snapshot(_JOBS[jid]) for jid in _ORDER if jid in _JOBS]


def is_active(model: str) -> bool:
    try:
        target = normalize_model_ref(model)
    except ValueError:
        target = str(model or "").strip()
    with _LOCK:
        return any(
            job.get("model") == target and job.get("state") in _ACTIVE
            for job in _JOBS.values()
        )

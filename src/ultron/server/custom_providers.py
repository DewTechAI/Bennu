"""Custom OpenAI-compatible API providers.

Provider metadata (name, base URL, model IDs) lives in
``custom_providers.json`` inside the local config directory. API keys are not
stored in that file: they live in ``cloud-keys.env`` next to the built-in
provider keys (mode 0600) and are never returned by the local API.

Cloud models from a custom provider use the model reference
``custom/<provider_id>/<upstream_model_id>`` so they can be selected anywhere
a normal cloud model is accepted.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

from ultron.core.paths import get_config_dir

CUSTOM_PREFIX = "custom/"
MAX_PROVIDERS = 20
MAX_MODELS = 50
MAX_NAME_LEN = 80
MAX_URL_LEN = 400
MAX_MODEL_ID_LEN = 200

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _providers_path():
    return get_config_dir() / "custom_providers.json"


def key_name_for(provider_id: str) -> str:
    """Environment/file key name used for a custom provider's API key."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", provider_id).strip("_").upper()
    return f"CUSTOM_{slug or 'PROVIDER'}_API_KEY"


def model_ref(provider_id: str, model_id: str) -> str:
    return f"{CUSTOM_PREFIX}{provider_id}/{model_id}"


def _clean_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("'name' is required")
    name = value.strip()
    if not name:
        raise ValueError("'name' is required")
    if len(name) > MAX_NAME_LEN:
        raise ValueError(f"'name' must be at most {MAX_NAME_LEN} characters")
    if _CONTROL_RE.search(name):
        raise ValueError("'name' contains invalid characters")
    return name


def _clean_base_url(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("'base_url' is required")
    raw = value.strip()
    if not raw:
        raise ValueError("'base_url' is required")
    if len(raw) > MAX_URL_LEN:
        raise ValueError(f"'base_url' must be at most {MAX_URL_LEN} characters")
    if _CONTROL_RE.search(raw) or any(ch.isspace() for ch in raw):
        raise ValueError("'base_url' contains invalid characters")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("'base_url' must start with http:// or https://")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("'base_url' must include a host")
    if parsed.username or parsed.password:
        raise ValueError(
            "'base_url' must not contain credentials; use the API key field"
        )
    if parsed.query or parsed.fragment:
        raise ValueError("'base_url' must not include a query string or fragment")
    url = raw.rstrip("/")
    suffix = "/chat/completions"
    if url.lower().endswith(suffix):
        url = url[: -len(suffix)].rstrip("/")
    if urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc:
        raise ValueError("'base_url' is not a valid URL")
    return url


def _clean_models(value: Any) -> list[str]:
    if isinstance(value, str):
        raw_items = re.split(r"[\n,]+", value)
    elif isinstance(value, list):
        raw_items = [item for item in value if item is not None]
    else:
        raise ValueError("'models' must be a list or comma-separated text")
    models: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        item = str(raw).strip()
        if not item:
            continue
        if len(item) > MAX_MODEL_ID_LEN:
            raise ValueError(f"Model ID must be at most {MAX_MODEL_ID_LEN} characters")
        if _CONTROL_RE.search(item):
            raise ValueError("Model ID contains invalid characters")
        if item not in seen:
            seen.add(item)
            models.append(item)
    if not models:
        raise ValueError("'models' must include at least one model ID")
    if len(models) > MAX_MODELS:
        raise ValueError(f"At most {MAX_MODELS} models are allowed per provider")
    return models


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    slug = slug[:32] or "provider"
    if not _SLUG_RE.fullmatch(slug):
        slug = "provider"
    return slug


def _public_row(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    provider_id = str(row.get("id") or "")
    if not _SLUG_RE.fullmatch(provider_id):
        return None
    try:
        name = _clean_name(row.get("name"))
        base_url = _clean_base_url(row.get("base_url"))
        models = _clean_models(row.get("models"))
    except ValueError:
        return None
    out: dict[str, Any] = {
        "id": provider_id,
        "name": name,
        "base_url": base_url,
        "models": models,
        "key_name": key_name_for(provider_id),
        "model_prefix": f"{CUSTOM_PREFIX}{provider_id}/",
    }
    created = row.get("created_at")
    if isinstance(created, (int, float)):
        out["created_at"] = int(created)
    return out


def list_providers() -> list[dict[str, Any]]:
    """Return saved custom providers (metadata only, never secrets)."""
    path = _providers_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    rows = data.get("providers") if isinstance(data, dict) else data
    out: list[dict[str, Any]] = []
    for row in rows if isinstance(rows, list) else []:
        clean = _public_row(row)
        if clean and not any(existing["id"] == clean["id"] for existing in out):
            out.append(clean)
    return out


def get_provider(provider_id: str) -> dict[str, Any] | None:
    for provider in list_providers():
        if provider["id"] == provider_id:
            return provider
    return None


def _write_providers(providers: list[dict[str, Any]]) -> None:
    path = _providers_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"providers": providers}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def upsert_provider(payload: dict[str, Any]) -> dict[str, Any]:
    """Create or update a custom provider. Raises ValueError on bad input."""
    if not isinstance(payload, dict):
        raise ValueError("JSON object expected")
    name = _clean_name(payload.get("name"))
    base_url = _clean_base_url(payload.get("base_url"))
    models = _clean_models(payload.get("models"))

    providers = list_providers()
    requested_id = str(payload.get("id") or "").strip().lower()
    if requested_id:
        if not _SLUG_RE.fullmatch(requested_id):
            raise ValueError("'id' must be 1-32 lowercase letters, numbers, '-' or '_'")
        provider_id = requested_id
    else:
        provider_id = _slugify(name)
        existing_ids = {p["id"] for p in providers}
        if provider_id in existing_ids:
            base_slug = provider_id
            for suffix in range(2, MAX_PROVIDERS + 2):
                candidate = f"{base_slug[:31]}-{suffix}"
                if candidate not in existing_ids:
                    provider_id = candidate
                    break

    if (
        not any(p["id"] == provider_id for p in providers)
        and len(providers) >= MAX_PROVIDERS
    ):
        raise ValueError(f"At most {MAX_PROVIDERS} custom providers are allowed")

    now = int(time.time())
    updated: dict[str, Any] = {
        "id": provider_id,
        "name": name,
        "base_url": base_url,
        "models": models,
        "created_at": now,
    }
    replaced = False
    for index, provider in enumerate(providers):
        if provider["id"] == provider_id:
            updated["created_at"] = provider.get("created_at", now)
            providers[index] = updated
            replaced = True
            break
    if not replaced:
        providers.append(updated)
    _write_providers(providers)
    clean = _public_row(updated)
    if clean is None:
        raise ValueError("Custom provider could not be saved")
    return clean


def delete_provider(provider_id: str) -> bool:
    providers = list_providers()
    remaining = [p for p in providers if p["id"] != provider_id]
    if len(remaining) == len(providers):
        return False
    _write_providers(remaining)
    return True


def parse_model_ref(model: str) -> tuple[dict[str, Any], str] | None:
    """Split custom/<provider_id>/<upstream model> into (provider, model_id)."""
    if not isinstance(model, str) or not model.startswith(CUSTOM_PREFIX):
        return None
    rest = model[len(CUSTOM_PREFIX) :]
    provider_id, sep, upstream_model = rest.partition("/")
    if not sep or not provider_id or not upstream_model:
        return None
    provider = get_provider(provider_id)
    if provider is None:
        return None
    return provider, upstream_model

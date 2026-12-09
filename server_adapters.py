"""Persistent 0600 disk-cached catalog and usage adapters for opencode-mcp v0.7.0."""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from typing import Any, Callable

_APP_DIR = os.path.dirname(os.path.realpath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from policy import (
    CatalogAdapter as _BaseCatalogAdapter,
    CatalogModel,
    UsageAdapter as _BaseUsageAdapter,
    UsageSnapshot,
)

DEFAULT_CACHE_TTL_SECONDS = 60.0
USAGE_STALE_MAX_AGE_SECONDS = 900.0


def _resolve_state_dir(explicit_state_dir: str | None) -> str:
    if explicit_state_dir is not None:
        cleaned = explicit_state_dir.strip()
        return os.path.abspath(os.path.expanduser(cleaned)) if cleaned else ""
    env_dir = os.environ.get("OPENCODE_MCP_STATE_DIR", "").strip()
    if env_dir:
        return os.path.abspath(os.path.expanduser(env_dir))
    return os.path.expanduser("~/.local/state/opencode-mcp")


def _binary_cache_key(binary_resolver: Callable[[], str]) -> str:
    try:
        raw = binary_resolver()
    except Exception:
        return ""
    if not raw or not isinstance(raw, str):
        return ""
    real_bin = os.path.realpath(os.path.expanduser(raw))
    try:
        st = os.stat(real_bin)
        return f"{real_bin}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return real_bin


def _read_disk_cache(cache_path: str, cache_key: str, max_age_seconds: float) -> tuple[dict[str, Any], float] | None:
    if not cache_path or not cache_key:
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("cache_key") != cache_key:
        return None
    fetched_at = payload.get("fetched_at")
    if isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float)):
        return None
    age = time.time() - float(fetched_at)
    if age < -5.0 or age >= max_age_seconds:
        return None
    return payload, max(0.0, age)


def _write_disk_cache_0600(cache_path: str, payload: dict[str, Any]) -> None:
    if not cache_path:
        return
    parent = os.path.dirname(cache_path)
    tmp_path = f"{cache_path}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    fd: int | None = None
    try:
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        offset = 0
        while offset < len(raw):
            written = os.write(fd, raw[offset:])
            if written <= 0:
                raise OSError("short write on disk cache")
            offset += written
        os.chmod(tmp_path, 0o600)
        os.close(fd)
        fd = None
        os.replace(tmp_path, cache_path)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def _catalog_model_to_dict(model: CatalogModel) -> dict[str, Any]:
    return {
        "provider_id": model.provider_id,
        "model_id": model.model_id,
        "model_key": model.model_key,
        "family": model.family,
        "variants": list(model.variants),
        "input_modalities": list(model.input_modalities),
        "context_limit": model.context_limit,
        "enabled": model.enabled,
        "has_api_metadata": model.has_api_metadata,
    }


def _catalog_model_from_dict(item: Any) -> CatalogModel | None:
    if not isinstance(item, dict):
        return None
    pid = str(item.get("provider_id") or "").strip()
    mid = str(item.get("model_id") or "").strip()
    mkey = str(item.get("model_key") or "").strip()
    if not pid or not mid or not mkey:
        return None
    variants = tuple(str(v) for v in (item.get("variants") or []) if isinstance(v, str))
    in_mods = tuple(str(m) for m in (item.get("input_modalities") or ["text"]) if isinstance(m, str)) or ("text",)
    ctx = item.get("context_limit")
    ctx_int = int(ctx) if isinstance(ctx, (int, float)) and not isinstance(ctx, bool) else 128000
    return CatalogModel(
        provider_id=pid,
        model_id=mid,
        model_key=mkey,
        family=str(item.get("family") or ""),
        variants=variants,
        input_modalities=in_mods,
        context_limit=ctx_int,
        enabled=bool(item.get("enabled", True)),
        has_api_metadata=bool(item.get("has_api_metadata", False)),
    )


def _usage_snapshot_to_dict(snap: UsageSnapshot) -> dict[str, Any]:
    return {
        "source": snap.source,
        "available": snap.available,
        "stale": snap.stale,
        "age_seconds": snap.age_seconds,
        "rolling_percent": snap.rolling_percent,
        "weekly_percent": snap.weekly_percent,
        "monthly_percent": snap.monthly_percent,
        "limited": snap.limited,
        "resets_at_ms": snap.resets_at_ms,
        "error": snap.error,
    }


def _opt_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _usage_snapshot_from_dict(item: Any) -> UsageSnapshot | None:
    if not isinstance(item, dict):
        return None
    resets_raw = item.get("resets_at_ms")
    resets_ms = int(resets_raw) if isinstance(resets_raw, (int, float)) and not isinstance(resets_raw, bool) else None
    age_raw = item.get("age_seconds", 0.0)
    age_val = float(age_raw) if isinstance(age_raw, (int, float)) and not isinstance(age_raw, bool) else 0.0
    return UsageSnapshot(
        source=str(item.get("source") or "live"),
        available=bool(item.get("available", False)),
        stale=bool(item.get("stale", False)),
        age_seconds=age_val,
        rolling_percent=_opt_float(item.get("rolling_percent")),
        weekly_percent=_opt_float(item.get("weekly_percent")),
        monthly_percent=_opt_float(item.get("monthly_percent")),
        limited=bool(item.get("limited", False)),
        resets_at_ms=resets_ms,
        error=str(item["error"]) if item.get("error") is not None else None,
    )


class ModelCatalogAdapter(_BaseCatalogAdapter):
    """Queries live `opencode api GET /api/model` with 60s in-memory and 0600 disk cache."""

    def __init__(
        self,
        run_cmd: Callable[..., dict[str, Any]],
        binary_resolver: Callable[[], str],
        state_dir: str | None = None,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        super().__init__(run_cmd, binary_resolver)
        self._explicit_state_dir = state_dir
        self._ttl_seconds = float(ttl_seconds)
        self._cached_key = ""

    def _cache_path(self) -> str:
        base = _resolve_state_dir(self._explicit_state_dir)
        return os.path.join(base, "catalog_cache.json") if base else ""

    def get_catalog(self, refresh: bool = False, in_flight: Any = None) -> tuple[list[CatalogModel], str]:
        cache_key = _binary_cache_key(self._binary_resolver)
        now_mono = time.monotonic()
        with self._lock:
            if (
                not refresh
                and self._cached
                and self._cached_key == cache_key
                and (now_mono - self._fetched_at) < self._ttl_seconds
            ):
                return list(self._cached), self._source
            if self._cached_key != cache_key:
                self._cached = []
                self._fetched_at = 0.0
                self._source = "none"

        cache_path = self._cache_path()
        if not refresh:
            hit = _read_disk_cache(cache_path, cache_key, self._ttl_seconds)
            if hit is not None:
                payload, _ = hit
                raw_models = payload.get("models")
                if isinstance(raw_models, list):
                    models = [m for m in (_catalog_model_from_dict(x) for x in raw_models) if m is not None]
                    if models:
                        source = str(payload.get("source") or "cli")
                        with self._lock:
                            self._cached = models
                            self._fetched_at = time.monotonic()
                            self._source = source
                            self._cached_key = cache_key
                        return list(models), source

        models, source = super().get_catalog(refresh=True, in_flight=in_flight)
        if models and not source.endswith("_stale"):
            with self._lock:
                self._cached_key = cache_key
            if cache_path and cache_key:
                _write_disk_cache_0600(
                    cache_path,
                    {
                        "version": 1,
                        "cache_key": cache_key,
                        "fetched_at": time.time(),
                        "source": source,
                        "models": [_catalog_model_to_dict(m) for m in models],
                    },
                )
        return list(models), source


CatalogAdapter = ModelCatalogAdapter


class UsageAdapter(_BaseUsageAdapter):
    """Queries `/api/experimental/usage/limits` with 60s in-memory + 0600 disk cache and 15m stale fallback."""

    def __init__(
        self,
        run_cmd: Callable[..., dict[str, Any]],
        binary_resolver: Callable[[], str],
        state_dir: str | None = None,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        super().__init__(run_cmd, binary_resolver)
        self._explicit_state_dir = state_dir
        self._ttl_seconds = float(ttl_seconds)
        self._cached_key = ""

    def _cache_path(self) -> str:
        base = _resolve_state_dir(self._explicit_state_dir)
        return os.path.join(base, "usage_cache.json") if base else ""

    def get_go_usage(self, refresh: bool = False, in_flight: Any = None) -> UsageSnapshot:
        try:
            binary = self._binary_resolver()
        except Exception:
            binary = ""

        if not binary or os.path.basename(binary) != "opencode":
            return UsageSnapshot(
                source="unknown",
                available=False,
                stale=False,
                age_seconds=0.0,
                rolling_percent=None,
                weekly_percent=None,
                monthly_percent=None,
                limited=False,
                resets_at_ms=None,
                error="non_opencode_binary",
            )

        cache_key = _binary_cache_key(lambda: binary)
        now_mono = time.monotonic()
        with self._lock:
            if (
                not refresh
                and self._cached is not None
                and self._cached_key == cache_key
                and (now_mono - self._fetched_at) < self._ttl_seconds
            ):
                return self._cached
            if self._cached_key != cache_key:
                self._cached = None
                self._fetched_at = 0.0

        cache_path = self._cache_path()
        if not refresh:
            hit = _read_disk_cache(cache_path, cache_key, self._ttl_seconds)
            if hit is not None:
                payload, _ = hit
                snap = _usage_snapshot_from_dict(payload.get("snapshot"))
                if snap is not None and snap.available:
                    with self._lock:
                        self._cached = snap
                        self._fetched_at = time.monotonic()
                        self._cached_key = cache_key
                    return snap

        snap = super().get_go_usage(refresh=True, in_flight=in_flight)
        if snap.available and not snap.stale:
            with self._lock:
                self._cached_key = cache_key
            if cache_path and cache_key:
                _write_disk_cache_0600(
                    cache_path,
                    {
                        "version": 1,
                        "cache_key": cache_key,
                        "fetched_at": time.time(),
                        "snapshot": _usage_snapshot_to_dict(snap),
                    },
                )
            return snap

        if not snap.available:
            stale_hit = _read_disk_cache(cache_path, cache_key, USAGE_STALE_MAX_AGE_SECONDS)
            if stale_hit is not None:
                payload, age = stale_hit
                cached_snap = _usage_snapshot_from_dict(payload.get("snapshot"))
                if cached_snap is not None and cached_snap.available:
                    return UsageSnapshot(
                        source="cache",
                        available=True,
                        stale=True,
                        age_seconds=round(age, 1),
                        rolling_percent=cached_snap.rolling_percent,
                        weekly_percent=cached_snap.weekly_percent,
                        monthly_percent=cached_snap.monthly_percent,
                        limited=cached_snap.limited,
                        resets_at_ms=cached_snap.resets_at_ms,
                        error=snap.error,
                    )
        return snap


__all__ = [
    "CatalogAdapter",
    "DEFAULT_CACHE_TTL_SECONDS",
    "ModelCatalogAdapter",
    "USAGE_STALE_MAX_AGE_SECONDS",
    "UsageAdapter",
]

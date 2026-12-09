"""Declarative model & subscription policy engine for opencode-mcp v0.7.0.

Separates invariant selection principles (code) from human-editable subscription,
model capability, Artificial Analysis task/personality benchmarks, manager-discretion
scorecards, conditional diversity sampling, billing, and lifecycle conditions
(routing_policy.toml + aa_benchmarks.json).
"""

from __future__ import annotations

import datetime
import fcntl
import json
import math
import os
import random
import secrets
import sys
import threading
import time
from typing import Any, Callable

_APP_DIR = os.path.dirname(os.path.realpath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from aa_sync import AABenchmarkStore
from policy_models import (
    ALLOWED_DEFAULTS_KEYS,
    ALLOWED_DISCOUNT_WINDOW_KEYS,
    ALLOWED_LIFECYCLE_KEYS,
    ALLOWED_MODEL_KEYS,
    ALLOWED_PROVIDER_KEYS,
    ALLOWED_ROLE_KEYS,
    ALLOWED_SECURITY_KEYS,
    ALLOWED_STYLE_KEYS,
    ALLOWED_TOP_KEYS,
    CatalogModel,
    DefaultsPolicy,
    DiscountWindow,
    EXTENSION_MODALITY,
    FAMILY_PREFIX_LINEAGE,
    LifecyclePolicy,
    MANDATORY_PROTECTED_PATHS,
    ModelProfile,
    OpenCodeExecutionError,
    PolicyError,
    ProviderPolicy,
    RolePolicy,
    RoutingPolicyConfig,
    SecurityPolicy,
    StylePolicy,
    UsageSnapshot,
    VALID_AGENTS,
    VALID_BILLING_MODES,
    VALID_DIVERSITY_SAMPLING_MODES,
    VALID_EFFORTS,
    VALID_MODALITIES,
    VALID_QUOTA_UNKNOWN_MODES,
    VALID_SELECTION_STRATEGIES,
    VALID_STYLES,
    VALID_TIERS,
    VARIANT_RANK,
    VARIANT_SYNONYMS,
)
from policy_parser import (
    PolicyStore,
    _merge_protected_paths,
    _normalize_protected_key,
    parse_and_validate_policy,
)
from policy_scoring import (
    _active_discount_window,
    _is_discount_window_active,
    _matches_any_pattern,
    _night_discount_bonus,
    _piecewise_quota_penalty,
    active_provider_discounts,
    classify_failure,
    compute_diversity_probabilities,
    detect_diversity_intent,
    estimate_required_tokens,
    infer_role_and_style,
    normalize_variant,
    required_modalities_for_files,
    resolve_is_lightweight,
    resolve_lineage,
    strip_code_blocks,
)
from version import VERSION

__version__ = VERSION
_SYS_RNG = random.SystemRandom()

__all__ = [
    "ALLOWED_DEFAULTS_KEYS",
    "ALLOWED_DISCOUNT_WINDOW_KEYS",
    "ALLOWED_LIFECYCLE_KEYS",
    "ALLOWED_MODEL_KEYS",
    "ALLOWED_PROVIDER_KEYS",
    "ALLOWED_ROLE_KEYS",
    "ALLOWED_SECURITY_KEYS",
    "ALLOWED_STYLE_KEYS",
    "ALLOWED_TOP_KEYS",
    "CatalogAdapter",
    "CatalogModel",
    "DefaultsPolicy",
    "DiscountWindow",
    "EXTENSION_MODALITY",
    "FAMILY_PREFIX_LINEAGE",
    "LifecyclePolicy",
    "MANDATORY_PROTECTED_PATHS",
    "ModelProfile",
    "OpenCodeExecutionError",
    "PolicyError",
    "PolicyRouter",
    "PolicyStore",
    "ProviderPolicy",
    "RolePolicy",
    "RoutingPolicyConfig",
    "RuntimeCooldownStore",
    "SecurityPolicy",
    "StylePolicy",
    "UsageAdapter",
    "UsageSnapshot",
    "VALID_AGENTS",
    "VALID_BILLING_MODES",
    "VALID_DIVERSITY_SAMPLING_MODES",
    "VALID_EFFORTS",
    "VALID_MODALITIES",
    "VALID_QUOTA_UNKNOWN_MODES",
    "VALID_SELECTION_STRATEGIES",
    "VALID_STYLES",
    "VALID_TIERS",
    "VARIANT_RANK",
    "VARIANT_SYNONYMS",
    "_active_discount_window",
    "_is_discount_window_active",
    "_matches_any_pattern",
    "_merge_protected_paths",
    "_night_discount_bonus",
    "_normalize_protected_key",
    "_piecewise_quota_penalty",
    "active_provider_discounts",
    "classify_failure",
    "compute_diversity_probabilities",
    "detect_diversity_intent",
    "estimate_required_tokens",
    "infer_role_and_style",
    "normalize_variant",
    "parse_and_validate_policy",
    "required_modalities_for_files",
    "resolve_is_lightweight",
    "resolve_lineage",
    "strip_code_blocks",
]


class CatalogAdapter:
    """Queries live `opencode api GET /api/model` with 60s cache & CLI fallback."""

    def __init__(self, run_cmd: Callable[..., dict[str, Any]], binary_resolver: Callable[[], str]) -> None:
        self._run_cmd = run_cmd
        self._binary_resolver = binary_resolver
        self._lock = threading.Lock()
        self._cached: list[CatalogModel] = []
        self._fetched_at: float = 0.0
        self._source: str = "none"

    @staticmethod
    def _looks_like_real_opencode(binary_path: str) -> bool:
        return os.path.basename(binary_path) == "opencode"

    def get_catalog(self, refresh: bool = False, in_flight: Any = None) -> tuple[list[CatalogModel], str]:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._cached and (now - self._fetched_at) < 60.0:
                return list(self._cached), self._source

        models: list[CatalogModel] = []
        source = "cli"
        try:
            binary = self._binary_resolver()
        except Exception:
            binary = ""

        if binary and self._looks_like_real_opencode(binary):
            try:
                api_res = self._run_cmd(["api", "GET", "/api/model"], timeout_seconds=12, in_flight=in_flight)
                if api_res["returncode"] == 0 and api_res["stdout"].strip():
                    payload = json.loads(api_res["stdout"])
                    raw_items = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(raw_items, list) and raw_items:
                        for item in raw_items:
                            if not isinstance(item, dict):
                                continue
                            pid = str(item.get("providerID") or "").strip()
                            mid = str(item.get("id") or "").strip()
                            if not pid or not mid:
                                continue
                            variants = tuple(
                                str(v.get("id")).strip()
                                for v in (item.get("variants") or [])
                                if isinstance(v, dict) and v.get("id")
                            )
                            caps = item.get("capabilities") if isinstance(item.get("capabilities"), dict) else {}
                            in_mods = tuple(
                                str(x).strip().lower()
                                for x in (caps.get("input") or ["text"])
                                if isinstance(x, str)
                            ) or ("text",)
                            limit = item.get("limit") if isinstance(item.get("limit"), dict) else {}
                            ctx = int(limit.get("context") or 128000)
                            enabled = bool(item.get("enabled", True)) and str(item.get("status", "active")) != "disabled"
                            models.append(
                                CatalogModel(
                                    provider_id=pid,
                                    model_id=mid,
                                    model_key=f"{pid}/{mid}",
                                    family=str(item.get("family") or "").strip().lower(),
                                    variants=variants,
                                    input_modalities=in_mods,
                                    context_limit=ctx,
                                    enabled=enabled,
                                    has_api_metadata=True,
                                )
                            )
                        source = "api"
            except Exception:
                models = []

        if not models:
            cli_res = self._run_cmd(["models"], timeout_seconds=30, in_flight=in_flight)
            if cli_res["returncode"] != 0:
                with self._lock:
                    if self._cached:
                        return list(self._cached), f"{self._source}_stale"
                raise PolicyError(
                    f"Failed to query `opencode models`: {(cli_res['stderr'] or cli_res['stdout']).strip()}",
                    {"code": "models_failed"},
                )
            for line in (cli_res["stdout"] or "").splitlines():
                s = line.strip()
                if s and "/" in s:
                    pid, mid = s.split("/", 1)
                    models.append(
                        CatalogModel(
                            provider_id=pid,
                            model_id=mid,
                            model_key=s,
                            family="",
                            variants=(),
                            input_modalities=("text",),
                            context_limit=128000,
                            enabled=True,
                            has_api_metadata=False,
                        )
                    )
            source = "cli"

        with self._lock:
            self._cached = models
            self._fetched_at = time.monotonic()
            self._source = source
        return list(models), source


class UsageAdapter:
    """Queries `/api/experimental/usage/limits` safely with 30s cache & 15m stale fallback."""

    def __init__(self, run_cmd: Callable[..., dict[str, Any]], binary_resolver: Callable[[], str]) -> None:
        self._run_cmd = run_cmd
        self._binary_resolver = binary_resolver
        self._lock = threading.Lock()
        self._cached: UsageSnapshot | None = None
        self._fetched_at: float = 0.0

    def get_go_usage(self, refresh: bool = False, in_flight: Any = None) -> UsageSnapshot:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._cached is not None and (now - self._fetched_at) < 30.0:
                return self._cached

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

        err_msg: str | None = None
        try:
            res = self._run_cmd(
                ["api", "GET", "/api/experimental/usage/limits"],
                timeout_seconds=10,
                in_flight=in_flight,
            )
            if res["returncode"] == 0 and res["stdout"].strip():
                payload = json.loads(res["stdout"])
                data = payload.get("data") if isinstance(payload, dict) else None
                go = data.get("go") if isinstance(data, dict) else None
                if isinstance(go, dict):
                    rolling = go.get("rolling") if isinstance(go.get("rolling"), dict) else {}
                    weekly = go.get("weekly") if isinstance(go.get("weekly"), dict) else {}
                    monthly = go.get("monthly") if isinstance(go.get("monthly"), dict) else {}
                    limited = bool(
                        rolling.get("limited") or weekly.get("limited") or monthly.get("limited")
                    )
                    resets = [
                        int(x["resetsAt"])
                        for x in (rolling, weekly, monthly)
                        if isinstance(x.get("resetsAt"), (int, float))
                    ]
                    snap = UsageSnapshot(
                        source="live",
                        available=True,
                        stale=False,
                        age_seconds=0.0,
                        rolling_percent=float(rolling["percent"]) if isinstance(rolling.get("percent"), (int, float)) else None,
                        weekly_percent=float(weekly["percent"]) if isinstance(weekly.get("percent"), (int, float)) else None,
                        monthly_percent=float(monthly["percent"]) if isinstance(monthly.get("percent"), (int, float)) else None,
                        limited=limited,
                        resets_at_ms=min(resets) if resets else None,
                    )
                    with self._lock:
                        self._cached = snap
                        self._fetched_at = time.monotonic()
                    return snap
                err_msg = "unexpected_schema"
            else:
                err_msg = (res["stderr"] or res["stdout"] or f"rc={res['returncode']}").strip()[:200]
        except Exception as exc:
            err_msg = str(exc)[:200]

        with self._lock:
            if self._cached is not None:
                age = max(0.0, time.monotonic() - self._fetched_at)
                if age <= 900.0:
                    return UsageSnapshot(
                        source="cache",
                        available=True,
                        stale=True,
                        age_seconds=round(age, 1),
                        rolling_percent=self._cached.rolling_percent,
                        weekly_percent=self._cached.weekly_percent,
                        monthly_percent=self._cached.monthly_percent,
                        limited=self._cached.limited,
                        resets_at_ms=self._cached.resets_at_ms,
                        error=err_msg,
                    )
        return UsageSnapshot(
            source="unknown",
            available=False,
            stale=True,
            age_seconds=0.0,
            rolling_percent=None,
            weekly_percent=None,
            monthly_percent=None,
            limited=False,
            resets_at_ms=None,
            error=err_msg or "unavailable",
        )


class RuntimeCooldownStore:
    """Thread-safe and process-safe persistent cooldowns for 0-token runtime failures."""

    def __init__(self, path: str | None = None, *, persist: bool = True, logger: Any = None) -> None:
        self._explicit_path = path
        self._persist = persist
        self._logger = logger
        self._lock = threading.Lock()
        self._models: dict[str, tuple[str, float, str | None]] = {}
        self._providers: dict[str, tuple[str, float, str | None]] = {}
        self._cached_stat: tuple[int, int, int] | None = None
        self._loaded_path: str | None = None

    @property
    def path(self) -> str | None:
        if not self._persist:
            return None
        if self._explicit_path:
            return os.path.abspath(os.path.expanduser(self._explicit_path))
        env_dir = os.environ.get("OPENCODE_MCP_STATE_DIR", "").strip()
        state_dir = (
            os.path.abspath(os.path.expanduser(env_dir))
            if env_dir
            else os.path.expanduser("~/.local/state/opencode-mcp")
        )
        return os.path.join(state_dir, "cooldowns.json")

    def _log(self, level: str, msg: str) -> None:
        if self._logger is not None:
            self._logger.log(level, msg)

    @staticmethod
    def _parse_entries(raw_section: Any, now: float) -> dict[str, tuple[str, float, str | None]]:
        out: dict[str, tuple[str, float, str | None]] = {}
        if not isinstance(raw_section, dict):
            return out
        for key, val in raw_section.items():
            if not isinstance(key, str) or not isinstance(val, dict):
                continue
            reason = val.get("reason")
            expires_at = val.get("expires_at")
            resets_at = val.get("resets_at")
            if not isinstance(reason, str) or isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
                continue
            if float(expires_at) <= now:
                continue
            out[key] = (reason, float(expires_at), resets_at if isinstance(resets_at, str) else None)
        return out

    def _prune_memory_locked(self, now: float) -> None:
        self._models = {k: v for k, v in self._models.items() if v[1] > now}
        self._providers = {k: v for k, v in self._providers.items() if v[1] > now}

    def _reload_locked(self, target: str | None, now: float, *, force: bool = False) -> None:
        if target is None:
            self._prune_memory_locked(now)
            return
        if target != self._loaded_path:
            self._cached_stat = None
            self._loaded_path = target
            self._models = {}
            self._providers = {}
        try:
            st = os.stat(target)
        except OSError:
            if self._cached_stat is not None:
                self._models = {}
                self._providers = {}
                self._cached_stat = None
            else:
                self._prune_memory_locked(now)
            return

        if st.st_uid != os.getuid():
            self._log("WARN", f"Refusing cooldowns file owned by uid={st.st_uid}: {target}")
            self._prune_memory_locked(now)
            return

        stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
        if not force and stat_key == self._cached_stat:
            self._prune_memory_locked(now)
            return

        try:
            with open(target, "r", encoding="utf-8") as fh:
                parsed = json.load(fh)
            if not isinstance(parsed, dict):
                raise ValueError("cooldowns.json root must be a JSON object")
            self._models = self._parse_entries(parsed.get("models"), now)
            self._providers = self._parse_entries(parsed.get("providers"), now)
            self._cached_stat = stat_key
        except Exception as exc:
            self._log("WARN", f"Failed to load cooldowns from {target}: {exc}")
            self._prune_memory_locked(now)

    @staticmethod
    def _atomic_write_json_0600(target: str, payload: dict[str, Any]) -> tuple[int, int, int]:
        data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
        tmp_path = f"{target}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write while writing cooldowns temp file")
                written += n
            os.close(fd)
            fd = -1
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            st = os.stat(target)
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _update_entry(
        self,
        *,
        is_provider: bool,
        key: str,
        reason: str,
        ttl_seconds: float,
        resets_at: str | None,
    ) -> None:
        now = time.time()
        ttl = float(ttl_seconds) if ttl_seconds > 0 else 1.0
        entry = (reason, now + ttl, resets_at)
        target = self.path

        with self._lock:
            if target is None:
                self._prune_memory_locked(now)
                bucket = self._providers if is_provider else self._models
                bucket[key] = entry
                return

            try:
                parent = os.path.dirname(target)
                if parent:
                    parent_existed = os.path.exists(parent)
                    os.makedirs(parent, mode=0o700, exist_ok=True)
                    if not parent_existed:
                        os.chmod(parent, 0o700)
                lock_path = f"{target}.lock"
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    try:
                        os.chmod(lock_path, 0o600)
                    except OSError:
                        pass
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                    try:
                        self._reload_locked(target, now, force=True)
                        self._prune_memory_locked(now)
                        bucket = self._providers if is_provider else self._models
                        bucket[key] = entry
                        payload = {
                            "schema_version": 1,
                            "updated_at": now,
                            "models": {
                                k: {"reason": v[0], "expires_at": v[1], "resets_at": v[2]}
                                for k, v in self._models.items()
                            },
                            "providers": {
                                k: {"reason": v[0], "expires_at": v[1], "resets_at": v[2]}
                                for k, v in self._providers.items()
                            },
                        }
                        self._cached_stat = self._atomic_write_json_0600(target, payload)
                        self._loaded_path = target
                    finally:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
            except Exception as exc:
                self._log("WARN", f"Failed to persist cooldowns to {target}: {exc}")
                self._prune_memory_locked(now)
                bucket = self._providers if is_provider else self._models
                bucket[key] = entry

    def mark_model(self, model_key: str, reason: str, ttl_seconds: float, resets_at: str | None = None) -> None:
        self._update_entry(is_provider=False, key=model_key, reason=reason, ttl_seconds=ttl_seconds, resets_at=resets_at)

    def mark_provider(self, provider_id: str, reason: str, ttl_seconds: float, resets_at: str | None = None) -> None:
        self._update_entry(is_provider=True, key=provider_id, reason=reason, ttl_seconds=ttl_seconds, resets_at=resets_at)

    def get_model_block(self, model_key: str) -> str | None:
        now = time.time()
        target = self.path
        with self._lock:
            self._reload_locked(target, now)
            entry = self._models.get(model_key)
            if not entry:
                return None
            if entry[1] <= now:
                self._models.pop(model_key, None)
                return None
            return entry[0]

    def get_provider_block(self, provider_id: str) -> tuple[str, str | None] | None:
        now = time.time()
        target = self.path
        with self._lock:
            self._reload_locked(target, now)
            entry = self._providers.get(provider_id)
            if not entry:
                return None
            if entry[1] <= now:
                self._providers.pop(provider_id, None)
                return None
            return entry[0], entry[2]

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        target = self.path
        with self._lock:
            self._reload_locked(target, now)
            self._prune_memory_locked(now)
            models = {
                k: {"reason": v[0], "remaining_seconds": int(v[1] - now), "resets_at": v[2]}
                for k, v in self._models.items()
                if v[1] > now
            }
            providers = {
                k: {"reason": v[0], "remaining_seconds": int(v[1] - now), "resets_at": v[2]}
                for k, v in self._providers.items()
                if v[1] > now
            }
        return {"models": models, "providers": providers}


class PolicyRouter:
    """Declarative policy-enforcing model router & multi-criteria candidate scorer."""

    def __init__(
        self,
        policy_store: PolicyStore,
        catalog_adapter: CatalogAdapter,
        usage_adapter: UsageAdapter,
        cooldowns: RuntimeCooldownStore,
        aa_store: AABenchmarkStore | None = None,
    ) -> None:
        self.policy_store = policy_store
        self.catalog_adapter = catalog_adapter
        self.usage_adapter = usage_adapter
        self.cooldowns = cooldowns
        self.aa_store = aa_store

    def _effective_zdr(self, model_key: str, prov: ProviderPolicy, policy: RoutingPolicyConfig) -> bool:
        prof = policy.models.get(model_key)
        if prof is not None:
            if prof.zdr is not None:
                return prof.zdr
            return prov.default_zdr
        return False

    def _get_aa_entry(self, model_key: str, policy: RoutingPolicyConfig) -> dict[str, Any] | None:
        if self.aa_store is None or not policy.defaults.use_aa_cache:
            return None
        return self.aa_store.get_model_entry(model_key)

    @staticmethod
    def _effective_modalities(
        cat: CatalogModel,
        prof: ModelProfile | None,
        aa_entry: dict[str, Any] | None,
    ) -> set[str]:
        mods = set(cat.input_modalities)
        if not cat.has_api_metadata:
            if prof and prof.modalities:
                mods.update(prof.modalities)
            if aa_entry and isinstance(aa_entry.get("modalities"), list):
                mods.update(str(m).strip().lower() for m in aa_entry["modalities"] if str(m).strip())
        return mods

    @staticmethod
    def _effective_context_limit(cat: CatalogModel, aa_entry: dict[str, Any] | None) -> int:
        if not cat.has_api_metadata and aa_entry:
            ctx = aa_entry.get("context_limit")
            if isinstance(ctx, int) and ctx > 0:
                return ctx
        return cat.context_limit

    @staticmethod
    def _merged_scores(
        prof: ModelProfile | None,
        aa_entry: dict[str, Any] | None,
        policy: RoutingPolicyConfig,
    ) -> tuple[dict[str, float], dict[str, float], int]:
        has_prof_multi = bool(prof and (prof.task_scores or prof.personality_scores))
        if policy.version == 1 and not policy.defaults.use_aa_cache and not has_prof_multi:
            return {}, {}, (prof.score if prof else 50)
        aa_task = dict(aa_entry.get("task_scores") or {}) if aa_entry else {}
        aa_pers = dict(aa_entry.get("personality_scores") or {}) if aa_entry else {}
        if policy.defaults.prefer_aa_cache and aa_entry:
            eff_task = {**(prof.task_scores if prof else {}), **aa_task}
            eff_pers = {**(prof.personality_scores if prof else {}), **aa_pers}
            aa_raw = aa_entry.get("score")
            base_score = (
                int(round(float(aa_raw)))
                if isinstance(aa_raw, (int, float))
                else (prof.score if prof else 50)
            )
        else:
            eff_task = {**aa_task, **(prof.task_scores if prof else {})}
            eff_pers = {**aa_pers, **(prof.personality_scores if prof else {})}
            base_score = (
                prof.score
                if prof
                else (
                    int(round(float(aa_entry["score"])))
                    if aa_entry and isinstance(aa_entry.get("score"), (int, float))
                    else 50
                )
            )
        return eff_task, eff_pers, base_score

    @staticmethod
    def _score_dimensions(
        eff_task: dict[str, float],
        eff_pers: dict[str, float],
        base_score: int,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
    ) -> tuple[float, float, float]:
        tw = dict(role_pol.task_weights) if (role_pol and role_pol.task_weights) else {}
        if style_pol and style_pol.task_weights:
            tw.update(style_pol.task_weights)

        if tw and eff_task:
            w_sum = sum(abs(w) for w in tw.values())
            t_score = (
                sum(w * float(eff_task.get(k, base_score)) for k, w in tw.items()) / w_sum
                if w_sum > 0
                else float(base_score)
            )
        else:
            t_score = float(base_score)

        if style_pol and style_pol.personality_weights:
            pw = style_pol.personality_weights
            p_alpha = style_pol.personality_blend
            t_alpha = 1.0 - p_alpha
        elif role_pol and role_pol.personality_weights:
            pw = role_pol.personality_weights
            t_alpha = role_pol.task_blend
            p_alpha = role_pol.personality_blend
        else:
            pw = {}
            t_alpha, p_alpha = 1.0, 0.0

        if pw and eff_pers:
            pw_sum = sum(abs(w) for w in pw.values())
            if pw_sum > 0:
                p_score = (
                    sum(
                        (
                            w * float(eff_pers.get(k, 50.0))
                            if w >= 0
                            else abs(w) * (100.0 - float(eff_pers.get(k, 50.0)))
                        )
                        for k, w in pw.items()
                    )
                    / pw_sum
                )
            else:
                p_score = float(base_score)
        else:
            p_score = float(base_score)
            if not pw:
                t_alpha, p_alpha = 1.0, 0.0

        composite = (t_alpha * t_score) + (p_alpha * p_score)
        return round(t_score, 1), round(p_score, 1), composite

    def _evaluate_candidate(
        self,
        cat: CatalogModel,
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
        go_usage: UsageSnapshot | None,
        req_modalities: set[str],
        req_tokens: int,
        excluded_lineages: set[str],
        excluded_models: set[str],
        zdr_only: bool,
        allow_payg: bool,
        active_provider_counts: dict[str, int],
        active_model_counts: dict[str, int],
        now_utc: datetime.datetime,
        include_payg_candidates: bool,
        active_author_lineage: str | None = None,
        allowed_providers: set[str] | None = None,
        excluded_providers: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        prov = policy.providers.get(cat.provider_id)
        if not prov or not prov.enabled:
            return None, "PROVIDER_DISABLED"
        if not cat.enabled:
            return None, "MODEL_DISABLED"
        pid_low = cat.provider_id.lower()
        if allowed_providers and pid_low not in allowed_providers:
            return None, "PROVIDER_FILTERED"
        if excluded_providers and pid_low in excluded_providers:
            return None, "PROVIDER_EXCLUDED"

        prof = policy.models.get(cat.model_key)
        if prof and not prof.enabled:
            return None, "MODEL_POLICY_DISABLED"

        if excluded_models and (
            cat.model_key.lower() in excluded_models or cat.model_id.lower() in excluded_models
        ):
            return None, "MODEL_EXCLUDED"

        if self.cooldowns.get_model_block(cat.model_key):
            return None, "MODEL_COOLDOWN"
        if self.cooldowns.get_provider_block(cat.provider_id):
            return None, "PROVIDER_COOLDOWN"

        if _matches_any_pattern(cat.model_id, cat.model_key, prov.deny_models):
            return None, "MODEL_DENIED"
        if not _matches_any_pattern(cat.model_id, cat.model_key, prov.allow_models):
            return None, "MODEL_NOT_ALLOWED"
        if prof is None and not prov.allow_unlisted_models:
            return None, "UNLISTED_BLOCKED"

        if prov.billing_mode == "payg":
            if not (include_payg_candidates and allow_payg):
                return None, "PAYG_BLOCKED"

        eff_zdr = self._effective_zdr(cat.model_key, prov, policy)
        if zdr_only and not eff_zdr:
            return None, "ZDR_VIOLATION"

        aa_entry = self._get_aa_entry(cat.model_key, policy)
        eff_modalities = self._effective_modalities(cat, prof, aa_entry)
        if not req_modalities.issubset(eff_modalities):
            return None, "MODALITY_MISMATCH"
        eff_ctx = self._effective_context_limit(cat, aa_entry)
        if eff_ctx > 0 and (req_tokens * 1000) > (eff_ctx * 800):
            return None, "CONTEXT_TOO_SMALL"

        lineage = resolve_lineage(cat.model_key, cat, policy)
        if excluded_lineages and (lineage == "unknown" or lineage in excluded_lineages):
            return None, "LINEAGE_EXCLUDED"
        tags = set(prof.tags) if prof else set()
        if role_pol and role_pol.require_tags and not set(role_pol.require_tags).issubset(tags):
            return None, "MISSING_REQUIRED_TAG"

        if active_provider_counts.get(cat.provider_id, 0) >= prov.max_concurrency:
            return None, "CONCURRENCY_LIMIT"

        quota_penalty = 0
        if prov.billing_mode == "shared_quota" and prov.quota_source == "opencode_go":
            if go_usage is not None:
                if go_usage.limited:
                    return None, "QUOTA_LIMITED"
                if not policy.defaults.ignore_remaining_quota:
                    if go_usage.available and go_usage.pressure_ratio is not None:
                        quota_penalty = _piecewise_quota_penalty(go_usage.pressure_ratio)
                    else:
                        mode = policy.defaults.quota_unknown_mode
                        if mode == "block":
                            return None, "QUOTA_UNKNOWN_BLOCKED"
                        if mode == "degrade":
                            quota_penalty = policy.defaults.degrade_penalty

        eff_task, eff_pers, base_score = self._merged_scores(prof, aa_entry, policy)
        t_score, p_score, composite = self._score_dimensions(
            eff_task, eff_pers, base_score, role_pol, style_pol
        )
        capability_pts = int(round(composite * 10.0))

        matched_tags = len(set(role_pol.prefer_tags) & tags) if role_pol else 0
        tag_pts = matched_tags * policy.defaults.tag_bonus
        night_pts, discount_label = _active_discount_window(cat.model_id, cat.model_key, prov, now_utc)
        div_pts = 0
        if role_pol and role_pol.diversity == "cross_provider":
            if active_author_lineage:
                if lineage != active_author_lineage:
                    div_pts = role_pol.diversity_bonus
            elif prov.billing_mode != "flat":
                div_pts = role_pol.diversity_bonus

        active_load_penalty = active_model_counts.get(cat.model_key, 0) * policy.defaults.active_model_penalty
        weight = role_pol.quota_penalty_weight if role_pol else 1.0
        weighted_q = int(round(weight * quota_penalty))
        total_score = (
            capability_pts
            + (prov.priority * 10)
            + tag_pts
            + night_pts
            + div_pts
            - weighted_q
            - active_load_penalty
        )

        is_light = resolve_is_lightweight(cat.model_key, cat, policy, aa_entry)
        return {
            "catalog": cat,
            "provider": prov,
            "profile": prof,
            "lineage": lineage,
            "zdr": eff_zdr,
            "lightweight": is_light,
            "base_score": base_score,
            "task_scores": eff_task,
            "personality_scores": eff_pers,
            "discount_label": discount_label,
            "total_score": total_score,
            "breakdown": {
                "model": capability_pts,
                "task_score": t_score,
                "personality_score": p_score,
                "composite": round(composite, 1),
                "provider_priority": prov.priority * 10,
                "tags": tag_pts,
                "night_bonus": night_pts,
                "discount_label": discount_label,
                "diversity_bonus": div_pts,
                "active_load_penalty": active_load_penalty,
                "quota_penalty": weighted_q,
            },
        }, None

    def _normalize_exclusions(self, exclude_family: list[str] | None, policy: RoutingPolicyConfig) -> set[str]:
        out: set[str] = set()
        for item in exclude_family or []:
            tok = item.strip().lower()
            if not tok:
                continue
            if "/" in tok:
                tok = tok.split("/", 1)[1]
            tok = tok.split("#", 1)[0]
            resolved = resolve_lineage(tok, None, policy)
            out.add(resolved if resolved != "unknown" else tok.split("-", 1)[0])
        return out

    @staticmethod
    def _normalize_excluded_models(exclude_models: list[str] | None) -> set[str]:
        out: set[str] = set()
        for item in exclude_models or []:
            tok = item.split("#", 1)[0].strip().lower()
            if tok:
                out.add(tok)
        return out

    @staticmethod
    def resolve_diversity_decision(
        *,
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        role_clean: str,
        style_clean: str,
        prompt: str,
        group: str | None,
        deterministic: bool,
        diversify: bool | None,
    ) -> tuple[bool, str]:
        """Decide whether automatic selection should sample probabilistically or pick top-1 deterministically."""
        if deterministic:
            return False, "caller_deterministic"
        if diversify is True:
            return True, "explicit_diversify"
        if diversify is False:
            return False, "explicit_disabled"
        strategy = policy.defaults.selection_strategy
        if strategy == "deterministic":
            return False, "policy_deterministic"
        if strategy == "proportional":
            return True, "policy_proportional"
        if role_pol and role_pol.diversify_by_default:
            return True, f"role:{role_clean}"
        if style_clean in ("critical", "creative"):
            return True, f"style:{style_clean}"
        intent = detect_diversity_intent(prompt, group)
        if intent:
            return True, f"intent:{intent}"
        return False, "specialist_deterministic"

    @staticmethod
    def _resolve_role_and_style(
        policy: RoutingPolicyConfig,
        requested_model: str | None,
        role: str | None,
        style: str | None,
        prompt: str,
        req_modalities: set[str],
        agent_explicit: str | None,
    ) -> tuple[str, bool, str, str, bool, bool, RolePolicy | None, StylePolicy | None, str]:
        req_str = (requested_model or "").strip()
        role_clean = (role or "").strip().lower()
        style_clean = (style or "").strip().lower()

        if req_str and req_str.lower() in policy.roles and not role_clean:
            role_clean = req_str.lower()
            req_str = ""

        env_default = os.environ.get("OPENCODE_MCP_DEFAULT_MODEL", "").strip()
        if not req_str and not role_clean and env_default:
            req_str = env_default

        is_auto = (not req_str) or (req_str.lower() == "auto")
        role_was_explicit = bool(role_clean)

        if role_was_explicit and role_clean not in policy.roles:
            raise PolicyError(
                f"Unknown role '{role or role_clean}'. Available roles: {', '.join(sorted(policy.roles))}",
                {"code": "invalid_args"},
            )
        if style_clean and style_clean != "auto" and style_clean not in policy.styles and style_clean not in VALID_STYLES:
            raise PolicyError(
                f"Unknown style '{style}'. Available styles: {', '.join(sorted({'auto', *policy.styles, *VALID_STYLES}))}",
                {"code": "invalid_args"},
            )

        inf_role: str | None = None
        inf_style: str | None = None
        if policy.defaults.auto_infer_from_prompt and is_auto and (not role_clean or not style_clean or style_clean == "auto"):
            inf_role, inf_style = infer_role_and_style(
                prompt, req_modalities, agent_explicit, policy.roles, policy.styles
            )

        role_inferred = False
        if not role_clean:
            if len(req_modalities) > 1 and "multimodal" in policy.roles:
                role_clean = "multimodal"
            elif agent_explicit == "explore" and "fast" in policy.roles:
                role_clean = "fast"
            elif inf_role and inf_role in policy.roles:
                role_clean = inf_role
                role_inferred = True
            else:
                role_clean = policy.defaults.role

        style_inferred = False
        if not style_clean or style_clean == "auto":
            if inf_style and inf_style in policy.styles:
                style_clean = inf_style
                style_inferred = True
            elif policy.defaults.style != "auto" and policy.defaults.style in policy.styles:
                style_clean = policy.defaults.style
            else:
                style_clean = "auto"

        role_pol = policy.roles.get(role_clean)
        style_pol = policy.styles.get(style_clean) if style_clean != "auto" else None
        selected_agent = (
            agent_explicit
            if agent_explicit is not None
            else (role_pol.default_agent if (role_was_explicit and role_pol) else "build")
        )
        return req_str, is_auto, role_clean, style_clean, role_inferred, style_inferred, role_pol, style_pol, selected_agent

    def _resolve_explicit_catalog_model(
        self,
        policy: RoutingPolicyConfig,
        catalog: list[CatalogModel],
        catalog_source: str,
        base_req: str,
        requested_model: str | None,
        provider_clean: str,
        excluded_providers: set[str] | None,
        in_flight: Any,
    ) -> tuple[CatalogModel, list[CatalogModel], str]:
        def _pick_bare(matches: list[CatalogModel]) -> CatalogModel:
            def _bare_sort_key(c: CatalogModel) -> tuple[int, int, str]:
                p = policy.providers.get(c.provider_id)
                payg_rank = 1 if (p and p.billing_mode == "payg") else 0
                prio = -(p.priority if p else -999)
                return (payg_rank, prio, c.model_key)

            filtered_matches = list(matches)
            if provider_clean:
                p_matches = [c for c in filtered_matches if c.provider_id.lower() == provider_clean]
                if p_matches:
                    filtered_matches = p_matches
            if excluded_providers:
                e_matches = [c for c in filtered_matches if c.provider_id.lower() not in excluded_providers]
                if e_matches:
                    filtered_matches = e_matches
            filtered_matches.sort(key=_bare_sort_key)
            return filtered_matches[0]

        def _find_in(items: list[CatalogModel]) -> CatalogModel | None:
            by_key = {c.model_key: c for c in items}
            hit = by_key.get(base_req)
            if hit is None and "/" not in base_req:
                bare_matches = [c for c in items if c.model_id == base_req]
                if bare_matches:
                    hit = _pick_bare(bare_matches)
            return hit

        matched_cat = _find_in(catalog)
        if matched_cat is None:
            catalog, catalog_source = self.catalog_adapter.get_catalog(refresh=True, in_flight=in_flight)
            matched_cat = _find_in(catalog)

        if matched_cat is None:
            suggestions = [c.model_key for c in catalog if base_req.lower() in c.model_key.lower()][:8]
            if not suggestions:
                suggestions = [c.model_key for c in catalog[:8]]
            raise PolicyError(
                f"Unknown OpenCode model '{requested_model}'. Closest available models: {', '.join(suggestions)}",
                {"code": "unknown_model", "requested_model": requested_model, "suggestions": suggestions},
            )
        return matched_cat, catalog, catalog_source

    def _select_explicit_model(
        self,
        *,
        policy: RoutingPolicyConfig,
        catalog: list[CatalogModel],
        catalog_source: str,
        req_str: str,
        requested_model: str | None,
        effort: str | None,
        strict_variant: bool,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
        go_usage: UsageSnapshot | None,
        req_modalities: set[str],
        req_tokens: int,
        excluded_lineages: set[str],
        excluded_models: set[str],
        eff_zdr_only: bool,
        allow_payg: bool,
        active_counts: dict[str, int],
        model_counts: dict[str, int],
        now: datetime.datetime,
        provider_clean: str,
        excluded_providers: set[str] | None,
        tier_clean: str,
        selected_agent: str,
        role_clean: str,
        style_clean: str,
        role_inferred: bool,
        style_inferred: bool,
        in_flight: Any,
    ) -> dict[str, Any]:
        base_req, explicit_var = (
            req_str.split("#", 1)[0].strip(),
            req_str.split("#", 1)[1].strip() if "#" in req_str else "",
        )
        matched_cat, catalog, catalog_source = self._resolve_explicit_catalog_model(
            policy, catalog, catalog_source, base_req, requested_model, provider_clean, excluded_providers, in_flight
        )

        prov = policy.providers.get(matched_cat.provider_id)
        if provider_clean and matched_cat.provider_id.lower() != provider_clean:
            raise PolicyError(
                f"Requested model '{matched_cat.model_key}' belongs to provider '{matched_cat.provider_id}', which does not match requested provider '{provider_clean}'.",
                {
                    "code": "provider_mismatch",
                    "model": matched_cat.model_key,
                    "provider": matched_cat.provider_id,
                    "requested_provider": provider_clean,
                },
            )
        if excluded_providers and matched_cat.provider_id.lower() in excluded_providers:
            raise PolicyError(
                f"Provider '{matched_cat.provider_id}' for model '{matched_cat.model_key}' is excluded by `exclude_providers`.",
                {"code": "provider_excluded", "model": matched_cat.model_key, "provider": matched_cat.provider_id},
            )
        if not prov or not prov.enabled:
            raise PolicyError(
                f"Provider '{matched_cat.provider_id}' is disabled in routing policy.",
                {"code": "policy_violation", "model": matched_cat.model_key},
            )

        prof = policy.models.get(matched_cat.model_key)
        if prof and not prof.enabled:
            raise PolicyError(
                f"Model '{matched_cat.model_key}' is disabled in routing policy.",
                {"code": "policy_violation", "model": matched_cat.model_key},
            )
        if excluded_models and (
            matched_cat.model_key.lower() in excluded_models
            or matched_cat.model_id.lower() in excluded_models
        ):
            raise PolicyError(
                f"Model '{matched_cat.model_key}' is excluded by `exclude_models`.",
                {"code": "model_excluded", "model": matched_cat.model_key},
            )
        if _matches_any_pattern(matched_cat.model_id, matched_cat.model_key, prov.deny_models):
            raise PolicyError(
                f"Model '{matched_cat.model_key}' is blocked by provider deny_models policy.",
                {"code": "policy_violation", "model": matched_cat.model_key},
            )
        if not _matches_any_pattern(matched_cat.model_id, matched_cat.model_key, prov.allow_models):
            raise PolicyError(
                f"Model '{matched_cat.model_key}' is not in provider allow_models policy.",
                {"code": "policy_violation", "model": matched_cat.model_key},
            )
        if prof is None and not prov.allow_unlisted_models:
            raise PolicyError(
                f"Unlisted model '{matched_cat.model_key}' is blocked (`allow_unlisted_models=false`).",
                {"code": "policy_violation", "model": matched_cat.model_key},
            )

        eff_zdr = self._effective_zdr(matched_cat.model_key, prov, policy)
        if eff_zdr_only and not eff_zdr:
            raise PolicyError(
                f"Model '{matched_cat.model_key}' is not ZDR-certified (`zdr_only=true` active).",
                {"code": "zdr_violation", "model": matched_cat.model_key},
            )

        lineage = resolve_lineage(matched_cat.model_key, matched_cat, policy)
        if excluded_lineages and (lineage == "unknown" or lineage in excluded_lineages):
            raise PolicyError(
                f"Model '{matched_cat.model_key}' (lineage '{lineage}') is excluded by `exclude_family`.",
                {"code": "lineage_excluded", "model": matched_cat.model_key, "lineage": lineage},
            )

        if prov.billing_mode == "payg" and not allow_payg:
            alts = self._find_alternatives(
                catalog, policy, role_pol, style_pol, go_usage, req_modalities, req_tokens,
                excluded_lineages, excluded_models, eff_zdr_only, active_counts, model_counts, now, include_payg=False,
            )
            alt_names = [a["catalog"].model_key for a in alts[:3]]
            raise PolicyError(
                f"'{matched_cat.model_key}'은(는) 종량제(PAYG) 모델입니다. 사용자에게 종량제 과금 모델을 정말 사용할지 확인한 뒤 승인 시 allow_payg=true로 다시 호출하세요."
                + (f" (정액제 대안: {', '.join(alt_names)})" if alt_names else ""),
                {
                    "code": "payg_confirmation_required",
                    "requires_user_confirmation": True,
                    "model": matched_cat.model_key,
                    "billing_mode": "payg",
                    "flat_rate_alternatives": alt_names,
                },
            )

        chosen_var, var_status = normalize_variant(explicit_var, effort, matched_cat, strict_variant=strict_variant)
        final_model = f"{matched_cat.model_key}#{chosen_var}" if chosen_var else matched_cat.model_key
        aa_entry = self._get_aa_entry(matched_cat.model_key, policy)
        eff_task, eff_pers, _ = self._merged_scores(prof, aa_entry, policy)
        is_light = resolve_is_lightweight(matched_cat.model_key, matched_cat, policy, aa_entry)
        _, explicit_disc_label = _active_discount_window(matched_cat.model_id, matched_cat.model_key, prov, now)
        return {
            "model": final_model,
            "base_model": matched_cat.model_key,
            "provider_id": matched_cat.provider_id,
            "billing_mode": prov.billing_mode,
            "lineage": lineage,
            "zdr": eff_zdr,
            "lightweight": is_light,
            "tier_requested": tier_clean,
            "tier_fallback": False,
            "discount_label": explicit_disc_label,
            "variant": chosen_var,
            "variant_status": var_status,
            "agent": selected_agent,
            "role": role_clean,
            "style": style_clean,
            "role_inferred": role_inferred,
            "style_inferred": style_inferred,
            "selection_mode": "explicit",
            "selection_strategy": "explicit",
            "selection_probability": 1.0,
            "diversify_active": False,
            "diversity_reason": "explicit_model",
            "top_model": matched_cat.model_key,
            "lightweight_quota_applied": False,
            "lightweight_fallback": False,
            "candidate_probabilities": {matched_cat.model_key: 1.0},
            "diversity_probabilities": {matched_cat.model_key: 1.0},
            "candidate_scores": {},
            "catalog_source": catalog_source,
            "score": None,
            "breakdown": None,
            "task_scores": eff_task,
            "personality_scores": eff_pers,
            "alternatives": [],
            "go_usage": go_usage.to_dict() if go_usage else None,
        }

    def _collect_auto_candidates(
        self,
        *,
        catalog: list[CatalogModel],
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
        go_usage: UsageSnapshot | None,
        req_modalities: set[str],
        req_tokens: int,
        excluded_lineages: set[str],
        excluded_models: set[str],
        eff_zdr_only: bool,
        allow_payg: bool,
        active_counts: dict[str, int],
        model_counts: dict[str, int],
        now: datetime.datetime,
        active_author_lineage: str | None,
        allowed_providers: set[str] | None,
        excluded_providers: set[str] | None,
        role_clean: str,
    ) -> list[dict[str, Any]]:
        candidates, drops = self._evaluate_all(
            catalog, policy, role_pol, style_pol, go_usage, req_modalities, req_tokens,
            excluded_lineages, excluded_models, eff_zdr_only, allow_payg, active_counts, model_counts, now,
            include_payg=False, active_author_lineage=active_author_lineage,
            allowed_providers=allowed_providers, excluded_providers=excluded_providers,
        )

        static_exclusions = {
            "PROVIDER_DISABLED",
            "PROVIDER_FILTERED",
            "PROVIDER_EXCLUDED",
            "MODEL_DISABLED",
            "MODEL_POLICY_DISABLED",
            "MODEL_DENIED",
            "MODEL_NOT_ALLOWED",
            "UNLISTED_BLOCKED",
            "MODEL_EXCLUDED",
        }
        billing_drops = {
            "QUOTA_LIMITED",
            "QUOTA_UNKNOWN_BLOCKED",
            "MODEL_COOLDOWN",
            "PROVIDER_COOLDOWN",
            "CONCURRENCY_LIMIT",
            "PAYG_BLOCKED",
        }
        relevant_drops = [r for r in drops.values() if r not in static_exclusions]
        plan_exhausted = (not candidates) and bool(relevant_drops) and all(
            r in billing_drops for r in relevant_drops
        )

        if plan_exhausted:
            payg_cands, _ = self._evaluate_all(
                catalog, policy, role_pol, style_pol, go_usage, req_modalities, req_tokens,
                excluded_lineages, excluded_models, eff_zdr_only, True, active_counts, model_counts, now,
                include_payg=True, active_author_lineage=active_author_lineage,
                allowed_providers=allowed_providers, excluded_providers=excluded_providers,
            )
            if allow_payg:
                candidates = payg_cands
            elif payg_cands:
                payg_names = [c["catalog"].model_key for c in payg_cands[:3]]
                resets_at = go_usage.resets_at_iso if go_usage else None
                raise PolicyError(
                    "정액제 플랜이 모두 소진/제한 상태입니다. 종량제(PAYG) 모델 사용 전 사용자에게 확인을 받고 승인 시 allow_payg=true로 다시 호출하세요."
                    + (f" (종량제 후보: {', '.join(payg_names)})" if payg_names else ""),
                    {
                        "code": "plan_exhausted_payg_confirmation_required",
                        "requires_user_confirmation": True,
                        "plan_exhausted": True,
                        "resets_at": resets_at,
                        "payg_alternatives": payg_names,
                    },
                )

        if not candidates:
            drop_summary: dict[str, int] = {}
            for reason in drops.values():
                drop_summary[reason] = drop_summary.get(reason, 0) + 1
            raise PolicyError(
                f"No eligible OpenCode model satisfied policy constraints for role='{role_clean}'. Rejections: {json.dumps(drop_summary)}",
                {"code": "no_eligible_model", "role": role_clean, "rejections": drop_summary},
            )
        return candidates

    @staticmethod
    def _filter_tier_and_cohort_pool(
        all_candidates: list[dict[str, Any]],
        min_ratio: float,
        cohort_total_before: int,
        cohort_lightweight_before: int,
        force_lightweight: bool | None,
        tier_clean: str,
    ) -> tuple[list[dict[str, Any]], bool, bool, bool, int, int]:
        total_after = max(1, int(cohort_total_before) + 1)
        required_light = math.ceil(total_after * min_ratio) if total_after >= 2 else 0
        lightweight_fallback = False
        tier_fallback = False

        if force_lightweight is True or tier_clean == "lightweight":
            light_pool = [c for c in all_candidates if c["lightweight"]]
            if light_pool:
                return light_pool, force_lightweight is True, False, False, total_after, required_light
            if tier_clean == "lightweight":
                tier_fallback = True
            return all_candidates, False, True, tier_fallback, total_after, required_light

        if tier_clean == "heavy":
            heavy_pool = [c for c in all_candidates if not c["lightweight"]]
            if heavy_pool:
                return heavy_pool, False, False, False, total_after, required_light
            return all_candidates, False, False, True, total_after, required_light

        need_lightweight = (
            False
            if force_lightweight is False
            else (total_after >= 2 and int(cohort_lightweight_before) < required_light)
        )
        if need_lightweight:
            light_pool = [c for c in all_candidates if c["lightweight"]]
            if light_pool:
                return light_pool, True, False, False, total_after, required_light
            lightweight_fallback = True
        return all_candidates, False, lightweight_fallback, False, total_after, required_light

    def _sample_from_pool(
        self,
        *,
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        role_clean: str,
        style_clean: str,
        prompt: str,
        group: str | None,
        deterministic: bool,
        diversify: bool | None,
        pool: list[dict[str, Any]],
        rng: Any,
    ) -> tuple[dict[str, Any], str, float, dict[str, float], dict[str, float], list[str], bool, str]:
        diversify_active, diversity_reason = self.resolve_diversity_decision(
            policy=policy,
            role_pol=role_pol,
            role_clean=role_clean,
            style_clean=style_clean,
            prompt=prompt,
            group=group,
            deterministic=deterministic,
            diversify=diversify,
        )

        div_pool = pool
        min_ratio_cut = policy.defaults.diversity_min_score_ratio
        if min_ratio_cut > 0.0 and len(pool) > 2:
            top_score = pool[0]["total_score"]
            if top_score > 0:
                filtered_div = [c for c in pool if c["total_score"] >= top_score * min_ratio_cut]
                div_pool = filtered_div if len(filtered_div) >= 2 else pool[:2]
            else:
                div_pool = pool[:2]

        div_probs, diversity_probabilities = compute_diversity_probabilities(div_pool, policy.defaults)

        if diversify_active and len(div_pool) > 1:
            eff_strategy = "proportional"
            u = rng.random() if rng is not None else _SYS_RNG.random()
            cum = 0.0
            winner_idx = len(div_pool) - 1
            for idx, p in enumerate(div_probs):
                cum += p
                if u <= cum:
                    winner_idx = idx
                    break
            winner = div_pool[winner_idx]
            sel_prob = round(div_probs[winner_idx], 4)
            cand_probs = diversity_probabilities
            alts = [c["catalog"].model_key for idx, c in enumerate(div_pool) if idx != winner_idx][:3]
        else:
            eff_strategy = "deterministic"
            winner = pool[0]
            sel_prob = 1.0
            cand_probs = {winner["catalog"].model_key: 1.0}
            alts = [c["catalog"].model_key for c in pool[1:4]]

        return (
            winner,
            eff_strategy,
            sel_prob,
            cand_probs,
            diversity_probabilities,
            alts,
            diversify_active,
            diversity_reason,
        )

    def select(
        self,
        *,
        requested_model: str | None = None,
        role: str | None = None,
        style: str | None = None,
        effort: str | None = None,
        strict_variant: bool = False,
        agent_explicit: str | None = None,
        prompt: str = "",
        files: list[str] | None = None,
        exclude_family: list[str] | None = None,
        exclude_models: list[str] | None = None,
        zdr_only: bool | None = None,
        allow_payg: bool = False,
        active_provider_counts: dict[str, int] | None = None,
        active_model_counts: dict[str, int] | None = None,
        active_author_lineage: str | None = None,
        now_utc: datetime.datetime | None = None,
        refresh_catalog: bool = False,
        in_flight: Any = None,
        deterministic: bool = False,
        diversify: bool | None = None,
        group: str | None = None,
        rng: Any = None,
        cohort_total_before: int = 0,
        cohort_lightweight_before: int = 0,
        force_lightweight: bool | None = None,
        tier: str | None = None,
        provider: str | None = None,
        exclude_providers: list[str] | None = None,
    ) -> dict[str, Any]:
        policy = self.policy_store.get_config()
        now = now_utc or datetime.datetime.now(datetime.timezone.utc)
        files_list = files or []
        req_modalities = required_modalities_for_files(files_list)
        req_tokens = estimate_required_tokens(prompt, files_list)
        eff_zdr_only = policy.defaults.zdr_only if zdr_only is None else bool(zdr_only)
        active_counts = active_provider_counts or {}
        model_counts = active_model_counts or {}
        excluded_lineages = self._normalize_exclusions(exclude_family, policy)
        excluded_models = self._normalize_excluded_models(exclude_models)

        tier_clean = (tier or "auto").strip().lower() or "auto"
        if tier_clean not in VALID_TIERS:
            raise PolicyError(
                f"Invalid `tier` '{tier}'. Must be one of: {', '.join(VALID_TIERS)}",
                {"code": "invalid_args"},
            )
        provider_clean = (provider or "").strip().lower()
        allowed_providers = {provider_clean} if provider_clean else None
        excluded_providers = {
            p.strip().lower() for p in (exclude_providers or []) if isinstance(p, str) and p.strip()
        } or None

        catalog, catalog_source = self.catalog_adapter.get_catalog(refresh=refresh_catalog, in_flight=in_flight)
        needs_go_usage = any(
            p.enabled and p.billing_mode == "shared_quota" and p.quota_source == "opencode_go"
            for p in policy.providers.values()
        )
        go_usage = self.usage_adapter.get_go_usage(in_flight=in_flight) if needs_go_usage else None

        (
            req_str,
            is_auto,
            role_clean,
            style_clean,
            role_inferred,
            style_inferred,
            role_pol,
            style_pol,
            selected_agent,
        ) = self._resolve_role_and_style(policy, requested_model, role, style, prompt, req_modalities, agent_explicit)

        if not is_auto:
            return self._select_explicit_model(
                policy=policy,
                catalog=catalog,
                catalog_source=catalog_source,
                req_str=req_str,
                requested_model=requested_model,
                effort=effort,
                strict_variant=strict_variant,
                role_pol=role_pol,
                style_pol=style_pol,
                go_usage=go_usage,
                req_modalities=req_modalities,
                req_tokens=req_tokens,
                excluded_lineages=excluded_lineages,
                excluded_models=excluded_models,
                eff_zdr_only=eff_zdr_only,
                allow_payg=allow_payg,
                active_counts=active_counts,
                model_counts=model_counts,
                now=now,
                provider_clean=provider_clean,
                excluded_providers=excluded_providers,
                tier_clean=tier_clean,
                selected_agent=selected_agent,
                role_clean=role_clean,
                style_clean=style_clean,
                role_inferred=role_inferred,
                style_inferred=style_inferred,
                in_flight=in_flight,
            )

        all_candidates = self._collect_auto_candidates(
            catalog=catalog,
            policy=policy,
            role_pol=role_pol,
            style_pol=style_pol,
            go_usage=go_usage,
            req_modalities=req_modalities,
            req_tokens=req_tokens,
            excluded_lineages=excluded_lineages,
            excluded_models=excluded_models,
            eff_zdr_only=eff_zdr_only,
            allow_payg=allow_payg,
            active_counts=active_counts,
            model_counts=model_counts,
            now=now,
            active_author_lineage=active_author_lineage,
            allowed_providers=allowed_providers,
            excluded_providers=excluded_providers,
            role_clean=role_clean,
        )
        top_model = all_candidates[0]["catalog"].model_key

        (
            pool,
            lightweight_quota_applied,
            lightweight_fallback,
            tier_fallback,
            total_after,
            required_light,
        ) = self._filter_tier_and_cohort_pool(
            all_candidates,
            policy.defaults.min_multi_agent_lightweight_ratio,
            cohort_total_before,
            cohort_lightweight_before,
            force_lightweight,
            tier_clean,
        )

        (
            winner,
            eff_strategy,
            sel_prob,
            cand_probs,
            diversity_probabilities,
            alts,
            diversify_active,
            diversity_reason,
        ) = self._sample_from_pool(
            policy=policy,
            role_pol=role_pol,
            role_clean=role_clean,
            style_clean=style_clean,
            prompt=prompt,
            group=group,
            deterministic=deterministic,
            diversify=diversify,
            pool=pool,
            rng=rng,
        )

        cat = winner["catalog"]
        chosen_var, var_status = normalize_variant("", effort, cat, strict_variant=False)
        final_model = f"{cat.model_key}#{chosen_var}" if chosen_var else cat.model_key
        return {
            "model": final_model,
            "base_model": cat.model_key,
            "provider_id": cat.provider_id,
            "billing_mode": winner["provider"].billing_mode,
            "lineage": winner["lineage"],
            "zdr": winner["zdr"],
            "lightweight": winner["lightweight"],
            "tier_requested": tier_clean,
            "tier_fallback": tier_fallback,
            "discount_label": winner.get("discount_label", ""),
            "variant": chosen_var,
            "variant_status": var_status,
            "agent": selected_agent,
            "role": role_clean,
            "style": style_clean,
            "role_inferred": role_inferred,
            "style_inferred": style_inferred,
            "selection_mode": "auto",
            "selection_strategy": eff_strategy,
            "selection_probability": sel_prob,
            "diversify_active": diversify_active,
            "diversity_reason": diversity_reason,
            "top_model": top_model,
            "lightweight_quota_applied": lightweight_quota_applied,
            "lightweight_fallback": lightweight_fallback,
            "cohort": {
                "total_after": total_after,
                "lightweight_before": int(cohort_lightweight_before),
                "required_lightweight": required_light,
            },
            "candidate_probabilities": cand_probs,
            "diversity_probabilities": diversity_probabilities,
            "candidate_scores": {c["catalog"].model_key: c["total_score"] for c in pool},
            "catalog_source": catalog_source,
            "score": winner["total_score"],
            "breakdown": winner["breakdown"],
            "task_scores": winner["task_scores"],
            "personality_scores": winner["personality_scores"],
            "alternatives": alts,
            "go_usage": go_usage.to_dict() if go_usage else None,
        }

    def _evaluate_all(
        self,
        catalog: list[CatalogModel],
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
        go_usage: UsageSnapshot | None,
        req_modalities: set[str],
        req_tokens: int,
        excluded_lineages: set[str],
        excluded_models: set[str],
        zdr_only: bool,
        allow_payg: bool,
        active_counts: dict[str, int],
        model_counts: dict[str, int],
        now_utc: datetime.datetime,
        include_payg: bool,
        active_author_lineage: str | None = None,
        allowed_providers: set[str] | None = None,
        excluded_providers: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        cands: list[dict[str, Any]] = []
        drops: dict[str, str] = {}
        for cat in catalog:
            cand, reason = self._evaluate_candidate(
                cat, policy, role_pol, style_pol, go_usage, req_modalities, req_tokens,
                excluded_lineages, excluded_models, zdr_only, allow_payg, active_counts, model_counts, now_utc,
                include_payg, active_author_lineage=active_author_lineage,
                allowed_providers=allowed_providers, excluded_providers=excluded_providers,
            )
            if cand is not None:
                cands.append(cand)
            elif reason:
                drops[cat.model_key] = reason

        cands.sort(
            key=lambda c: (
                -c["total_score"],
                -c["provider"].priority,
                -c["base_score"],
                c["catalog"].provider_id,
                c["catalog"].model_id,
            )
        )
        if policy.defaults.dedupe_same_model and cands:
            seen_ids: set[str] = set()
            deduped: list[dict[str, Any]] = []
            for cand in cands:
                mid = cand["catalog"].model_id
                if mid in seen_ids:
                    drops[cand["catalog"].model_key] = "DUPLICATE_MODEL_SHADOWED"
                else:
                    seen_ids.add(mid)
                    deduped.append(cand)
            cands = deduped
        return cands, drops

    def _find_alternatives(
        self,
        catalog: list[CatalogModel],
        policy: RoutingPolicyConfig,
        role_pol: RolePolicy | None,
        style_pol: StylePolicy | None,
        go_usage: UsageSnapshot | None,
        req_modalities: set[str],
        req_tokens: int,
        excluded_lineages: set[str],
        excluded_models: set[str],
        zdr_only: bool,
        active_counts: dict[str, int],
        model_counts: dict[str, int],
        now_utc: datetime.datetime,
        include_payg: bool,
    ) -> list[dict[str, Any]]:
        cands, _ = self._evaluate_all(
            catalog, policy, role_pol, style_pol, go_usage, req_modalities, req_tokens,
            excluded_lineages, excluded_models, zdr_only, False, active_counts, model_counts, now_utc, include_payg=include_payg,
        )
        return cands

    def describe_models(
        self,
        *,
        provider_filter: str = "",
        search_filter: str = "",
        role: str | None = None,
        style: str | None = None,
        zdr_only: bool | None = None,
        diversify: bool | None = None,
        include_disabled: bool = False,
        refresh: bool = False,
        count: int = 1,
        in_flight: Any = None,
    ) -> dict[str, Any]:
        policy = self.policy_store.get_config()
        catalog, catalog_source = self.catalog_adapter.get_catalog(refresh=refresh, in_flight=in_flight)
        needs_go = any(
            p.enabled and p.billing_mode == "shared_quota" and p.quota_source == "opencode_go"
            for p in policy.providers.values()
        )
        go_usage = self.usage_adapter.get_go_usage(refresh=refresh, in_flight=in_flight) if needs_go else None
        now = datetime.datetime.now(datetime.timezone.utc)

        eff_zdr = policy.defaults.zdr_only if zdr_only is None else bool(zdr_only)
        role_name = (role or policy.defaults.role).strip().lower()
        role_pol = policy.roles.get(role_name)
        style_name = (style or policy.defaults.style or "auto").strip().lower()
        count_clamped = max(1, min(16, int(count)))

        routing_preview = None
        try:
            routing_preview = self.select(
                role=role_name if role_pol else None,
                style=style_name if style_name else None,
                zdr_only=eff_zdr,
                refresh_catalog=False,
                deterministic=True,
                diversify=diversify,
                in_flight=in_flight,
            )
            would_div, div_trig = self.resolve_diversity_decision(
                policy=policy,
                role_pol=role_pol,
                role_clean=role_name,
                style_clean=style_name,
                prompt="",
                group=None,
                deterministic=False,
                diversify=diversify,
            )
            routing_preview["would_diversify"] = would_div
            routing_preview["diversity_trigger"] = div_trig
        except PolicyError as exc:
            routing_preview = {"error": str(exc)}

        batch_preview: list[dict[str, Any]] | None = None
        if count_clamped >= 2:
            batch_preview = []
            light_so_far = 0
            sim_model_counts: dict[str, int] = {}
            for idx in range(count_clamped):
                try:
                    bsel = self.select(
                        role=role_name if role_pol else None,
                        style=style_name if style_name else None,
                        zdr_only=eff_zdr,
                        diversify=diversify,
                        active_model_counts=sim_model_counts,
                        refresh_catalog=False,
                        cohort_total_before=idx,
                        cohort_lightweight_before=light_so_far,
                        in_flight=in_flight,
                    )
                    sim_model_counts[bsel["base_model"]] = sim_model_counts.get(bsel["base_model"], 0) + 1
                    if bsel.get("lightweight"):
                        light_so_far += 1
                    batch_preview.append(
                        {
                            "agent_index": idx + 1,
                            "model": bsel["base_model"],
                            "lightweight": bsel["lightweight"],
                            "probability": bsel["selection_probability"],
                            "lightweight_quota_applied": bsel["lightweight_quota_applied"],
                            "diversify_active": bsel["diversify_active"],
                            "selection_strategy": bsel["selection_strategy"],
                        }
                    )
                except PolicyError as exc:
                    batch_preview.append({"agent_index": idx + 1, "error": str(exc)})
                    break

        role_leaders: dict[str, dict[str, Any]] = {}
        for r_key, r_pol in policy.roles.items():
            rcands, _ = self._evaluate_all(
                catalog,
                policy,
                r_pol,
                None,
                go_usage,
                {"text"},
                1,
                set(),
                set(),
                eff_zdr,
                False,
                {},
                {},
                now,
                include_payg=False,
            )
            if rcands:
                top_c = rcands[0]
                role_leaders[r_key] = {
                    "model": top_c["catalog"].model_key,
                    "score": top_c["total_score"],
                    "lightweight": top_c["lightweight"],
                    "diversify_by_default": r_pol.diversify_by_default,
                }

        details: list[dict[str, Any]] = []
        filtered_keys: list[str] = []
        for cat in catalog:
            if provider_filter and cat.provider_id.lower() != provider_filter:
                continue
            if search_filter and search_filter not in cat.model_key.lower():
                continue
            prov = policy.providers.get(cat.provider_id)
            prof = policy.models.get(cat.model_key)
            denied = bool(prov and _matches_any_pattern(cat.model_id, cat.model_key, prov.deny_models))
            policy_disabled = bool((prov is not None and not prov.enabled) or (prof is not None and not prof.enabled))
            if not include_disabled:
                if prov is None or not prov.enabled or not cat.enabled:
                    continue
                if prof is not None and not prof.enabled:
                    continue
                if prof is None and not prov.allow_unlisted_models:
                    continue
                if denied:
                    continue
                if not _matches_any_pattern(cat.model_id, cat.model_key, prov.allow_models):
                    continue
            lineage = resolve_lineage(cat.model_key, cat, policy)
            eff_model_zdr = self._effective_zdr(cat.model_key, prov, policy) if prov else False
            if eff_zdr and not eff_model_zdr:
                continue
            filtered_keys.append(cat.model_key)
            cooldown = self.cooldowns.get_model_block(cat.model_key) or (
                self.cooldowns.get_provider_block(cat.provider_id)[0]
                if self.cooldowns.get_provider_block(cat.provider_id)
                else None
            )
            night_bonus, discount_label = _active_discount_window(cat.model_id, cat.model_key, prov, now) if prov else (0, "")
            aa_entry = self._get_aa_entry(cat.model_key, policy)
            eff_mods = sorted(self._effective_modalities(cat, prof, aa_entry))
            eff_ctx = self._effective_context_limit(cat, aa_entry)
            eff_task, eff_pers, base_score = self._merged_scores(prof, aa_entry, policy)
            is_light = resolve_is_lightweight(cat.model_key, cat, policy, aa_entry)
            details.append(
                {
                    "model": cat.model_key,
                    "provider": cat.provider_id,
                    "lineage": lineage,
                    "billing": prov.billing_mode if prov else "unknown",
                    "zdr": eff_model_zdr,
                    "lightweight": is_light,
                    "variants": list(cat.variants),
                    "input_modalities": eff_mods,
                    "context_limit": eff_ctx,
                    "score": base_score,
                    "aa_slug": (prof.aa_slug if prof and prof.aa_slug else (aa_entry.get("aa_slug") if aa_entry else "")),
                    "task_scores": eff_task,
                    "personality_scores": eff_pers,
                    "tags": list(prof.tags) if prof else [],
                    "notes": prof.notes if prof else "",
                    "night_discount_active": night_bonus > 0,
                    "discount_label": discount_label,
                    "policy_denied": denied,
                    "policy_disabled": policy_disabled,
                    "cooldown": cooldown,
                }
            )

        default_model = (
            routing_preview.get("base_model")
            if isinstance(routing_preview, dict) and routing_preview.get("base_model")
            else (filtered_keys[0] if filtered_keys else "")
        )
        return {
            "default_model": default_model,
            "all_keys": [c.model_key for c in catalog],
            "filtered_keys": filtered_keys,
            "model_details": details,
            "role_leaders": role_leaders,
            "routing_preview": routing_preview,
            "batch_preview": batch_preview,
            "catalog_source": catalog_source,
            "go_usage": go_usage.to_dict() if go_usage else None,
            "active_discounts": active_provider_discounts(policy, now),
        }

"""TOML validation and hot-reloading store for opencode-mcp v0.7.0 routing policy."""

from __future__ import annotations

import math
import os
import re
import threading
import time
import tomllib
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aa_sync import PERSONALITY_DIMENSIONS, TASK_DIMENSIONS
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
    DefaultsPolicy,
    DiscountWindow,
    LifecyclePolicy,
    MANDATORY_PROTECTED_PATHS,
    ModelProfile,
    PolicyError,
    ProviderPolicy,
    RolePolicy,
    RoutingPolicyConfig,
    SecurityPolicy,
    StylePolicy,
    VALID_AGENTS,
    VALID_BILLING_MODES,
    VALID_DIVERSITY_SAMPLING_MODES,
    VALID_MODALITIES,
    VALID_QUOTA_UNKNOWN_MODES,
    VALID_SELECTION_STRATEGIES,
)

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$|^24:00$")
_DAY_MAP: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}


def _parse_hhmm(value: str, field_name: str) -> int:
    if not isinstance(value, str) or not _TIME_RE.match(value.strip()):
        raise ValueError(f"Invalid HH:MM time in {field_name}: {value!r}")
    s = value.strip()
    if s == "24:00":
        return 24 * 60
    hh, mm = s.split(":", 1)
    return int(hh) * 60 + int(mm)


def _parse_days(raw: Any, field_name: str) -> tuple[int, ...]:
    if raw is None:
        return (0, 1, 2, 3, 4, 5, 6)
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, list):
        if not raw:
            return (0, 1, 2, 3, 4, 5, 6)
        items = raw
    else:
        raise ValueError(f"{field_name} must be a string or list of days")
    days_set: list[int] = []
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            if not (0 <= item <= 6):
                raise ValueError(f"{field_name} integer day out of range 0..6: {item}")
            val_list = [item]
        elif isinstance(item, str):
            tok = item.strip().lower()
            if tok in ("all", "*"):
                val_list = [0, 1, 2, 3, 4, 5, 6]
            elif tok == "weekdays":
                val_list = [0, 1, 2, 3, 4]
            elif tok == "weekends":
                val_list = [5, 6]
            elif tok in _DAY_MAP:
                val_list = [_DAY_MAP[tok]]
            else:
                raise ValueError(f"{field_name} unknown day token: {item!r}")
        else:
            raise ValueError(f"{field_name} invalid day entry: {item!r}")
        for d in val_list:
            if d not in days_set:
                days_set.append(d)
    return tuple(sorted(days_set))


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be boolean, got {type(val).__name__}")
    return val


def _as_int(val: Any, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be integer, got {type(val).__name__}")
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {val}")
    return val


def _as_str_tuple(val: Any, name: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"{name} must be list of strings")
    return tuple(x.strip() for x in val if x.strip())


def _as_float(val: Any, name: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if minimum is not None and fval < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {fval}")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {fval}")
    return fval


def _parse_weight_map(
    raw_map: Any,
    allowed_keys: tuple[str, ...],
    name: str,
    minimum: float,
    maximum: float,
) -> dict[str, float]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        raise ValueError(f"{name} must be a table")
    out: dict[str, float] = {}
    for k, v in raw_map.items():
        if k not in allowed_keys:
            raise ValueError(f"{name} contains unknown dimension {k!r}; allowed: {', '.join(allowed_keys)}")
        out[k] = _as_float(v, f"{name}.{k}", minimum, maximum)
    return out


def _parse_score_map(raw_map: Any, allowed_keys: tuple[str, ...], name: str) -> dict[str, float]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        raise ValueError(f"{name} must be a table")
    out: dict[str, float] = {}
    for k, v in raw_map.items():
        if k not in allowed_keys:
            raise ValueError(f"{name} contains unknown dimension {k!r}; allowed: {', '.join(allowed_keys)}")
        out[k] = _as_float(v, f"{name}.{k}", 0.0, 100.0)
    return out


def _warn_unknown_keys(
    table: dict[str, Any],
    allowed: frozenset[str],
    section_label: str,
    warnings: list[str],
) -> None:
    """Append non-fatal warnings for unknown keys inside a policy TOML table."""
    for key in table:
        if key not in allowed:
            warnings.append(f"Unknown key ignored in [{section_label}]: {key}")


def _normalize_protected_key(raw_path: str) -> str:
    """Expand tilde and normalize path for protected-path deduplication checks."""
    expanded = os.path.expanduser(raw_path.strip())
    return os.path.normpath(os.path.realpath(expanded))


def _merge_protected_paths(configured_paths: tuple[str, ...]) -> tuple[str, ...]:
    """Always union MANDATORY_PROTECTED_PATHS with user-configured paths, preserving order and ~ forms."""
    merged: list[str] = []
    seen_norms: list[str] = []
    for raw_p in (*MANDATORY_PROTECTED_PATHS, *configured_paths):
        cleaned = raw_p.strip()
        if not cleaned:
            continue
        if len(cleaned) > 1:
            cleaned = cleaned.rstrip("/") or cleaned
        norm = _normalize_protected_key(cleaned)
        covered = any(
            norm == ex or norm.startswith(ex if ex == os.sep else ex + os.sep)
            for ex in seen_norms
        )
        if not covered:
            merged.append(cleaned)
            seen_norms.append(norm)
    return tuple(merged)


def _parse_defaults_section(raw: dict[str, Any], version: int, warnings: list[str]) -> DefaultsPolicy:
    d_raw = raw.get("defaults") or {}
    if not isinstance(d_raw, dict):
        raise ValueError("[defaults] must be a table")
    _warn_unknown_keys(d_raw, ALLOWED_DEFAULTS_KEYS, "defaults", warnings)

    quota_unknown_mode = str(d_raw.get("quota_unknown_mode", "degrade")).strip()
    if quota_unknown_mode not in VALID_QUOTA_UNKNOWN_MODES:
        raise ValueError(f"defaults.quota_unknown_mode invalid: {quota_unknown_mode!r}")

    default_style = str(d_raw.get("style", "auto")).strip().lower() or "auto"
    default_infer = version >= 2
    default_aa = version >= 2
    default_strategy = "conditional" if version >= 2 else "deterministic"
    selection_strategy = str(d_raw.get("selection_strategy", default_strategy)).strip().lower()
    if selection_strategy not in VALID_SELECTION_STRATEGIES:
        raise ValueError(f"defaults.selection_strategy invalid: {selection_strategy!r}")

    raw_dsm = d_raw.get("diversity_sampling_mode", "softmax")
    if not isinstance(raw_dsm, str):
        raise ValueError(f"defaults.diversity_sampling_mode must be string, got {type(raw_dsm).__name__}")
    diversity_sampling_mode = raw_dsm.strip().lower()
    if diversity_sampling_mode not in VALID_DIVERSITY_SAMPLING_MODES:
        raise ValueError(f"defaults.diversity_sampling_mode invalid: {diversity_sampling_mode!r}")

    return DefaultsPolicy(
        role=str(d_raw.get("role", "coding")).strip() or "coding",
        style=default_style,
        zdr_only=_as_bool(d_raw.get("zdr_only", False), "defaults.zdr_only"),
        quota_unknown_mode=quota_unknown_mode,
        degrade_penalty=_as_int(d_raw.get("degrade_penalty", 60), "defaults.degrade_penalty", 0, 1000),
        tag_bonus=_as_int(d_raw.get("tag_bonus", 25), "defaults.tag_bonus", 0, 500),
        diversity_bonus=_as_int(d_raw.get("diversity_bonus", 50), "defaults.diversity_bonus", 0, 500),
        auto_infer_from_prompt=_as_bool(
            d_raw.get("auto_infer_from_prompt", default_infer),
            "defaults.auto_infer_from_prompt",
        ),
        active_model_penalty=_as_int(
            d_raw.get("active_model_penalty", 35),
            "defaults.active_model_penalty",
            0,
            500,
        ),
        use_aa_cache=_as_bool(d_raw.get("use_aa_cache", default_aa), "defaults.use_aa_cache"),
        selection_strategy=selection_strategy,
        diversity_sampling_mode=diversity_sampling_mode,
        softmax_temperature=_as_float(
            d_raw.get("softmax_temperature", 50.0),
            "defaults.softmax_temperature",
            1.0,
            1000.0,
        ),
        score_exponent=_as_float(d_raw.get("score_exponent", 1.0), "defaults.score_exponent", 0.1, 10.0),
        min_multi_agent_lightweight_ratio=_as_float(
            d_raw.get("min_multi_agent_lightweight_ratio", 0.50),
            "defaults.min_multi_agent_lightweight_ratio",
            0.0,
            1.0,
        ),
        dedupe_same_model=_as_bool(
            d_raw.get("dedupe_same_model", version >= 2),
            "defaults.dedupe_same_model",
        ),
        diversity_min_score_ratio=_as_float(
            d_raw.get("diversity_min_score_ratio", 0.0),
            "defaults.diversity_min_score_ratio",
            0.0,
            0.99,
        ),
        ignore_remaining_quota=_as_bool(
            d_raw.get("ignore_remaining_quota", False),
            "defaults.ignore_remaining_quota",
        ),
        prefer_aa_cache=_as_bool(
            d_raw.get("prefer_aa_cache", False),
            "defaults.prefer_aa_cache",
        ),
    )


def _parse_lifecycle_section(raw: dict[str, Any], warnings: list[str]) -> LifecyclePolicy:
    l_raw = raw.get("lifecycle") or {}
    if not isinstance(l_raw, dict):
        raise ValueError("[lifecycle] must be a table")
    _warn_unknown_keys(l_raw, ALLOWED_LIFECYCLE_KEYS, "lifecycle", warnings)
    default_wall = _as_int(
        l_raw.get("default_wall_timeout_seconds", 1800),
        "lifecycle.default_wall_timeout_seconds",
        10,
        86400,
    )
    max_wall = _as_int(
        l_raw.get("max_wall_timeout_seconds", 7200),
        "lifecycle.max_wall_timeout_seconds",
        default_wall,
        86400,
    )
    return LifecyclePolicy(
        rpc_handover_seconds=_as_int(l_raw.get("rpc_handover_seconds", 160), "lifecycle.rpc_handover_seconds", 1, 175),
        stall_warn_seconds=_as_int(l_raw.get("stall_warn_seconds", 300), "lifecycle.stall_warn_seconds", 1, 7200),
        inactivity_timeout_seconds=_as_int(
            l_raw.get("inactivity_timeout_seconds", 1200),
            "lifecycle.inactivity_timeout_seconds",
            1,
            86400,
        ),
        default_wall_timeout_seconds=default_wall,
        max_wall_timeout_seconds=max_wall,
        max_background_workers=_as_int(l_raw.get("max_background_workers", 4), "lifecycle.max_background_workers", 1, 32),
        max_active_processes=_as_int(l_raw.get("max_active_processes", 6), "lifecycle.max_active_processes", 1, 32),
        done_retention_seconds=_as_int(l_raw.get("done_retention_seconds", 86400), "lifecycle.done_retention_seconds", 60, 2592000),
        failed_retention_seconds=_as_int(
            l_raw.get("failed_retention_seconds", 259200),
            "lifecycle.failed_retention_seconds",
            60,
            2592000,
        ),
    )


def _parse_security_section(raw: dict[str, Any], warnings: list[str]) -> SecurityPolicy:
    s_raw = raw.get("security") or {}
    if not isinstance(s_raw, dict):
        raise ValueError("[security] must be a table")
    _warn_unknown_keys(s_raw, ALLOWED_SECURITY_KEYS, "security", warnings)
    configured_protected = _as_str_tuple(s_raw.get("protected_paths"), "security.protected_paths")
    return SecurityPolicy(
        allow_reserved_inspect=_as_bool(s_raw.get("allow_reserved_inspect", False), "security.allow_reserved_inspect"),
        protected_paths=_merge_protected_paths(configured_protected),
    )


def _parse_providers_section(raw: dict[str, Any], warnings: list[str]) -> dict[str, ProviderPolicy]:
    p_raw = raw.get("providers") or {}
    if not isinstance(p_raw, dict) or not p_raw:
        raise ValueError("[providers] must be a non-empty table")
    providers: dict[str, ProviderPolicy] = {}
    for pid, pval in p_raw.items():
        if not isinstance(pval, dict):
            raise ValueError(f"[providers.{pid}] must be a table")
        _warn_unknown_keys(pval, ALLOWED_PROVIDER_KEYS, f"providers.{pid}", warnings)
        bmode = str(pval.get("billing_mode", "flat")).strip()
        if bmode not in VALID_BILLING_MODES:
            raise ValueError(f"providers.{pid}.billing_mode invalid: {bmode!r}")
        windows_list: list[DiscountWindow] = []
        raw_windows = pval.get("discount_windows") or []
        if not isinstance(raw_windows, list):
            raise ValueError(f"providers.{pid}.discount_windows must be a list")
        for idx, w in enumerate(raw_windows):
            if not isinstance(w, dict):
                raise ValueError(f"providers.{pid}.discount_windows[{idx}] must be a table")
            _warn_unknown_keys(w, ALLOWED_DISCOUNT_WINDOW_KEYS, f"providers.{pid}.discount_windows[{idx}]", warnings)
            tz_name = str(w.get("tz", "Asia/Seoul")).strip()
            try:
                ZoneInfo(tz_name)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Invalid timezone {tz_name!r} in providers.{pid}") from exc
            raw_label = w.get("label", "")
            if raw_label is None:
                raw_label = ""
            if not isinstance(raw_label, str):
                raise ValueError(f"providers.{pid}.discount_windows[{idx}].label must be a string")
            windows_list.append(
                DiscountWindow(
                    tz=tz_name,
                    start_minutes=_parse_hhmm(str(w.get("start", "")), f"providers.{pid}.discount_windows[{idx}].start"),
                    end_minutes=_parse_hhmm(str(w.get("end", "")), f"providers.{pid}.discount_windows[{idx}].end"),
                    bonus=_as_int(w.get("bonus", 0), f"providers.{pid}.discount_windows[{idx}].bonus", 0, 500),
                    models=_as_str_tuple(w.get("models"), f"providers.{pid}.discount_windows[{idx}].models"),
                    days=_parse_days(w.get("days"), f"providers.{pid}.discount_windows[{idx}].days"),
                    label=raw_label.strip(),
                )
            )
        providers[pid] = ProviderPolicy(
            provider_id=pid,
            enabled=_as_bool(pval.get("enabled", True), f"providers.{pid}.enabled"),
            billing_mode=bmode,
            priority=_as_int(pval.get("priority", 0), f"providers.{pid}.priority", -1000, 1000),
            max_concurrency=_as_int(pval.get("max_concurrency", 4), f"providers.{pid}.max_concurrency", 1, 64),
            default_zdr=_as_bool(pval.get("default_zdr", False), f"providers.{pid}.default_zdr"),
            allow_unlisted_models=_as_bool(pval.get("allow_unlisted_models", True), f"providers.{pid}.allow_unlisted_models"),
            quota_source=str(pval.get("quota_source", "none")).strip() or "none",
            allow_models=_as_str_tuple(pval.get("allow_models", ["*"]), f"providers.{pid}.allow_models"),
            deny_models=_as_str_tuple(pval.get("deny_models", []), f"providers.{pid}.deny_models"),
            discount_windows=tuple(windows_list),
        )
    return providers


def _parse_roles_section(
    raw: dict[str, Any],
    defaults: DefaultsPolicy,
    warnings: list[str],
) -> dict[str, RolePolicy]:
    r_raw = raw.get("roles") or {}
    if not isinstance(r_raw, dict):
        raise ValueError("[roles] must be a table")
    roles: dict[str, RolePolicy] = {}
    for rname, rval in r_raw.items():
        if not isinstance(rval, dict):
            raise ValueError(f"[roles.{rname}] must be a table")
        _warn_unknown_keys(rval, ALLOWED_ROLE_KEYS, f"roles.{rname}", warnings)
        def_agent = str(rval.get("default_agent", "plan")).strip()
        if def_agent not in VALID_AGENTS:
            raise ValueError(f"roles.{rname}.default_agent invalid: {def_agent!r}")
        qweight = _as_float(
            rval.get("quota_penalty_weight", 1.0),
            f"roles.{rname}.quota_penalty_weight",
            0.0,
            None,
        )
        diversity = str(rval.get("diversity", "")).strip()
        if diversity not in ("", "cross_provider"):
            raise ValueError(f"roles.{rname}.diversity invalid: {diversity!r}")
        t_blend_raw = rval.get("task_blend")
        p_blend_raw = rval.get("personality_blend")
        if t_blend_raw is None and p_blend_raw is None:
            t_blend, p_blend = 0.70, 0.30
        elif t_blend_raw is not None and p_blend_raw is None:
            t_blend = _as_float(t_blend_raw, f"roles.{rname}.task_blend", 0.0, 1.0)
            p_blend = round(1.0 - t_blend, 4)
        elif p_blend_raw is not None and t_blend_raw is None:
            p_blend = _as_float(p_blend_raw, f"roles.{rname}.personality_blend", 0.0, 1.0)
            t_blend = round(1.0 - p_blend, 4)
        else:
            t_blend = _as_float(t_blend_raw, f"roles.{rname}.task_blend", 0.0, 1.0)
            p_blend = _as_float(p_blend_raw, f"roles.{rname}.personality_blend", 0.0, 1.0)
            total_b = t_blend + p_blend
            if total_b > 0:
                t_blend /= total_b
                p_blend /= total_b
            else:
                t_blend, p_blend = 0.70, 0.30

        div_default_raw = rval.get("diversify_by_default")
        div_by_default = (
            _as_bool(div_default_raw, f"roles.{rname}.diversify_by_default")
            if div_default_raw is not None
            else (defaults.selection_strategy == "conditional" and rname in ("review", "creative"))
        )
        roles[rname] = RolePolicy(
            role_name=rname,
            default_agent=def_agent,
            prefer_tags=_as_str_tuple(rval.get("prefer_tags", []), f"roles.{rname}.prefer_tags"),
            require_tags=_as_str_tuple(rval.get("require_tags", []), f"roles.{rname}.require_tags"),
            diversity=diversity,
            diversity_bonus=_as_int(
                rval.get("diversity_bonus", defaults.diversity_bonus),
                f"roles.{rname}.diversity_bonus",
                0,
                500,
            ),
            quota_penalty_weight=float(qweight),
            task_weights=_parse_weight_map(
                rval.get("task_weights"), TASK_DIMENSIONS, f"roles.{rname}.task_weights", 0.0, 5.0
            ),
            personality_weights=_parse_weight_map(
                rval.get("personality_weights"),
                PERSONALITY_DIMENSIONS,
                f"roles.{rname}.personality_weights",
                -5.0,
                5.0,
            ),
            task_blend=float(t_blend),
            personality_blend=float(p_blend),
            diversify_by_default=div_by_default,
        )

    if defaults.role not in roles and roles:
        warnings.append(f"defaults.role '{defaults.role}' not defined in [roles]")
    return roles


def _parse_styles_section(raw: dict[str, Any], warnings: list[str]) -> dict[str, StylePolicy]:
    st_raw = raw.get("styles") or {}
    if not isinstance(st_raw, dict):
        raise ValueError("[styles] must be a table")
    styles: dict[str, StylePolicy] = {}
    for sname, sval in st_raw.items():
        if not isinstance(sval, dict):
            raise ValueError(f"[styles.{sname}] must be a table")
        _warn_unknown_keys(sval, ALLOWED_STYLE_KEYS, f"styles.{sname}", warnings)
        styles[sname.lower()] = StylePolicy(
            style_name=sname.lower(),
            personality_weights=_parse_weight_map(
                sval.get("personality_weights"),
                PERSONALITY_DIMENSIONS,
                f"styles.{sname}.personality_weights",
                -5.0,
                5.0,
            ),
            task_weights=_parse_weight_map(
                sval.get("task_weights"),
                TASK_DIMENSIONS,
                f"styles.{sname}.task_weights",
                0.0,
                5.0,
            ),
            personality_blend=_as_float(
                sval.get("personality_blend", 0.55),
                f"styles.{sname}.personality_blend",
                0.0,
                1.0,
            ),
        )
    return styles


def _parse_models_section(raw: dict[str, Any], warnings: list[str]) -> dict[str, ModelProfile]:
    m_raw = raw.get("models") or {}
    if not isinstance(m_raw, dict):
        raise ValueError("[models] must be a table")
    models: dict[str, ModelProfile] = {}
    for mkey, mval in m_raw.items():
        if "/" not in mkey:
            raise ValueError(f"Model key must be '<provider>/<id>': {mkey!r}")
        if not isinstance(mval, dict):
            raise ValueError(f"[models.{mkey}] must be a table")
        _warn_unknown_keys(mval, ALLOWED_MODEL_KEYS, f"models.{mkey}", warnings)
        zdr_val = mval.get("zdr")
        if zdr_val is not None and not isinstance(zdr_val, bool):
            raise ValueError(f"models.{mkey}.zdr must be boolean")
        light_val = mval.get("lightweight")
        if light_val is not None and not isinstance(light_val, bool):
            raise ValueError(f"models.{mkey}.lightweight must be boolean")
        score_val = _as_float(mval.get("score", 50), f"models.{mkey}.score", 0.0, 100.0)
        raw_mods = _as_str_tuple(mval.get("modalities"), f"models.{mkey}.modalities")
        mods_lower = tuple(m.lower() for m in raw_mods)
        for mod in mods_lower:
            if mod not in VALID_MODALITIES:
                raise ValueError(f"models.{mkey}.modalities invalid entry {mod!r}")
        models[mkey] = ModelProfile(
            model_key=mkey,
            enabled=_as_bool(mval.get("enabled", True), f"models.{mkey}.enabled"),
            lineage=str(mval.get("lineage", "")).strip().lower(),
            zdr=zdr_val,
            score=int(round(score_val)),
            tags=_as_str_tuple(mval.get("tags", []), f"models.{mkey}.tags"),
            notes=str(mval.get("notes", "")).strip(),
            aa_slug=str(mval.get("aa_slug", "")).strip(),
            lightweight=light_val,
            modalities=mods_lower,
            task_scores=_parse_score_map(
                mval.get("task_scores"), TASK_DIMENSIONS, f"models.{mkey}.task_scores"
            ),
            personality_scores=_parse_score_map(
                mval.get("personality_scores"),
                PERSONALITY_DIMENSIONS,
                f"models.{mkey}.personality_scores",
            ),
        )
    return models


def parse_and_validate_policy(raw: dict[str, Any]) -> RoutingPolicyConfig:
    """Validate parsed TOML dict into an immutable RoutingPolicyConfig."""
    if not isinstance(raw, dict):
        raise ValueError("Policy root must be a TOML table")

    version = _as_int(raw.get("version", 1), "version", minimum=1, maximum=2)
    warnings: list[str] = []

    for key in raw:
        if key not in ALLOWED_TOP_KEYS:
            warnings.append(f"Unknown top-level section ignored: {key}")

    defaults = _parse_defaults_section(raw, version, warnings)
    lifecycle = _parse_lifecycle_section(raw, warnings)
    security = _parse_security_section(raw, warnings)
    providers = _parse_providers_section(raw, warnings)
    roles = _parse_roles_section(raw, defaults, warnings)
    styles = _parse_styles_section(raw, warnings)
    models = _parse_models_section(raw, warnings)

    return RoutingPolicyConfig(
        version=version,
        defaults=defaults,
        lifecycle=lifecycle,
        security=security,
        providers=providers,
        roles=roles,
        models=models,
        styles=styles,
        warnings=tuple(warnings),
    )


class PolicyStore:
    """Thread-safe hot-reloading policy loader with Last-Known-Good fallback."""

    def __init__(self, path: str | None = None, logger: Any = None) -> None:
        self._explicit_path = path
        self._logger = logger
        self._lock = threading.Lock()
        self._lkg_config: RoutingPolicyConfig | None = None
        self._lkg_stat: tuple[int, int, int] | None = None
        self._lkg_loaded_at: float | None = None
        self._failed_stat: tuple[int, int, int] | None = None
        self._last_error: str | None = None
        self._perm_warning: str | None = None

    @property
    def path(self) -> str:
        if self._explicit_path:
            return self._explicit_path
        env_path = os.environ.get("OPENCODE_MCP_POLICY_FILE", "").strip()
        if env_path:
            return os.path.abspath(os.path.expanduser(env_path))
        return os.path.expanduser("~/.config/opencode-mcp/routing_policy.toml")

    def _log(self, level: str, msg: str) -> None:
        if self._logger is not None:
            self._logger.log(level, msg)

    def get_config(self) -> RoutingPolicyConfig:
        target = self.path
        with self._lock:
            try:
                st = os.stat(target)
            except OSError as exc:
                err = f"Policy file inaccessible ({target}): {exc}"
                self._last_error = err
                if self._lkg_config is not None:
                    return self._lkg_config
                raise PolicyError(err, {"code": "policy_unavailable", "path": target}) from exc

            if st.st_uid != os.getuid():
                err = f"Refusing policy file owned by uid={st.st_uid} (expected {os.getuid()}): {target}"
                self._last_error = err
                if self._lkg_config is not None:
                    return self._lkg_config
                raise PolicyError(err, {"code": "policy_security_error", "path": target})

            perm_warn = (
                f"Policy file {target} has permissive mode {oct(st.st_mode & 0o777)}; recommend 0600"
                if (st.st_mode & 0o022) != 0
                else None
            )
            self._perm_warning = perm_warn

            stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
            if self._lkg_config is not None and stat_key == self._lkg_stat:
                self._last_error = None
                return self._lkg_config
            if self._lkg_config is not None and stat_key == self._failed_stat:
                return self._lkg_config

            try:
                with open(target, "rb") as fh:
                    raw = tomllib.load(fh)
                cfg = parse_and_validate_policy(raw)
            except Exception as exc:
                err = f"Failed to load routing policy ({target}): {exc}"
                self._last_error = err
                self._failed_stat = stat_key
                self._log("WARN", err)
                if self._lkg_config is not None:
                    return self._lkg_config
                raise PolicyError(err, {"code": "policy_invalid", "path": target}) from exc

            self._lkg_config = cfg
            self._lkg_stat = stat_key
            self._lkg_loaded_at = time.time()
            self._failed_stat = None
            self._last_error = None
            self._log("INFO", f"Loaded routing policy from {target} (models={len(cfg.models)}, roles={len(cfg.roles)})")
            return cfg

    def status(self) -> dict[str, Any]:
        try:
            cfg = self.get_config()
            state = "stale_error" if self._last_error else "ok"
            warnings = list(cfg.warnings)
            if self._perm_warning:
                warnings.append(self._perm_warning)
            return {
                "status": state,
                "path": self.path,
                "loaded_at": self._lkg_loaded_at,
                "error": self._last_error,
                "warnings": warnings,
                "providers_count": len(cfg.providers),
                "roles_count": len(cfg.roles),
                "models_count": len(cfg.models),
            }
        except PolicyError as exc:
            return {
                "status": "error",
                "path": self.path,
                "loaded_at": self._lkg_loaded_at,
                "error": str(exc),
                "warnings": [self._perm_warning] if self._perm_warning else [],
            }

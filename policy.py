"""Declarative model & subscription policy engine for opencode-mcp v0.6.2.

Separates invariant selection principles (code) from human-editable subscription,
model capability, Artificial Analysis task/personality benchmarks, manager-discretion
scorecards, conditional diversity sampling, billing, and lifecycle conditions
(routing_policy.toml + aa_benchmarks.json).
"""

from __future__ import annotations

import datetime
import fnmatch
import json
import math
import os
import random
import re
import sys
import threading
import time
import tomllib
from dataclasses import dataclass, field
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_APP_DIR = os.path.dirname(os.path.realpath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from aa_sync import AABenchmarkStore, PERSONALITY_DIMENSIONS, TASK_DIMENSIONS
from version import VERSION

__version__ = VERSION

MANDATORY_PROTECTED_PATHS: tuple[str, ...] = (
    "~/.config/opencode-mcp",
    "~/.gemini",
    "~/.config/opencode",
    "~/.local/share/opencode",
    "~/.config/gh",
    "~/.config/telegram-bridge/tokens",
    "~/.ssh",
    "~/.gnupg",
)

ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {"version", "defaults", "lifecycle", "security", "providers", "roles", "styles", "models"}
)
ALLOWED_DEFAULTS_KEYS: frozenset[str] = frozenset(
    {
        "role",
        "style",
        "zdr_only",
        "quota_unknown_mode",
        "degrade_penalty",
        "tag_bonus",
        "diversity_bonus",
        "auto_infer_from_prompt",
        "active_model_penalty",
        "use_aa_cache",
        "prefer_aa_cache",
        "ignore_remaining_quota",
        "selection_strategy",
        "score_exponent",
        "diversity_min_score_ratio",
        "min_multi_agent_lightweight_ratio",
        "dedupe_same_model",
    }
)
ALLOWED_LIFECYCLE_KEYS: frozenset[str] = frozenset(
    {
        "rpc_handover_seconds",
        "stall_warn_seconds",
        "inactivity_timeout_seconds",
        "default_wall_timeout_seconds",
        "max_wall_timeout_seconds",
        "max_background_workers",
        "max_active_processes",
        "done_retention_seconds",
        "failed_retention_seconds",
    }
)
ALLOWED_SECURITY_KEYS: frozenset[str] = frozenset({"allow_reserved_inspect", "protected_paths"})
ALLOWED_PROVIDER_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "billing_mode",
        "priority",
        "max_concurrency",
        "default_zdr",
        "allow_unlisted_models",
        "quota_source",
        "allow_models",
        "deny_models",
        "discount_windows",
    }
)
ALLOWED_DISCOUNT_WINDOW_KEYS: frozenset[str] = frozenset(
    {"tz", "days", "start", "end", "bonus", "models", "label"}
)
ALLOWED_ROLE_KEYS: frozenset[str] = frozenset(
    {
        "default_agent",
        "prefer_tags",
        "require_tags",
        "diversity",
        "diversity_bonus",
        "quota_penalty_weight",
        "task_weights",
        "personality_weights",
        "task_blend",
        "personality_blend",
        "diversify_by_default",
    }
)
ALLOWED_STYLE_KEYS: frozenset[str] = frozenset(
    {"personality_weights", "task_weights", "personality_blend"}
)
ALLOWED_MODEL_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "lineage",
        "zdr",
        "lightweight",
        "aa_slug",
        "score",
        "modalities",
        "tags",
        "task_scores",
        "personality_scores",
        "notes",
    }
)

VALID_BILLING_MODES = ("flat", "shared_quota", "payg")
VALID_QUOTA_UNKNOWN_MODES = ("degrade", "block", "ignore")
VALID_AGENTS = ("build", "plan", "explore", "general")
VALID_EFFORTS = ("auto", "none", "low", "medium", "high", "xhigh", "max")
VALID_STYLES = ("auto", "structured", "concise", "expressive", "critical", "factual", "creative")
VALID_MODALITIES = ("text", "image", "pdf", "video", "audio")
VALID_SELECTION_STRATEGIES = ("conditional", "proportional", "deterministic")
VALID_TIERS = ("auto", "heavy", "lightweight")

_LIGHTWEIGHT_RE = re.compile(
    r"(?:^|[-_.])(flash|mini|nano|lite|haiku|small|luna|air|tiny)(?:$|[-_.0-9])",
    re.IGNORECASE,
)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_DIVERSITY_INTENT_RE = re.compile(
    r"\b("
    r"brainstorm\w*|"
    r"compare\s+(?:approaches|options|alternatives|solutions|architectures|models|designs)|"
    r"pros\s+and\s+cons|trade[- ]?offs?|"
    r"multiple\s+(?:perspectives|angles|viewpoints|approaches|options)|"
    r"divergent|second\s+opinion|devil'?s\s+advocate|"
    r"debate|consensus|ensemble|best[- ]of[- ]?\d+|"
    r"red[- ]team|cross[- ]?check|blind\s+(?:review|eval(?:uation)?)"
    r")\b|"
    r"다양한\s*(?:관점|시각|방식|해법|아이디어|대안)|"
    r"여러\s*(?:관점|시각|시도|대안|의견)|"
    r"브레인스토밍|장단점\s*비교|대안\s*비교|찬반|토론|합의|앙상블|레드팀|교차\s*검증|다각도|"
    r"블라인드\s*(?:리뷰|평가)|비판적\s*검토",
    re.IGNORECASE,
)
_ENSEMBLE_GROUP_RE = re.compile(
    r"(?:^|[-_.])(review|debate|council|consensus|brainstorm|diverse|eval|cmp|blind)(?:$|[-_.])",
    re.IGNORECASE,
)
_SYS_RNG = random.SystemRandom()

VARIANT_RANK: dict[str, int] = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "thinking": 3,
    "xhigh": 4,
    "max": 5,
}
VARIANT_SYNONYMS: dict[str, str] = {
    "off": "none",
    "disabled": "none",
    "nothink": "none",
    "minimal": "low",
    "min": "low",
    "light": "low",
    "med": "medium",
    "standard": "medium",
    "default": "medium",
    "think": "high",
    "thinking": "high",
    "reasoning": "high",
    "extrahigh": "xhigh",
    "veryhigh": "xhigh",
    "maximum": "max",
    "ultra": "max",
}

FAMILY_PREFIX_LINEAGE: tuple[tuple[str, str], ...] = (
    ("qwen", "qwen"),
    ("deepseek", "deepseek"),
    ("glm", "glm"),
    ("kimi", "kimi"),
    ("claude", "claude"),
    ("gpt", "gpt"),
    ("hy", "hy"),
    ("minimax", "minimax"),
    ("mimo", "mimo"),
)

EXTENSION_MODALITY: dict[str, str] = {
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
    "webp": "image",
    "gif": "image",
    "bmp": "image",
    "tif": "image",
    "tiff": "image",
    "pdf": "pdf",
    "mp4": "video",
    "mov": "video",
    "mkv": "video",
    "webm": "video",
    "avi": "video",
    "m4v": "video",
    "mp3": "audio",
    "wav": "audio",
    "m4a": "audio",
    "flac": "audio",
    "ogg": "audio",
    "opus": "audio",
}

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


class OpenCodeExecutionError(RuntimeError):
    """Base structured error shared across policy, worker, and server layers."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class PolicyError(OpenCodeExecutionError):
    """Structured error raised by policy parsing or routing."""


@dataclass(frozen=True)
class DiscountWindow:
    tz: str
    start_minutes: int
    end_minutes: int
    bonus: int
    models: tuple[str, ...]
    days: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    label: str = ""


@dataclass(frozen=True)
class ProviderPolicy:
    provider_id: str
    enabled: bool
    billing_mode: str
    priority: int
    max_concurrency: int
    default_zdr: bool
    allow_unlisted_models: bool
    quota_source: str
    allow_models: tuple[str, ...]
    deny_models: tuple[str, ...]
    discount_windows: tuple[DiscountWindow, ...]


@dataclass(frozen=True)
class RolePolicy:
    role_name: str
    default_agent: str
    prefer_tags: tuple[str, ...]
    require_tags: tuple[str, ...]
    diversity: str
    diversity_bonus: int
    quota_penalty_weight: float
    task_weights: dict[str, float] = field(default_factory=dict)
    personality_weights: dict[str, float] = field(default_factory=dict)
    task_blend: float = 0.70
    personality_blend: float = 0.30
    diversify_by_default: bool = False


@dataclass(frozen=True)
class StylePolicy:
    style_name: str
    personality_weights: dict[str, float] = field(default_factory=dict)
    task_weights: dict[str, float] = field(default_factory=dict)
    personality_blend: float = 0.55


@dataclass(frozen=True)
class ModelProfile:
    model_key: str
    enabled: bool
    lineage: str
    zdr: bool | None
    score: int
    tags: tuple[str, ...]
    notes: str
    aa_slug: str = ""
    lightweight: bool | None = None
    modalities: tuple[str, ...] = ()
    task_scores: dict[str, float] = field(default_factory=dict)
    personality_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LifecyclePolicy:
    rpc_handover_seconds: int = 160
    stall_warn_seconds: int = 300
    inactivity_timeout_seconds: int = 1200
    default_wall_timeout_seconds: int = 1800
    max_wall_timeout_seconds: int = 7200
    max_background_workers: int = 4
    max_active_processes: int = 6
    done_retention_seconds: int = 86400
    failed_retention_seconds: int = 259200


@dataclass(frozen=True)
class SecurityPolicy:
    allow_reserved_inspect: bool = False
    protected_paths: tuple[str, ...] = MANDATORY_PROTECTED_PATHS


@dataclass(frozen=True)
class DefaultsPolicy:
    role: str = "coding"
    style: str = "auto"
    zdr_only: bool = False
    quota_unknown_mode: str = "degrade"
    degrade_penalty: int = 60
    tag_bonus: int = 25
    diversity_bonus: int = 50
    auto_infer_from_prompt: bool = True
    active_model_penalty: int = 35
    use_aa_cache: bool = True
    selection_strategy: str = "conditional"
    score_exponent: float = 1.0
    min_multi_agent_lightweight_ratio: float = 0.50
    dedupe_same_model: bool = True
    diversity_min_score_ratio: float = 0.0
    ignore_remaining_quota: bool = False
    prefer_aa_cache: bool = False


@dataclass(frozen=True)
class RoutingPolicyConfig:
    version: int
    defaults: DefaultsPolicy
    lifecycle: LifecyclePolicy
    security: SecurityPolicy
    providers: dict[str, ProviderPolicy]
    roles: dict[str, RolePolicy]
    models: dict[str, ModelProfile]
    styles: dict[str, StylePolicy] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogModel:
    provider_id: str
    model_id: str
    model_key: str
    family: str
    variants: tuple[str, ...]
    input_modalities: tuple[str, ...]
    context_limit: int
    enabled: bool
    has_api_metadata: bool


@dataclass(frozen=True)
class UsageSnapshot:
    source: str
    available: bool
    stale: bool
    age_seconds: float
    rolling_percent: float | None
    weekly_percent: float | None
    monthly_percent: float | None
    limited: bool
    resets_at_ms: int | None
    error: str | None = None

    @property
    def pressure_ratio(self) -> float | None:
        if self.limited:
            return 1.0
        vals = [
            v
            for v in (self.rolling_percent, self.weekly_percent, self.monthly_percent)
            if v is not None
        ]
        if not vals:
            return None
        return max(0.0, min(1.0, max(vals) / 100.0))

    @property
    def resets_at_iso(self) -> str | None:
        if not self.resets_at_ms:
            return None
        dt = datetime.datetime.fromtimestamp(self.resets_at_ms / 1000.0, tz=datetime.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "available": self.available,
            "stale": self.stale,
            "age_seconds": self.age_seconds,
            "rolling_percent": self.rolling_percent,
            "weekly_percent": self.weekly_percent,
            "monthly_percent": self.monthly_percent,
            "limited": self.limited,
            "resets_at": self.resets_at_iso,
            "error": self.error,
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


def parse_and_validate_policy(raw: dict[str, Any]) -> RoutingPolicyConfig:
    """Validate parsed TOML dict into an immutable RoutingPolicyConfig."""
    if not isinstance(raw, dict):
        raise ValueError("Policy root must be a TOML table")

    version = _as_int(raw.get("version", 1), "version", minimum=1, maximum=2)
    warnings: list[str] = []

    for key in raw:
        if key not in ALLOWED_TOP_KEYS:
            warnings.append(f"Unknown top-level section ignored: {key}")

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
    defaults = DefaultsPolicy(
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

    l_raw = raw.get("lifecycle") or {}
    if not isinstance(l_raw, dict):
        raise ValueError("[lifecycle] must be a table")
    _warn_unknown_keys(l_raw, ALLOWED_LIFECYCLE_KEYS, "lifecycle", warnings)
    default_wall = _as_int(l_raw.get("default_wall_timeout_seconds", 1800), "lifecycle.default_wall_timeout_seconds", 10, 86400)
    max_wall = _as_int(l_raw.get("max_wall_timeout_seconds", 7200), "lifecycle.max_wall_timeout_seconds", default_wall, 86400)
    lifecycle = LifecyclePolicy(
        rpc_handover_seconds=_as_int(l_raw.get("rpc_handover_seconds", 160), "lifecycle.rpc_handover_seconds", 1, 175),
        stall_warn_seconds=_as_int(l_raw.get("stall_warn_seconds", 300), "lifecycle.stall_warn_seconds", 1, 7200),
        inactivity_timeout_seconds=_as_int(l_raw.get("inactivity_timeout_seconds", 1200), "lifecycle.inactivity_timeout_seconds", 1, 86400),
        default_wall_timeout_seconds=default_wall,
        max_wall_timeout_seconds=max_wall,
        max_background_workers=_as_int(l_raw.get("max_background_workers", 4), "lifecycle.max_background_workers", 1, 32),
        max_active_processes=_as_int(l_raw.get("max_active_processes", 6), "lifecycle.max_active_processes", 1, 32),
        done_retention_seconds=_as_int(l_raw.get("done_retention_seconds", 86400), "lifecycle.done_retention_seconds", 60, 2592000),
        failed_retention_seconds=_as_int(l_raw.get("failed_retention_seconds", 259200), "lifecycle.failed_retention_seconds", 60, 2592000),
    )

    s_raw = raw.get("security") or {}
    if not isinstance(s_raw, dict):
        raise ValueError("[security] must be a table")
    _warn_unknown_keys(s_raw, ALLOWED_SECURITY_KEYS, "security", warnings)
    configured_protected = _as_str_tuple(s_raw.get("protected_paths"), "security.protected_paths")
    security = SecurityPolicy(
        allow_reserved_inspect=_as_bool(s_raw.get("allow_reserved_inspect", False), "security.allow_reserved_inspect"),
        protected_paths=_merge_protected_paths(configured_protected),
    )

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
        qweight = rval.get("quota_penalty_weight", 1.0)
        if isinstance(qweight, bool) or not isinstance(qweight, (int, float)) or qweight < 0:
            raise ValueError(f"roles.{rname}.quota_penalty_weight must be >= 0")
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
            else (selection_strategy == "conditional" and rname in ("review", "creative"))
        )
        roles[rname] = RolePolicy(
            role_name=rname,
            default_agent=def_agent,
            prefer_tags=_as_str_tuple(rval.get("prefer_tags", []), f"roles.{rname}.prefer_tags"),
            require_tags=_as_str_tuple(rval.get("require_tags", []), f"roles.{rname}.require_tags"),
            diversity=diversity,
            diversity_bonus=_as_int(rval.get("diversity_bonus", defaults.diversity_bonus), f"roles.{rname}.diversity_bonus", 0, 500),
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
        score_raw = mval.get("score", 50)
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)) or not (0 <= score_raw <= 100):
            raise ValueError(f"models.{mkey}.score must be 0..100")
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
            score=int(round(float(score_raw))),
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
    """Thread-safe ephemeral cooldowns for 0-token runtime failures."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, tuple[str, float, str | None]] = {}
        self._providers: dict[str, tuple[str, float, str | None]] = {}

    def mark_model(self, model_key: str, reason: str, ttl_seconds: int, resets_at: str | None = None) -> None:
        with self._lock:
            self._models[model_key] = (reason, time.time() + max(1, ttl_seconds), resets_at)

    def mark_provider(self, provider_id: str, reason: str, ttl_seconds: int, resets_at: str | None = None) -> None:
        with self._lock:
            self._providers[provider_id] = (reason, time.time() + max(1, ttl_seconds), resets_at)

    def get_model_block(self, model_key: str) -> str | None:
        now = time.time()
        with self._lock:
            entry = self._models.get(model_key)
            if not entry:
                return None
            if entry[1] <= now:
                self._models.pop(model_key, None)
                return None
            return entry[0]

    def get_provider_block(self, provider_id: str) -> tuple[str, str | None] | None:
        now = time.time()
        with self._lock:
            entry = self._providers.get(provider_id)
            if not entry:
                return None
            if entry[1] <= now:
                self._providers.pop(provider_id, None)
                return None
            return entry[0], entry[2]

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            models = {
                k: {"reason": v[0], "remaining_seconds": int(v[1] - now), "resets_at": v[2]}
                for k, v in list(self._models.items())
                if v[1] > now
            }
            providers = {
                k: {"reason": v[0], "remaining_seconds": int(v[1] - now), "resets_at": v[2]}
                for k, v in list(self._providers.items())
                if v[1] > now
            }
        return {"models": models, "providers": providers}


def classify_failure(
    parsed: dict[str, Any], stderr_text: str, returncode: int, duration_ms: int, cancelled: bool = False
) -> dict[str, Any]:
    """Classify OpenCode failures deterministically and check if 0-token immediate retry is safe."""
    tok = parsed.get("tokens") or {}
    total_tokens = (
        int(tok.get("input") or 0)
        + int(tok.get("output") or 0)
        + int(tok.get("reasoning") or 0)
        + int(tok.get("cache_read") or 0)
        + int(tok.get("cache_write") or 0)
    )
    immediate_0tok = (
        total_tokens == 0
        and not (parsed.get("text") or "").strip()
        and not (parsed.get("tools_used") or [])
        and duration_ms <= 20000
    )

    err_pieces = []
    for e in parsed.get("errors") or []:
        err_pieces.append(f"{e.get('type', '')} {e.get('message', '')} {e.get('raw', '')}")
    haystack = " ".join([*err_pieces, stderr_text or "", parsed.get("non_json") or ""]).lower()

    m_retry = re.search(r"retryafterms\D*(\d+)", haystack)
    retry_after_ms = int(m_retry.group(1)) if m_retry else None

    err_class = "UNKNOWN"
    retryable = False
    cooldown_scope: str | None = None
    cooldown_seconds = 0

    if cancelled:
        err_class = "CANCELLED"
    elif re.search(r"access to model denied|eligible for using the model|model_not_allowed", haystack):
        err_class = "AUTH_DENIED"
        retryable = True
        cooldown_scope = "model"
        cooldown_seconds = 21600
    elif re.search(r"context (length|window).*(exceed|too long)|maximum context|prompt is too long", haystack):
        err_class = "CONTEXT_OVERFLOW"
    elif re.search(r"invalid.*(api key|token)|unauthor|\b401\b|credential", haystack):
        err_class = "AUTH_INVALID"
    elif re.search(r"model.*(not found|not available|unsupported|disabled)|no such model", haystack):
        err_class = "MODEL_UNAVAILABLE"
        retryable = True
        cooldown_scope = "model"
        cooldown_seconds = 600
    elif re.search(r"(variant|reasoning effort).*(unsupported|invalid|not found)", haystack):
        err_class = "VARIANT_UNSUPPORTED"
    elif re.search(r"(image|video|pdf|audio).*(not supported|unsupported)|modality", haystack):
        err_class = "MODALITY_UNSUPPORTED"
    elif re.search(r"opencode[- ]go|weekly limit|rolling limit|5h limit", haystack):
        err_class = "GO_LIMIT"
        retryable = True
        cooldown_scope = "provider"
        cooldown_seconds = max(300, int((retry_after_ms or 900000) / 1000))
    elif re.search(r"free[- ]limit|quota|credit|balance|exhausted|payment required|\b402\b|insufficient", haystack):
        err_class = "QUOTA_EXHAUSTED"
        retryable = True
        cooldown_scope = "provider"
        cooldown_seconds = max(300, int((retry_after_ms or 900000) / 1000))
    elif re.search(r"rate limit|too many requests|\b429\b|concurren|overload", haystack):
        err_class = "RATE_LIMITED"
        retryable = True
        cooldown_scope = "provider"
        cooldown_seconds = max(30, min(300, int((retry_after_ms or 60000) / 1000)))
    elif re.search(r"\b50[0234]\b|service unavailable|bad gateway|connection reset|timed out|temporary failure", haystack):
        err_class = "PROVIDER_UNAVAILABLE"
        retryable = True
        cooldown_scope = "provider"
        cooldown_seconds = 60

    return {
        "error_class": err_class,
        "immediate_0tok": immediate_0tok,
        "retryable": bool(retryable and immediate_0tok),
        "cooldown_scope": cooldown_scope,
        "cooldown_seconds": cooldown_seconds,
        "retry_after_ms": retry_after_ms,
        "returncode": returncode,
    }


def resolve_lineage(model_key: str, catalog: CatalogModel | None, policy: RoutingPolicyConfig) -> str:
    prof = policy.models.get(model_key)
    if prof and prof.lineage:
        return prof.lineage
    fam = (catalog.family if catalog else "").lower()
    mid = model_key.split("/", 1)[1].lower() if "/" in model_key else model_key.lower()
    for target in (fam, mid):
        for prefix, lineage in FAMILY_PREFIX_LINEAGE:
            if target.startswith(prefix):
                return lineage
    return "unknown"


def resolve_is_lightweight(
    model_key: str,
    catalog: CatalogModel | None,
    policy: RoutingPolicyConfig,
    aa_entry: dict[str, Any] | None = None,
) -> bool:
    """Resolve whether a model is lightweight using explicit policy, AA cache, or name/tags."""
    prof = policy.models.get(model_key)
    if prof is not None and prof.lightweight is not None:
        return prof.lightweight
    if aa_entry is not None and isinstance(aa_entry.get("lightweight"), bool):
        return bool(aa_entry["lightweight"])
    mid = catalog.model_id if catalog else (model_key.split("/", 1)[1] if "/" in model_key else model_key)
    if _LIGHTWEIGHT_RE.search(mid):
        return True
    return bool(prof and "fast" in prof.tags)


def _canonical_variant(raw: str) -> str:
    cleaned = re.sub(r"[-_\s]+", "", raw.strip().lower())
    return VARIANT_SYNONYMS.get(cleaned, cleaned)


def normalize_variant(
    explicit_variant: str,
    effort: str | None,
    catalog: CatalogModel | None,
    strict_variant: bool = False,
) -> tuple[str | None, str]:
    """Resolve `#variant` / `effort` safely with clamp-down-only semantics."""
    has_api = bool(catalog and catalog.has_api_metadata)
    supported = list(catalog.variants) if catalog else []

    if explicit_variant:
        if not has_api:
            return explicit_variant, "unverified_passthrough"
        if not supported:
            if strict_variant:
                raise PolicyError(
                    f"Model '{catalog.model_key if catalog else ''}' has no selectable variants (requested '#{explicit_variant}').",
                    {"code": "invalid_variant", "requested_variant": explicit_variant, "supported_variants": []},
                )
            return None, "ignored_no_variants"
        low_req = explicit_variant.strip().lower()
        for sv in supported:
            if sv.lower() == low_req:
                return sv, "exact"
        canon = _canonical_variant(explicit_variant)
        target_rank = VARIANT_RANK.get(canon)
        if target_rank is not None:
            for sv in supported:
                if VARIANT_RANK.get(sv.lower()) == target_rank:
                    return sv, "exact_synonym"
            if not strict_variant:
                lower = [sv for sv in supported if VARIANT_RANK.get(sv.lower(), 99) <= target_rank]
                if lower:
                    best = max(lower, key=lambda v: VARIANT_RANK.get(v.lower(), -1))
                    return best, "clamped_down"
        if strict_variant:
            raise PolicyError(
                f"Unsupported variant '#{explicit_variant}' for '{catalog.model_key}'. Supported: {', '.join(supported)}",
                {"code": "invalid_variant", "requested_variant": explicit_variant, "supported_variants": supported},
            )
        return None, "omitted_below_min"

    eff = (effort or "").strip().lower()
    if not eff or eff == "auto":
        return None, "default"
    if not has_api:
        return None, "skipped_no_catalog"
    if not supported:
        return None, "ignored_no_variants"

    canon = _canonical_variant(eff)
    target_rank = VARIANT_RANK.get(canon)
    if target_rank is None:
        raise PolicyError(f"Invalid `effort` '{effort}'.", {"code": "invalid_args"})
    for sv in supported:
        if sv.lower() == canon:
            return sv, "exact"
    for sv in supported:
        if VARIANT_RANK.get(sv.lower()) == target_rank:
            return sv, "exact_synonym"
    lower = [sv for sv in supported if VARIANT_RANK.get(sv.lower(), 99) <= target_rank]
    if lower:
        best = max(lower, key=lambda v: VARIANT_RANK.get(v.lower(), -1))
        return best, "clamped_down"
    return None, "omitted_below_min"


def required_modalities_for_files(files: list[str]) -> set[str]:
    mods: set[str] = {"text"}
    for fpath in files:
        ext = os.path.splitext(fpath)[1].lower().lstrip(".")
        mod = EXTENSION_MODALITY.get(ext, "text")
        mods.add(mod)
    return mods


def estimate_required_tokens(prompt: str, files: list[str]) -> int:
    total = math.ceil(len(prompt.encode("utf-8")) / 3)
    for fpath in files:
        ext = os.path.splitext(fpath)[1].lower().lstrip(".")
        mod = EXTENSION_MODALITY.get(ext, "text")
        if mod == "image":
            total += 1200
        elif mod == "pdf":
            total += 16000
        elif mod == "video":
            total += 24000
        elif mod == "audio":
            total += 8000
        else:
            try:
                sz = os.path.getsize(fpath)
                total += min(200000, math.ceil(sz / 4))
            except OSError:
                total += 4000
    return total


def _matches_any_pattern(model_id: str, model_key: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatchcase(model_id, pat) or fnmatch.fnmatchcase(model_key, pat):
            return True
    return False


def _piecewise_quota_penalty(u: float) -> int:
    if u < 0.60:
        return 0
    if u < 0.90:
        return int(round(120 * (u - 0.60) / 0.30))
    if u < 1.00:
        return int(round(120 + 60 * (u - 0.90) / 0.10))
    return 180


def _is_discount_window_active(win: DiscountWindow, now_utc: datetime.datetime) -> bool:
    local_dt = now_utc.astimezone(ZoneInfo(win.tz))
    cur_min = local_dt.hour * 60 + local_dt.minute
    wd = local_dt.weekday()
    if win.start_minutes <= win.end_minutes:
        return (wd in win.days) and (win.start_minutes <= cur_min < win.end_minutes)
    prev_wd = (wd - 1) % 7
    return (
        (cur_min >= win.start_minutes and wd in win.days)
        or (cur_min < win.end_minutes and prev_wd in win.days)
    )


def _active_discount_window(
    model_id: str, model_key: str, prov: ProviderPolicy, now_utc: datetime.datetime
) -> tuple[int, str]:
    best_bonus = 0
    best_label = ""
    for win in prov.discount_windows:
        if not _matches_any_pattern(model_id, model_key, win.models):
            continue
        if _is_discount_window_active(win, now_utc):
            if win.bonus > best_bonus or (win.bonus == best_bonus and win.label and not best_label):
                best_bonus = win.bonus
                best_label = win.label
    return best_bonus, best_label


def _night_discount_bonus(model_id: str, model_key: str, prov: ProviderPolicy, now_utc: datetime.datetime) -> int:
    bonus, _ = _active_discount_window(model_id, model_key, prov, now_utc)
    return bonus


def active_provider_discounts(
    policy: RoutingPolicyConfig, now_utc: datetime.datetime | None = None
) -> dict[str, dict[str, Any]]:
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    out: dict[str, dict[str, Any]] = {}
    for pid, prov in policy.providers.items():
        if not prov.enabled or not prov.discount_windows:
            continue
        matched: list[dict[str, Any]] = []
        for win in prov.discount_windows:
            if _is_discount_window_active(win, now):
                matched.append(
                    {
                        "label": win.label
                        or f"{win.tz} {win.start_minutes // 60:02d}:{win.start_minutes % 60:02d}-{win.end_minutes // 60:02d}:{win.end_minutes % 60:02d}",
                        "bonus": win.bonus,
                        "tz": win.tz,
                        "models": list(win.models),
                    }
                )
        if matched:
            best = max(matched, key=lambda w: w["bonus"])
            out[pid] = {
                "active": True,
                "max_bonus": best["bonus"],
                "label": best["label"],
                "windows": matched,
            }
    return out


_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "review",
        re.compile(
            r"\b(review|audit|verify|critique|cross[- ]check|pr review|code review|inspect bug|security audit)\b|리뷰|검토|감사|교차\s*검증|취약점",
            re.IGNORECASE,
        ),
    ),
    (
        "terminal",
        re.compile(
            r"\b(bash|shell|cli|terminal|docker|kubectl|systemd|git\s+|grep|sed|awk|script|command|deploy|ci/cd|pipeline)\b|터미널|셸|쉘|명령어|스크립트|배포|커맨드",
            re.IGNORECASE,
        ),
    ),
    (
        "research",
        re.compile(
            r"\b(research|investigate|survey|compare|benchmark|documentation|find out|fact[- ]check|literature|sources|cite)\b|조사|리서치|비교\s*분석|문서\s*찾|팩트|사실\s*확인|레퍼런스|출처",
            re.IGNORECASE,
        ),
    ),
    (
        "planning",
        re.compile(
            r"\b(plan|roadmap|architecture|design doc|spec|rfc|strategy|milestone|proposal|breakdown)\b|기획|계획|설계|아키텍처|로드맵|전략|명세",
            re.IGNORECASE,
        ),
    ),
    (
        "reasoning",
        re.compile(
            r"\b(prove|proof|theorem|derive|math|algorithm|complexity|formal|logic|puzzle|optimize)\b|증명|수학|추론|알고리즘|논리|복잡도|최적화",
            re.IGNORECASE,
        ),
    ),
    (
        "creative",
        re.compile(
            r"\b(brainstorm|story|poem|creative|metaphor|tagline|slogan|fiction|ideate|novel)\b|창작|스토리|브레인스토밍|아이디어|은유|슬로건",
            re.IGNORECASE,
        ),
    ),
    (
        "writing",
        re.compile(
            r"\b(write|draft|report|essay|blog|email|readme|summary|summarize|translate|rewrite|copywriting|article)\b|작성|보고서|요약|번역|글쓰기|문서화|블로그|이메일|초안",
            re.IGNORECASE,
        ),
    ),
    (
        "fast",
        re.compile(
            r"\b(quick|quickly|briefly|short answer|tldr|tl;dr|one[- ]liner|fast)\b|간단히|빠르게|짧게|한\s*줄",
            re.IGNORECASE,
        ),
    ),
    (
        "coding",
        re.compile(
            r"\b(implement|refactor|fix|bug|function|class|module|test|unittest|pytest|typescript|python|rust|sql|api|endpoint|patch|code)\b|구현|리팩토링|수정|코드|함수|클래스|테스트|버그",
            re.IGNORECASE,
        ),
    ),
)

_STYLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "structured",
        re.compile(
            r"\b(table|markdown|bullet|checklist|step[- ]by[- ]step|structured|schema|json|yaml|matrix|report)\b|표로|체크리스트|구조화|두괄식|단계별|실무\s*보고서|항목별",
            re.IGNORECASE,
        ),
    ),
    (
        "concise",
        re.compile(
            r"\b(concise|brief|short|tldr|tl;dr|one[- ]line|terse|minimal|compact)\b|간결하게|짧게|핵심만|요점만|한\s*줄|간단하게",
            re.IGNORECASE,
        ),
    ),
    (
        "critical",
        re.compile(
            r"\b(critical|skeptical|devil.?s advocate|flaws|risks|edge cases|challenge|push back|honest)\b|비판적|(?<!장)단점|리스크|반론|허점|냉정하게|날카롭게",
            re.IGNORECASE,
        ),
    ),
    (
        "expressive",
        re.compile(
            r"\b(expressive|vivid|engaging|eloquent|narrative|storytelling|persuasive)\b|생생하게|풍부하게|서사|설득력|표현력",
            re.IGNORECASE,
        ),
    ),
    (
        "factual",
        re.compile(
            r"\b(factual|strictly verified|no speculation|cite|evidence|uncertain)\b|사실\s*기반|근거|추측\s*금지|객관적",
            re.IGNORECASE,
        ),
    ),
    (
        "creative",
        re.compile(
            r"\b(creative|imaginative|brainstorm|outside the box|inventive)\b|창의적|독창적|발상",
            re.IGNORECASE,
        ),
    ),
)


def strip_code_blocks(text: str) -> str:
    """Replace Markdown fenced code blocks with spaces so embedded snippets don't skew routing intent."""
    if not text:
        return ""
    return _FENCED_CODE_RE.sub(" ", text)


def detect_diversity_intent(prompt: str, group: str | None = None) -> str | None:
    """Detect whether a prompt or worker group explicitly benefits from multi-model output diversity."""
    cleaned = strip_code_blocks(prompt)
    if cleaned:
        m = _DIVERSITY_INTENT_RE.search(cleaned)
        if m:
            return m.group(0).strip().lower()[:40]
    if group:
        mg = _ENSEMBLE_GROUP_RE.search(group.strip())
        if mg:
            return f"group:{mg.group(1).lower()}"
    return None


def infer_role_and_style(
    prompt: str,
    req_modalities: set[str],
    agent_explicit: str | None,
    available_roles: Any,
    available_styles: Any,
) -> tuple[str | None, str | None]:
    """Deterministically infer best role and communication style from prompt and attachment signals."""
    cleaned_prompt = strip_code_blocks(prompt)
    inferred_role: str | None = None
    if len(req_modalities) > 1 and "multimodal" in available_roles:
        inferred_role = "multimodal"
    elif agent_explicit == "explore" and "fast" in available_roles:
        inferred_role = "fast"
    elif cleaned_prompt:
        best_hits = 0
        for rname, pat in _ROLE_PATTERNS:
            if rname not in available_roles:
                continue
            hits = len(pat.findall(cleaned_prompt))
            if hits > best_hits:
                best_hits = hits
                inferred_role = rname

    inferred_style: str | None = None
    if cleaned_prompt:
        best_hits = 0
        for sname, pat in _STYLE_PATTERNS:
            if sname not in available_styles:
                continue
            hits = len(pat.findall(cleaned_prompt))
            if hits > best_hits:
                best_hits = hits
                inferred_style = sname

    return inferred_role, inferred_style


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
        # Fail-closed for unlisted models when ZDR is requested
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

        # 1. Runtime cooldowns
        if self.cooldowns.get_model_block(cat.model_key):
            return None, "MODEL_COOLDOWN"
        if self.cooldowns.get_provider_block(cat.provider_id):
            return None, "PROVIDER_COOLDOWN"

        # 2. Deny takes strict precedence over allow; unlisted check
        if _matches_any_pattern(cat.model_id, cat.model_key, prov.deny_models):
            return None, "MODEL_DENIED"
        if not _matches_any_pattern(cat.model_id, cat.model_key, prov.allow_models):
            return None, "MODEL_NOT_ALLOWED"
        if prof is None and not prov.allow_unlisted_models:
            return None, "UNLISTED_BLOCKED"

        # 3. Billing gate
        if prov.billing_mode == "payg":
            if not (include_payg_candidates and allow_payg):
                return None, "PAYG_BLOCKED"

        # 4. ZDR gate
        eff_zdr = self._effective_zdr(cat.model_key, prov, policy)
        if zdr_only and not eff_zdr:
            return None, "ZDR_VIOLATION"

        # 5. Modality & context window (with CLI-fallback profile/AA enrichment)
        aa_entry = self._get_aa_entry(cat.model_key, policy)
        eff_modalities = self._effective_modalities(cat, prof, aa_entry)
        if not req_modalities.issubset(eff_modalities):
            return None, "MODALITY_MISMATCH"
        eff_ctx = self._effective_context_limit(cat, aa_entry)
        if eff_ctx > 0 and (req_tokens * 1000) > (eff_ctx * 800):
            return None, "CONTEXT_TOO_SMALL"

        # 6. Lineage exclusion & required tags
        lineage = resolve_lineage(cat.model_key, cat, policy)
        if excluded_lineages:
            if lineage == "unknown" or lineage in excluded_lineages:
                return None, "LINEAGE_EXCLUDED"
        tags = set(prof.tags) if prof else set()
        if role_pol and role_pol.require_tags and not set(role_pol.require_tags).issubset(tags):
            return None, "MISSING_REQUIRED_TAG"

        # 7. Concurrency & quota gate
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

        # Multi-criteria deterministic scoring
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
        # selection_strategy == "conditional": diversify only when divergent/verification output is needed
        if role_pol and role_pol.diversify_by_default:
            return True, f"role:{role_clean}"
        if style_clean in ("critical", "creative"):
            return True, f"style:{style_clean}"
        intent = detect_diversity_intent(prompt, group)
        if intent:
            return True, f"intent:{intent}"
        return False, "specialist_deterministic"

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
        cat_by_key = {c.model_key: c for c in catalog}

        needs_go_usage = any(
            p.enabled and p.billing_mode == "shared_quota" and p.quota_source == "opencode_go"
            for p in policy.providers.values()
        )
        go_usage = self.usage_adapter.get_go_usage(in_flight=in_flight) if needs_go_usage else None

        req_str = (requested_model or "").strip()
        role_clean = (role or "").strip().lower()
        style_clean = (style or "").strip().lower()

        # Check if requested_model is actually a role alias
        if req_str and req_str.lower() in policy.roles and not role_clean:
            role_clean = req_str.lower()
            req_str = ""

        # Check OPENCODE_MCP_DEFAULT_MODEL when neither model nor role given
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

        # ---- Branch A: Explicit model requested ----
        if not is_auto:
            base_req, explicit_var = (
                req_str.split("#", 1)[0].strip(),
                req_str.split("#", 1)[1].strip() if "#" in req_str else "",
            )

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

            matched_cat: CatalogModel | None = cat_by_key.get(base_req)
            if matched_cat is None and "/" not in base_req:
                bare_matches = [c for c in catalog if c.model_id == base_req]
                if bare_matches:
                    matched_cat = _pick_bare(bare_matches)

            if matched_cat is None:
                # Refresh catalog once before failing
                catalog, catalog_source = self.catalog_adapter.get_catalog(refresh=True, in_flight=in_flight)
                cat_by_key = {c.model_key: c for c in catalog}
                matched_cat = cat_by_key.get(base_req)
                if matched_cat is None and "/" not in base_req:
                    bare_matches = [c for c in catalog if c.model_id == base_req]
                    if bare_matches:
                        matched_cat = _pick_bare(bare_matches)

            if matched_cat is None:
                suggestions = [c.model_key for c in catalog if base_req.lower() in c.model_key.lower()][:8]
                if not suggestions:
                    suggestions = [c.model_key for c in catalog[:8]]
                raise PolicyError(
                    f"Unknown OpenCode model '{requested_model}'. Closest available models: {', '.join(suggestions)}",
                    {"code": "unknown_model", "requested_model": requested_model, "suggestions": suggestions},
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

            # Explicit PAYG Confirmation Gate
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

        # ---- Branch B: Automatic / Role-based selection ----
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

        all_candidates = candidates
        top_model = all_candidates[0]["catalog"].model_key

        total_after = max(1, int(cohort_total_before) + 1)
        min_ratio = policy.defaults.min_multi_agent_lightweight_ratio
        required_light = math.ceil(total_after * min_ratio) if total_after >= 2 else 0
        lightweight_fallback = False
        tier_fallback = False

        if force_lightweight is True or tier_clean == "lightweight":
            light_pool = [c for c in all_candidates if c["lightweight"]]
            if light_pool:
                pool = light_pool
                lightweight_quota_applied = force_lightweight is True
            else:
                pool = all_candidates
                lightweight_quota_applied = False
                lightweight_fallback = True
                if tier_clean == "lightweight":
                    tier_fallback = True
        elif tier_clean == "heavy":
            heavy_pool = [c for c in all_candidates if not c["lightweight"]]
            if heavy_pool:
                pool = heavy_pool
                lightweight_quota_applied = False
            else:
                pool = all_candidates
                lightweight_quota_applied = False
                tier_fallback = True
        else:
            need_lightweight = (
                False
                if force_lightweight is False
                else (total_after >= 2 and int(cohort_lightweight_before) < required_light)
            )
            if need_lightweight:
                light_pool = [c for c in all_candidates if c["lightweight"]]
                if light_pool:
                    pool = light_pool
                    lightweight_quota_applied = True
                else:
                    pool = all_candidates
                    lightweight_quota_applied = False
                    lightweight_fallback = True
            else:
                pool = all_candidates
                lightweight_quota_applied = False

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

        exp = policy.defaults.score_exponent
        div_weights = [max(0.0, float(c["total_score"])) for c in div_pool]
        if sum(div_weights) <= 0.0:
            div_weights = [1.0 for _ in div_pool]
        if exp != 1.0:
            div_weights = [w**exp if w > 0.0 else 0.0 for w in div_weights]
            if sum(div_weights) <= 0.0:
                div_weights = [1.0 for _ in div_pool]
        div_w_sum = sum(div_weights)
        div_probs = [w / div_w_sum for w in div_weights]
        diversity_probabilities = {
            c["catalog"].model_key: round(p, 4) for c, p in zip(div_pool, div_probs)
        }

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

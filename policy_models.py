"""Data models, validation constants, and structured errors for opencode-mcp v0.7.1 policy engine."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any

VALID_BILLING_MODES = ("flat", "shared_quota", "payg")
VALID_QUOTA_UNKNOWN_MODES = ("degrade", "block", "ignore")
VALID_AGENTS = ("build", "plan", "explore", "general")
VALID_EFFORTS = ("auto", "none", "low", "medium", "high", "xhigh", "max")
VALID_STYLES = ("auto", "structured", "concise", "expressive", "critical", "factual", "creative")
VALID_MODALITIES = ("text", "image", "pdf", "video", "audio")
VALID_SELECTION_STRATEGIES = ("conditional", "proportional", "deterministic")
VALID_DIVERSITY_SAMPLING_MODES = ("softmax", "power")
VALID_TIERS = ("auto", "heavy", "lightweight")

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
        "diversity_sampling_mode",
        "softmax_temperature",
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


class OpenCodeExecutionError(RuntimeError):
    """Base structured error shared across policy, worker, and server layers."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class PolicyError(OpenCodeExecutionError):
    """Structured error raised by policy parsing or routing."""


@dataclass(frozen=True)
class DiscountWindow:
    """Time-of-day and weekday discount bonus window for a provider."""

    tz: str
    start_minutes: int
    end_minutes: int
    bonus: int
    models: tuple[str, ...]
    days: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    label: str = ""


@dataclass(frozen=True)
class ProviderPolicy:
    """Declarative policy configuration for a single model provider."""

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
    """Declarative task/personality blend and constraints for a routing role."""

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
    """Declarative personality/task weighting override for an output style."""

    style_name: str
    personality_weights: dict[str, float] = field(default_factory=dict)
    task_weights: dict[str, float] = field(default_factory=dict)
    personality_blend: float = 0.55


@dataclass(frozen=True)
class ModelProfile:
    """Declarative capability and benchmark scores for an individual model."""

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
    """Timeout, concurrency, and retention limits for worker processes."""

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
    """Protected filesystem path and reserved-session access rules."""

    allow_reserved_inspect: bool = False
    protected_paths: tuple[str, ...] = MANDATORY_PROTECTED_PATHS


@dataclass(frozen=True)
class DefaultsPolicy:
    """Default routing, scoring, diversity sampling, and cohort controls."""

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
    diversity_sampling_mode: str = "softmax"
    softmax_temperature: float = 50.0
    score_exponent: float = 1.0
    min_multi_agent_lightweight_ratio: float = 0.50
    dedupe_same_model: bool = True
    diversity_min_score_ratio: float = 0.0
    ignore_remaining_quota: bool = False
    prefer_aa_cache: bool = False


@dataclass(frozen=True)
class RoutingPolicyConfig:
    """Validated immutable root configuration loaded from routing_policy.toml."""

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
    """Normalized entry from OpenCode's live model catalog or CLI listing."""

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
    """Point-in-time provider shared-quota snapshot."""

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

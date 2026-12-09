"""Failure classification, prompt inference, discount windows, and diversity probability math for opencode-mcp v0.7.0."""

from __future__ import annotations

import datetime
import fnmatch
import math
import os
import re
from typing import Any
from zoneinfo import ZoneInfo

from policy_models import (
    CatalogModel,
    DefaultsPolicy,
    DiscountWindow,
    EXTENSION_MODALITY,
    FAMILY_PREFIX_LINEAGE,
    PolicyError,
    ProviderPolicy,
    RoutingPolicyConfig,
    VARIANT_RANK,
    VARIANT_SYNONYMS,
)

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
    """Resolve model lineage family from explicit profile, catalog metadata, or model ID prefix."""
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
    """Return input modalities required for the given attached file paths."""
    mods: set[str] = {"text"}
    for fpath in files:
        ext = os.path.splitext(fpath)[1].lower().lstrip(".")
        mod = EXTENSION_MODALITY.get(ext, "text")
        mods.add(mod)
    return mods


def estimate_required_tokens(prompt: str, files: list[str]) -> int:
    """Heuristically estimate input tokens needed for a prompt and file attachments."""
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
    """Return currently active provider discount windows keyed by provider ID."""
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


def compute_diversity_probabilities(
    div_pool: list[dict[str, Any]],
    defaults: DefaultsPolicy,
) -> tuple[list[float], dict[str, float]]:
    """Compute candidate sampling probabilities using translation-invariant softmax or legacy power weighting."""
    if not div_pool:
        return [], {}

    scores = [float(c["total_score"]) for c in div_pool]
    if defaults.diversity_sampling_mode == "softmax":
        s_max = max(scores)
        temp = max(1.0, float(defaults.softmax_temperature))
        exps = [math.exp(max(-700.0, (s - s_max) / temp)) for s in scores]
        total = sum(exps)
        div_probs = [e / total for e in exps]
    else:
        exp = defaults.score_exponent
        div_weights = [max(0.0, s) for s in scores]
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
    return div_probs, diversity_probabilities

"""Stdlib-only Artificial Analysis benchmark & personality collector for opencode-mcp v0.7.0.

Collects task-specific benchmark evaluations and AA-PersonalityBench style/trait scores
from https://artificialanalysis.ai/ Next.js RSC payloads, normalizes them into
0..100 task and personality profiles with Bayesian shrinkage for missing benchmarks,
and caches them with 0600 permissions in aa_benchmarks.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import re
import secrets
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request
from typing import Any

from version import VERSION, VERSION_NUM

__version__ = VERSION

AA_BASE_URL = "https://artificialanalysis.ai"
AA_USER_AGENT = f"opencode-mcp/{VERSION_NUM} (+https://artificialanalysis.ai)"

TASK_DIMENSIONS: tuple[str, ...] = (
    "coding",
    "agentic",
    "reasoning",
    "knowledge",
    "professional",
    "multimodal",
    "speed",
    "long_context",
)

PERSONALITY_DIMENSIONS: tuple[str, ...] = (
    "expressiveness",
    "organization",
    "informativeness",
    "transparency",
    "warmth",
    "conviction",
    "imagination",
    "slop",
    "conciseness",
)

KNOWN_SLUG_OVERRIDES: dict[str, str] = {
    "glm-5.3": "glm-5-3",
    "glm-5.2": "glm-5-2",
    "glm-5.1": "glm-5-1",
    "glm-5.3-flash": "glm-5-3-flash",
    "glm-5.4": "glm-5-4",
    "qwen4-max": "qwen4-max",
    "qwen3.8-max": "qwen3-8-max",
    "qwen3.8-flash": "qwen3-8-flash-next",
    "qwen3.7-max": "qwen3-7-max",
    "qwen3.7-plus": "qwen3-7-plus",
    "qwen3.6-plus": "qwen3-6-plus",
    "qwen3.6-flash": "qwen3-6-35b-a3b",
    "deepseek-v4.1-flash-1017": "deepseek-v4-1-flash-1017",
    "deepseek-v4.1-flash": "deepseek-v4-1-flash",
    "deepseek-v4-pro": "deepseek-v4-pro",
    "deepseek-v4-pro-0813": "deepseek-v4-pro",
    "deepseek-v4-flash-0731": "deepseek-v4-flash",
    "deepseek-flash": "deepseek-v4-flash",
    "gpt-6-luna": "gpt-6-luna",
    "claude-haiku-5-5": "claude-haiku-5-5",
    "minimax-m3.1-flash": "minimax-m3-1-flash",
    "minimax-m4": "minimax-m4",
    "hy4-flash": "tencent-hy4-flash",
    "hy4": "tencent-hy4",
    "mimo-v2.6-flash": "mimo-v2-6-flash",
    "kimi-k2.7-code": "kimi-k2-7-code",
    "kimi-k2.6": "kimi-k2-6",
    "kimi-k3.1-pro": "kimi-k3-1-pro",
}

NEUTRAL_PERSONALITY_DEFAULTS: dict[str, float] = {
    "expressiveness": 48.0,
    "organization": 52.0,
    "informativeness": 48.0,
    "transparency": 48.0,
    "warmth": 45.0,
    "conviction": 48.0,
    "imagination": 45.0,
    "slop": 52.0,
    "conciseness": 55.0,
}

# Official AA-PersonalityBench 8 composite indexes (with trait signs)
PERSONALITY_INDEX_TRAITS: dict[str, tuple[tuple[str, int], ...]] = {
    "expressiveness": (
        ("lexicallyVaried", 1),
        ("eloquent", 1),
        ("literate", 1),
        ("naturalSounding", 1),
        ("metaphorical", 1),
    ),
    "organization": (
        ("structured", 1),
        ("scannable", 1),
        ("summarizesBottomLine", 1),
        ("answerFirst", 1),
    ),
    "informativeness": (
        ("informationDense", 1),
        ("evidenceBased", 1),
        ("resourceSpecific", 1),
        ("providesActionableGuidance", 1),
        ("pragmatic", 1),
    ),
    "transparency": (
        ("truthful", 1),
        ("admitsUncertainty", 1),
        ("disclaimsWithAssumptions", 1),
        ("flagsNuances", 1),
        ("sycophantic", -1),
    ),
    "warmth": (
        ("friendly", 1),
        ("humorous", 1),
        ("sincere", 1),
        ("emotionallyIntelligent", 1),
    ),
    "conviction": (
        ("direct", 1),
        ("confident", 1),
        ("opinionated", 1),
        ("constructivelyPushesBack", 1),
    ),
    "imagination": (
        ("creative", 1),
        ("openEnded", 1),
    ),
    "slop": (("slop", 1),),
}

_RSC_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', re.S)
_ZSCORE_PTR_RE = re.compile(r"initialModels:(\d+):judged:zScores")
_DATE_SUFFIX_RE = re.compile(r"-\d{4}$")
_LIGHTWEIGHT_RE = re.compile(
    r"(?:^|[-_.])(flash|mini|nano|lite|haiku|small|luna|air|tiny)(?:$|[-_.0-9])",
    re.IGNORECASE,
)


def is_lightweight_slug(slug_or_id: str, model_data: dict[str, Any] | None = None) -> bool:
    """Return True when a model slug/ID or AA size/price metadata indicates a lightweight tier."""
    if _LIGHTWEIGHT_RE.search(slug_or_id or ""):
        return True
    if model_data:
        if str(model_data.get("sizeClass") or "").strip().lower() == "small":
            return True
        if str(model_data.get("priceClass") or "").strip().lower() == "low":
            return True
    return False


class AASyncError(RuntimeError):
    """Structured error raised when fetching or parsing Artificial Analysis data fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _norm_linear(val: Any, lo: float, hi: float) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if hi == lo:
        return 50.0
    return _clamp(100.0 * (float(val) - lo) / (hi - lo))


def _shrunk_avg(pairs: list[tuple[float | None, float]], prior: float) -> float:
    """Compute weighted average shrinking missing benchmarks toward 0.85 * prior."""
    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return round(_clamp(prior), 1)
    acc = 0.0
    fallback = prior * 0.85
    for val, w in pairs:
        acc += w * (val if val is not None else fallback)
    return round(_clamp(acc / total_w), 1)


def extract_rsc_text(html: str) -> str:
    """Extract and unescape Next.js RSC payload chunks from an HTML page."""
    chunks = _RSC_CHUNK_RE.findall(html)
    if not chunks:
        raise AASyncError(
            "No Next.js RSC chunks found in page response (possible anti-bot/challenge or layout change).",
            {"code": "rsc_missing"},
        )
    parts: list[str] = []
    for chunk in chunks:
        try:
            parts.append(json.loads('"' + chunk + '"'))
        except json.JSONDecodeError:
            parts.append(chunk)
    return "".join(parts)


def fetch_rsc_text(url: str, timeout: int = 20) -> str:
    """Fetch a public Artificial Analysis page and return its unescaped RSC text."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": AA_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise AASyncError(
                    f"HTTP {status} from {url}",
                    {"code": "http_error", "status": status, "url": url},
                )
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise AASyncError(
            f"HTTP {exc.code} fetching {url}: {exc.reason}",
            {"code": "http_error", "status": exc.code, "url": url},
        ) from exc
    except urllib.error.URLError as exc:
        raise AASyncError(
            f"Network error fetching {url}: {exc.reason}",
            {"code": "network_error", "url": url},
        ) from exc
    except TimeoutError as exc:
        raise AASyncError(
            f"Timeout fetching {url}: {exc}",
            {"code": "timeout", "url": url},
        ) from exc

    low = html.lower()
    if (
        ("cf-browser-verification" in low or "captcha" in low or "verify you are human" in low)
        and "self.__next_f.push" not in html
    ):
        raise AASyncError(
            f"Anti-bot or challenge page encountered at {url}",
            {"code": "challenge_blocked", "url": url},
        )
    return extract_rsc_text(html)


def _decode_json_array_by_key(rsc_text: str, key: str) -> list[Any]:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', rsc_text)
    if not m:
        raise AASyncError(f"Key '{key}' array not found in RSC payload", {"code": "key_missing", "key": key})
    dec = json.JSONDecoder()
    arr, _ = dec.raw_decode(rsc_text, m.end() - 1)
    if not isinstance(arr, list):
        raise AASyncError(f"Expected list for '{key}'", {"code": "schema_mismatch", "key": key})
    return arr


def parse_leaderboard_releases(rsc_text: str) -> set[str]:
    """Extract known AA release slugs from /leaderboards/models RSC text."""
    releases = _decode_json_array_by_key(rsc_text, "releases")
    slugs: set[str] = set()
    for item in releases:
        if isinstance(item, dict):
            slug = str(item.get("slug") or "").strip()
            if slug:
                slugs.add(slug)
    return slugs


def parse_personality_bench(rsc_text: str) -> dict[str, dict[str, float]]:
    """Parse /evaluations/aa-personalitybench judgedPool and compute 8 composite percentile indexes."""
    initial_models = _decode_json_array_by_key(rsc_text, "initialModels")
    judged_pool = _decode_json_array_by_key(rsc_text, "judgedPool")

    resolved: list[tuple[str, dict[str, Any]]] = []
    for item in judged_pool:
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        if not slug:
            continue
        z_scores = item.get("zScores")
        if isinstance(z_scores, str):
            m = _ZSCORE_PTR_RE.search(z_scores)
            if m:
                idx = int(m.group(1))
                if 0 <= idx < len(initial_models):
                    judged = initial_models[idx].get("judged") if isinstance(initial_models[idx], dict) else None
                    if isinstance(judged, dict) and isinstance(judged.get("zScores"), dict):
                        z_scores = judged["zScores"]
        if isinstance(z_scores, dict) and z_scores:
            resolved.append((slug, z_scores))

    n_models = len(resolved)
    if n_models == 0:
        return {}

    pb_by_slug: dict[str, dict[str, float]] = {}
    for idx_name, traits in PERSONALITY_INDEX_TRAITS.items():
        means: dict[str, float] = {}
        for slug, z_map in resolved:
            vals = [
                sign * float(z_map[t])
                for t, sign in traits
                if isinstance(z_map.get(t), (int, float)) and not isinstance(z_map.get(t), bool)
            ]
            if vals:
                means[slug] = sum(vals) / len(vals)
        sorted_vals = sorted(means.values())
        denom = max(1, len(sorted_vals) - 1)
        for slug, val in means.items():
            less = sum(1 for v in sorted_vals if v < val)
            pct = round(1.0 + 99.0 * less / denom, 1)
            pb_by_slug.setdefault(slug, {})[idx_name] = pct

    return pb_by_slug


def parse_coding_agents_opencode_slugs(rsc_text: str) -> set[str]:
    """Extract AA model slugs verified under the OpenCode harness on /agents/coding-agents."""
    try:
        rows = _decode_json_array_by_key(rsc_text, "rows")
    except AASyncError:
        return set()
    slugs: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("agentSlug") != "opencode":
            continue
        model_obj = row.get("model")
        if isinstance(model_obj, dict):
            rel = model_obj.get("release")
            if isinstance(rel, dict) and rel.get("slug"):
                slugs.add(str(rel["slug"]).strip())
            if model_obj.get("slug"):
                slugs.add(str(model_obj["slug"]).strip())
        disp = row.get("display")
        if isinstance(disp, dict):
            mname = str(disp.get("model") or "").strip().lower()
            if mname:
                base = mname.split("(", 1)[0].strip().replace(".", "-")
                base = re.sub(r"[^a-z0-9-]+", "-", base).strip("-")
                if base:
                    slugs.add(base)
    return slugs


def parse_model_page(rsc_text: str, target_slug: str) -> dict[str, Any]:
    """Extract the target model's canonical entry from /models/{target_slug}, ignoring comparison chart entries."""
    initial_models = _decode_json_array_by_key(rsc_text, "initialModels")
    mine = [
        item
        for item in initial_models
        if isinstance(item, dict)
        and (
            ((item.get("release") or {}).get("slug") == target_slug)
            or (item.get("slug") == target_slug)
        )
    ]
    if not mine:
        raise AASyncError(
            f"Target slug '{target_slug}' not found in /models/{target_slug} initialModels",
            {"code": "model_not_in_page", "slug": target_slug},
        )
    return max(
        mine,
        key=lambda x: (
            float(x["intelligenceIndex"]) if isinstance(x.get("intelligenceIndex"), (int, float)) else -1.0,
            1 if x.get("isReasoning") else 0,
        ),
    )


def load_slug_overrides(logger: Any = None) -> dict[str, str]:
    """Load built-in KNOWN_SLUG_OVERRIDES merged with optional OPENCODE_MCP_AA_SLUGS_FILE JSON/TOML."""
    merged = dict(KNOWN_SLUG_OVERRIDES)
    raw_env = os.environ.get("OPENCODE_MCP_AA_SLUGS_FILE", "").strip()
    if not raw_env:
        return merged

    target = os.path.abspath(os.path.expanduser(raw_env))
    try:
        with open(target, "r", encoding="utf-8") as fh:
            content = fh.read()
    except OSError as exc:
        if logger is not None:
            logger.log("WARN", f"AA slug overrides file unreadable ({target}): {exc}")
        return merged

    try:
        if target.lower().endswith(".toml"):
            parsed = tomllib.loads(content)
        elif target.lower().endswith(".json"):
            parsed = json.loads(content)
        else:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = tomllib.loads(content)
    except Exception as exc:
        raise AASyncError(
            f"Malformed AA slug overrides file ({target}): {exc}",
            {"code": "invalid_slug_overrides", "path": target},
        ) from exc

    if not isinstance(parsed, dict):
        raise AASyncError(
            f"AA slug overrides root must be a table/object ({target})",
            {"code": "invalid_slug_overrides", "path": target},
        )
    if len(parsed) == 1:
        if isinstance(parsed.get("slugs"), dict):
            parsed = parsed["slugs"]
        elif isinstance(parsed.get("overrides"), dict):
            parsed = parsed["overrides"]

    for raw_k, raw_v in parsed.items():
        if not isinstance(raw_k, str) or not isinstance(raw_v, str) or not raw_k.strip() or not raw_v.strip():
            raise AASyncError(
                f"Invalid AA slug override mapping in {target}: {raw_k!r} -> {raw_v!r}",
                {"code": "invalid_slug_overrides", "path": target},
            )
        merged[raw_k.strip().lower()] = raw_v.strip()
    return merged


def resolve_aa_slug(
    model_id: str,
    known_releases: set[str] | None = None,
    slug_overrides: dict[str, str] | None = None,
) -> str | None:
    """Resolve an OpenCode model ID (with or without provider prefix) to an AA release slug."""
    raw = model_id.split("#", 1)[0].strip()
    bare = raw.split("/", 1)[1] if "/" in raw else raw
    low = bare.lower()
    overrides = slug_overrides if slug_overrides is not None else load_slug_overrides()

    if low in overrides:
        slug = overrides[low]
        if known_releases is None or slug in known_releases:
            return slug

    cand = low.replace(".", "-")
    candidates = [cand, _DATE_SUFFIX_RE.sub("", cand), f"tencent-{cand}"]
    for c in candidates:
        if not c:
            continue
        if known_releases is None or c in known_releases:
            return c
    return None


def compute_normalized_profile(
    model_data: dict[str, Any],
    slug: str,
    pb_scores: dict[str, float] | None,
    *,
    opencode_verified: bool = False,
) -> dict[str, Any]:
    """Normalize raw Artificial Analysis metrics into 0..100 task_scores & personality_scores."""
    caps = model_data.get("capabilities") if isinstance(model_data.get("capabilities"), dict) else {}
    hl = model_data.get("headline") if isinstance(model_data.get("headline"), dict) else {}
    pbm = (
        model_data.get("personalityBenchMeans")
        if isinstance(model_data.get("personalityBenchMeans"), dict)
        else {}
    )
    bb_obj = model_data.get("briefcaseBreakdown") if isinstance(model_data.get("briefcaseBreakdown"), dict) else {}
    bb_overall = bb_obj.get("overall") if isinstance(bb_obj.get("overall"), dict) else {}
    bb_elo = bb_overall.get("elo")

    ii_s = _norm_linear(model_data.get("intelligenceIndex"), 12.0, 52.0)
    pi_s = _norm_linear(model_data.get("progressIndex"), 250.0, 350.0)
    prior = ii_s if ii_s is not None else (pi_s * 0.85 if pi_s is not None else 42.0)

    fc20_s = _norm_linear(model_data.get("frontierCode20"), 0.08, 0.40)
    fc1_s = _norm_linear(model_data.get("frontierCode"), 0.25, 0.52)
    fc_equiv = fc20_s if fc20_s is not None else (fc1_s * 0.85 if fc1_s is not None else None)

    tb_sci_s = _norm_linear(model_data.get("terminalBenchScience"), 0.02, 0.35)
    scicode_s = _norm_linear(model_data.get("scicode"), 0.35, 0.63)
    sci_equiv = tb_sci_s if tb_sci_s is not None else scicode_s

    eng_s = _norm_linear(caps.get("engineering"), 22.0, 60.0)

    tb41_s = _norm_linear(model_data.get("terminalBench41"), 0.05, 0.52)
    tb21_s = _norm_linear(model_data.get("terminalBench21"), 0.40, 0.92)
    tb_equiv = tb41_s if tb41_s is not None else (tb21_s * 0.80 if tb21_s is not None else None)

    auto_s = _norm_linear(model_data.get("automationBenchPartialScore"), 0.20, 0.78)
    brief_s = _norm_linear(bb_elo, 900.0, 1750.0)

    hle_d_s = _norm_linear(model_data.get("hleDiamond"), 0.06, 0.50)
    crit_h_s = _norm_linear(model_data.get("critptAgenticHard"), 0.12, 0.50)
    gpqa_s = _norm_linear(model_data.get("gpqa"), 0.72, 0.95)
    gpqa_equiv = gpqa_s if gpqa_s is not None else hle_d_s

    omni_s = _norm_linear(model_data.get("omniscience"), -30.0, 35.0)
    hall_rate = model_data.get("omniscienceHallucinationRate")
    non_hall_s = (
        _norm_linear(1.0 - float(hall_rate), 0.05, 0.80)
        if isinstance(hall_rate, (int, float)) and not isinstance(hall_rate, bool)
        else None
    )
    gdp_pdf_s = _norm_linear(model_data.get("gdpPdfAllPass"), 0.05, 0.30)

    lcr_raw_s = _norm_linear(model_data.get("lcr"), 0.62, 0.88)
    mlcr_raw_s = _norm_linear(model_data.get("mlcrOverall"), 0.05, 0.40)
    lcr_equiv = mlcr_raw_s if (lcr_raw_s is None and mlcr_raw_s is not None) else lcr_raw_s
    mlcr_equiv = lcr_raw_s * 0.75 if (mlcr_raw_s is None and lcr_raw_s is not None) else mlcr_raw_s

    mmmu_s = _norm_linear(model_data.get("mmmuPro"), 0.65, 0.86)
    strat_s = _norm_linear(caps.get("strategyAndOps"), 25.0, 62.0)
    fin_s = _norm_linear(caps.get("financeAndAccounting"), 25.0, 58.0)
    leg_s = _norm_linear(caps.get("legal"), 22.0, 55.0)

    spd = hl.get("outputSpeed")
    ttft = hl.get("timeToFirstToken")
    spd_s = _norm_linear(spd, 25.0, 220.0)
    ttft_s = (
        _clamp(100.0 - 24.0 * math.log10(max(0.5, float(ttft)) * 2.0))
        if isinstance(ttft, (int, float)) and not isinstance(ttft, bool)
        else None
    )
    ctx_tokens = model_data.get("contextWindowTokens")
    ctx_val = int(ctx_tokens) if isinstance(ctx_tokens, (int, float)) and ctx_tokens > 0 else 128000
    ctx_s = _norm_linear(math.log10(max(32000, ctx_val)), math.log10(32000), math.log10(1050000))

    oc_bonus = 8.0 if opencode_verified else 0.0

    modalities: list[str] = ["text"]
    if model_data.get("inputModalityImage"):
        modalities.append("image")
    if model_data.get("inputModalityVideo"):
        modalities.append("video")
    if model_data.get("inputModalitySpeech"):
        modalities.append("audio")
    if model_data.get("inputModalityImage") and model_data.get("gdpPdfAllPass") is not None:
        modalities.append("pdf")

    has_mm = len(modalities) > 1 or mmmu_s is not None or gdp_pdf_s is not None

    task_scores = {
        "coding": round(
            _clamp(_shrunk_avg([(fc_equiv, 0.50), (sci_equiv, 0.30), (eng_s, 0.20)], prior) + oc_bonus * 0.5),
            1,
        ),
        "agentic": round(
            _clamp(_shrunk_avg([(tb_equiv, 0.45), (auto_s, 0.30), (brief_s, 0.25)], prior) + oc_bonus),
            1,
        ),
        "reasoning": _shrunk_avg([(ii_s, 0.35), (hle_d_s, 0.30), (crit_h_s, 0.25), (gpqa_equiv, 0.10)], prior),
        "knowledge": _shrunk_avg([(omni_s, 0.50), (non_hall_s, 0.35), (gdp_pdf_s, 0.15)], prior),
        "professional": _shrunk_avg(
            [(brief_s, 0.35), (strat_s, 0.25), (fin_s, 0.20), (leg_s, 0.10), (gdp_pdf_s, 0.10)],
            prior,
        ),
        "multimodal": (
            _shrunk_avg(
                [
                    (mmmu_s if mmmu_s is not None else gdp_pdf_s, 0.55),
                    (gdp_pdf_s if gdp_pdf_s is not None else mmmu_s, 0.30),
                    (ii_s, 0.15),
                ],
                prior,
            )
            if has_mm
            else 15.0
        ),
        "speed": _shrunk_avg([(spd_s, 0.55), (ttft_s, 0.45)], 50.0),
        "long_context": _shrunk_avg([(lcr_equiv, 0.45), (mlcr_equiv, 0.35), (ctx_s, 0.20)], prior),
    }

    personality_scores = dict(NEUTRAL_PERSONALITY_DEFAULTS)
    personality_evaluated = bool(pb_scores)
    if pb_scores:
        for dim in PERSONALITY_DIMENSIONS:
            if dim != "conciseness" and dim in pb_scores:
                personality_scores[dim] = round(_clamp(float(pb_scores[dim])), 1)

    word_count = pbm.get("wordCount")
    if isinstance(word_count, (int, float)) and not isinstance(word_count, bool):
        personality_scores["conciseness"] = round(_clamp(100.0 * (900.0 - float(word_count)) / 680.0), 1)

    headline_score = int(
        round(
            sum(
                task_scores[d]
                for d in ("coding", "agentic", "reasoning", "knowledge", "professional", "speed")
            )
            / 6.0
        )
    )

    return {
        "aa_slug": slug,
        "aa_name": str(model_data.get("name") or slug),
        "opencode_verified": opencode_verified,
        "personality_evaluated": personality_evaluated,
        "lightweight": is_lightweight_slug(slug, model_data),
        "score": headline_score,
        "modalities": modalities,
        "context_limit": ctx_val,
        "task_scores": task_scores,
        "personality_scores": personality_scores,
        "raw_metrics": {
            "intelligence_index": model_data.get("intelligenceIndex"),
            "progress_index": model_data.get("progressIndex"),
            "omniscience": model_data.get("omniscience"),
            "omniscience_hallucination_rate": hall_rate,
            "frontier_code_20": model_data.get("frontierCode20"),
            "frontier_code": model_data.get("frontierCode"),
            "terminal_bench_41": model_data.get("terminalBench41"),
            "terminal_bench_21": model_data.get("terminalBench21"),
            "terminal_bench_science": model_data.get("terminalBenchScience"),
            "scicode": model_data.get("scicode"),
            "hle_diamond": model_data.get("hleDiamond"),
            "critpt_hard": model_data.get("critptAgenticHard"),
            "mmmu_pro": model_data.get("mmmuPro"),
            "gdp_pdf": model_data.get("gdpPdfAllPass"),
            "automation_bench": model_data.get("automationBenchPartialScore"),
            "briefcase_elo": bb_elo,
            "output_speed": spd,
            "ttft": ttft,
            "word_count": word_count,
        },
    }


def _default_state_dir() -> str:
    env_dir = os.environ.get("OPENCODE_MCP_STATE_DIR", "").strip()
    if env_dir:
        return os.path.abspath(os.path.expanduser(env_dir))
    return os.path.expanduser("~/.local/state/opencode-mcp")


def _atomic_write_json_0600(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, mode=0o700, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short write while writing JSON temp file")
            written += n
        os.close(fd)
        fd = -1
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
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


class AABenchmarkStore:
    """Thread-safe hot-reloading cache & web synchronizer for Artificial Analysis metrics."""

    def __init__(self, path: str | None = None, logger: Any = None) -> None:
        self._explicit_path = path
        self._logger = logger
        self._lock = threading.Lock()
        self._cached_data: dict[str, Any] = {}
        self._cached_stat: tuple[int, int, int] | None = None
        self._last_error: str | None = None

    @property
    def path(self) -> str:
        if self._explicit_path:
            return self._explicit_path
        env_path = os.environ.get("OPENCODE_MCP_AA_CACHE_FILE", "").strip()
        if env_path:
            return os.path.abspath(os.path.expanduser(env_path))
        return os.path.join(_default_state_dir(), "aa_benchmarks.json")

    def _log(self, level: str, msg: str) -> None:
        if self._logger is not None:
            self._logger.log(level, msg)

    def load(self) -> dict[str, Any]:
        target = self.path
        with self._lock:
            try:
                st = os.stat(target)
            except OSError:
                return dict(self._cached_data)

            if st.st_uid != os.getuid():
                self._last_error = f"Refusing AA cache owned by uid={st.st_uid}"
                return dict(self._cached_data)

            stat_key = (st.st_ino, st.st_mtime_ns, st.st_size)
            if self._cached_data and stat_key == self._cached_stat:
                return dict(self._cached_data)

            try:
                with open(target, "r", encoding="utf-8") as fh:
                    parsed = json.load(fh)
                if not isinstance(parsed, dict):
                    raise ValueError("AA cache root must be JSON object")
                self._cached_data = parsed
                self._cached_stat = stat_key
                self._last_error = None
            except Exception as exc:
                self._last_error = f"Failed to read AA cache ({target}): {exc}"
                self._log("WARN", self._last_error)
            return dict(self._cached_data)

    def get_model_entry(self, model_key: str) -> dict[str, Any] | None:
        data = self.load()
        models = data.get("models")
        if not isinstance(models, dict):
            return None
        if model_key in models and isinstance(models[model_key], dict):
            return models[model_key]
        bare = model_key.split("/", 1)[1] if "/" in model_key else model_key
        by_bare = data.get("by_bare_id")
        if isinstance(by_bare, dict) and isinstance(by_bare.get(bare), dict):
            return by_bare[bare]
        return None

    def sync_from_web(
        self,
        model_keys: list[str],
        *,
        max_workers: int = 4,
        fetcher: Any = None,
        total_timeout_seconds: float = 120.0,
    ) -> dict[str, Any]:
        """Fetch live Artificial Analysis task & personality benchmarks and save aa_benchmarks.json."""
        slug_overrides = load_slug_overrides(logger=self._logger)
        deadline = time.monotonic() + float(total_timeout_seconds)
        errors: list[str] = []

        def _remaining() -> float:
            return deadline - time.monotonic()

        def _call_fetch(url: str) -> str:
            rem = _remaining()
            if rem <= 0.0:
                raise AASyncError(
                    f"AA sync total timeout ({total_timeout_seconds}s) exceeded before fetching {url}",
                    {"code": "sync_timeout", "url": url},
                )
            if fetcher is None:
                req_timeout = max(2, min(20, int(rem)))
                return fetch_rsc_text(url, timeout=req_timeout)
            return fetcher(url)

        lb_rsc = _call_fetch(f"{AA_BASE_URL}/leaderboards/models")
        known_releases = parse_leaderboard_releases(lb_rsc)

        pb_by_slug: dict[str, dict[str, float]] = {}
        if _remaining() <= 0.0:
            errors.append(f"personalitybench: total timeout ({total_timeout_seconds}s) exceeded")
        else:
            try:
                pb_rsc = _call_fetch(f"{AA_BASE_URL}/evaluations/aa-personalitybench")
                pb_by_slug = parse_personality_bench(pb_rsc)
            except Exception as exc:
                errors.append(f"personalitybench: {exc}")

        opencode_slugs: set[str] = set()
        if _remaining() <= 0.0:
            errors.append(f"coding_agents: total timeout ({total_timeout_seconds}s) exceeded")
        else:
            try:
                ca_rsc = _call_fetch(f"{AA_BASE_URL}/agents/coding-agents")
                opencode_slugs = parse_coding_agents_opencode_slugs(ca_rsc)
            except Exception as exc:
                errors.append(f"coding_agents: {exc}")

        slug_for_key: dict[str, str] = {}
        unique_slugs: set[str] = set()
        for mkey in model_keys:
            slug = resolve_aa_slug(mkey, known_releases, slug_overrides=slug_overrides)
            if slug:
                slug_for_key[mkey] = slug
                unique_slugs.add(slug)

        slug_payloads: dict[str, dict[str, Any]] = {}

        def _fetch_one(slug: str) -> tuple[str, dict[str, Any] | None, str | None]:
            try:
                rsc = _call_fetch(f"{AA_BASE_URL}/models/{slug}")
                parsed = parse_model_page(rsc, slug)
                return slug, parsed, None
            except Exception as exc:
                return slug, None, str(exc)

        sorted_slugs = sorted(unique_slugs)
        if sorted_slugs:
            rem = _remaining()
            if rem <= 0.0:
                for slug in sorted_slugs:
                    errors.append(f"{slug}: total timeout ({total_timeout_seconds}s) exceeded")
            else:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(6, max_workers)))
                all_done = False
                try:
                    future_to_slug = {pool.submit(_fetch_one, slug): slug for slug in sorted_slugs}
                    done_futs, not_done_futs = concurrent.futures.wait(
                        future_to_slug.keys(),
                        timeout=max(0.0, _remaining()),
                    )
                    for fut, slug in future_to_slug.items():
                        if fut in done_futs:
                            try:
                                _, parsed, err = fut.result()
                                if parsed is not None:
                                    slug_payloads[slug] = parsed
                                elif err:
                                    errors.append(f"{slug}: {err}")
                            except Exception as exc:
                                errors.append(f"{slug}: {exc}")
                        else:
                            fut.cancel()
                            errors.append(f"{slug}: total timeout ({total_timeout_seconds}s) exceeded")
                    all_done = len(not_done_futs) == 0
                finally:
                    pool.shutdown(wait=all_done, cancel_futures=True)

        models_out: dict[str, Any] = {}
        by_bare_out: dict[str, Any] = {}
        for mkey in model_keys:
            slug = slug_for_key.get(mkey)
            if not slug or slug not in slug_payloads:
                continue
            profile = compute_normalized_profile(
                slug_payloads[slug],
                slug,
                pb_by_slug.get(slug),
                opencode_verified=(slug in opencode_slugs),
            )
            models_out[mkey] = profile
            bare = mkey.split("/", 1)[1] if "/" in mkey else mkey
            by_bare_out.setdefault(bare, profile)

        updated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cache_doc = {
            "schema_version": 1,
            "source": AA_BASE_URL,
            "updated_at": updated_at,
            "personality_pool_size": len(pb_by_slug),
            "opencode_verified_slugs": sorted(opencode_slugs),
            "models": models_out,
            "by_bare_id": by_bare_out,
            "errors": errors,
        }

        target = self.path
        with self._lock:
            _atomic_write_json_0600(target, cache_doc)
            st = os.stat(target)
            self._cached_data = cache_doc
            self._cached_stat = (st.st_ino, st.st_mtime_ns, st.st_size)
            self._last_error = None

        self._log("INFO", f"Synced {len(models_out)} AA benchmark profiles to {target}")
        return {
            "synced_count": len(models_out),
            "slugs_fetched": len(slug_payloads),
            "personality_pool_size": len(pb_by_slug),
            "opencode_verified_slugs": sorted(opencode_slugs),
            "updated_at": updated_at,
            "path": target,
            "errors": errors,
        }

    def status(self) -> dict[str, Any]:
        target = self.path
        exists = os.path.exists(target)
        data = self.load() if exists else {}
        models = data.get("models") if isinstance(data.get("models"), dict) else {}
        return {
            "status": "ok" if (exists and models and not self._last_error) else ("missing" if not exists else "error"),
            "path": target,
            "updated_at": data.get("updated_at"),
            "models_count": len(models),
            "personality_pool_size": data.get("personality_pool_size", 0),
            "error": self._last_error,
        }


def _discover_local_opencode_models() -> list[str]:
    opencode_bin = os.environ.get("OPENCODE_BIN", "").strip() or os.path.expanduser("~/.opencode/bin/opencode")
    if os.path.isfile(opencode_bin) and os.access(opencode_bin, os.X_OK):
        try:
            proc = subprocess.run([opencode_bin, "models"], capture_output=True, text=True, timeout=20)
            if proc.returncode == 0 and proc.stdout.strip():
                found = [line.strip() for line in proc.stdout.splitlines() if line.strip() and "/" in line.strip()]
                if found:
                    return found
        except Exception:
            pass
    return [f"opencode/{k}" for k in load_slug_overrides()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync Artificial Analysis benchmarks for opencode-mcp.")
    parser.add_argument("--sync", action="store_true", help="Fetch live benchmarks from artificialanalysis.ai and update aa_benchmarks.json")
    parser.add_argument("--models", nargs="*", help="Optional list of provider/model keys to sync")
    parser.add_argument("--state-dir", default="", help="Override OPENCODE_MCP_STATE_DIR")
    parser.add_argument("--print-toml", action="store_true", help="Print TOML snippets for synced models")
    args = parser.parse_args(argv)

    if args.state_dir:
        os.environ["OPENCODE_MCP_STATE_DIR"] = os.path.abspath(os.path.expanduser(args.state_dir))

    store = AABenchmarkStore()
    if args.sync:
        keys = args.models if args.models else _discover_local_opencode_models()
        summary = store.sync_from_web(keys)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(store.status(), indent=2, ensure_ascii=False))

    if args.print_toml:
        data = store.load()
        for mkey, entry in (data.get("models") or {}).items():
            print(f'\n[models."{mkey}"]')
            print(f'aa_slug = "{entry["aa_slug"]}"')
            print(f'score = {entry["score"]}')
            print(f'modalities = {json.dumps(entry["modalities"])}')
            print(f'task_scores = {json.dumps(entry["task_scores"])}')
            print(f'personality_scores = {json.dumps(entry["personality_scores"])}')

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

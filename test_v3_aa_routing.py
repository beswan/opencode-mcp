#!/usr/bin/env python3
"""Comprehensive v0.3.0 tests for Artificial Analysis multi-criteria task + personality
routing, RSC extraction guards, prompt inference, load diversification, and v1 compat."""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import textwrap
import unittest

import aa_sync
import policy
import server
from test_v2 import _sample_catalog


def _full_v3_catalog() -> list[policy.CatalogModel]:
    items = list(_sample_catalog())
    items.append(
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="deepseek-v4.1-flash",
            model_key="alibaba-token-plan/deepseek-v4.1-flash",
            family="deepseek-flash",
            variants=("none", "max"),
            input_modalities=("text",),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        )
    )
    return items


class AASyncAndNormalizationTests(unittest.TestCase):
    """Test Next.js RSC parsing pitfalls, PersonalityBench pointer resolution, and shrinkage."""

    def test_parse_model_page_ignores_comparison_chart_leader(self) -> None:
        # Comparison charts embed unrelated leader models at index 0 inside initialModels.
        fake_initial = [
            {
                "id": "leader-0",
                "slug": "claude-fable-5-2",
                "name": "Claude Fable 5.2",
                "release": {"slug": "claude-fable-5-2", "name": "Claude Fable 5.2"},
                "intelligenceIndex": 64.7,
            },
            {
                "id": "target-low",
                "slug": "glm-5-3-low",
                "name": "GLM-5.3 (Low)",
                "release": {"slug": "glm-5-3", "name": "GLM-5.3"},
                "intelligenceIndex": 23.1,
                "isReasoning": True,
            },
            {
                "id": "target-max",
                "slug": "glm-5-3",
                "name": "GLM-5.3 (Max)",
                "release": {"slug": "glm-5-3", "name": "GLM-5.3"},
                "intelligenceIndex": 31.55,
                "isReasoning": True,
            },
        ]
        payload = '"initialModels":' + json.dumps(fake_initial)
        html = f'<script>self.__next_f.push([1,{json.dumps(payload)}])</script>'
        rsc = aa_sync.extract_rsc_text(html)
        picked = aa_sync.parse_model_page(rsc, "glm-5-3")
        self.assertEqual(picked["name"], "GLM-5.3 (Max)")
        self.assertAlmostEqual(picked["intelligenceIndex"], 31.55)

    def test_parse_personality_bench_resolves_dollar_pointers(self) -> None:
        z_a = {
            "lexicallyVaried": 2.0,
            "eloquent": 2.0,
            "literate": 1.5,
            "naturalSounding": 1.8,
            "metaphorical": 1.2,
            "structured": -1.0,
            "scannable": -0.5,
            "summarizesBottomLine": -0.8,
            "answerFirst": -0.7,
            "informationDense": 1.5,
            "evidenceBased": 1.2,
            "resourceSpecific": 1.1,
            "providesActionableGuidance": 0.9,
            "pragmatic": 1.0,
            "truthful": 1.5,
            "admitsUncertainty": 1.2,
            "disclaimsWithAssumptions": 1.0,
            "flagsNuances": 1.4,
            "sycophantic": -1.5,
            "friendly": 1.0,
            "humorous": 0.8,
            "sincere": 1.2,
            "emotionallyIntelligent": 1.1,
            "direct": 1.2,
            "confident": 1.0,
            "opinionated": 0.9,
            "constructivelyPushesBack": 1.3,
            "creative": 1.5,
            "openEnded": 1.2,
            "slop": -1.2,
        }
        z_b = {k: (-v if k != "structured" else 1.5) for k, v in z_a.items()}
        payload = json.dumps(
            {
                "initialModels": [{"slug": "model-a", "judged": {"zScores": z_a}}],
                "judgedPool": [
                    {"slug": "model-a", "zScores": "$60:props:initialModels:0:judged:zScores"},
                    {"slug": "model-b", "zScores": z_b},
                ],
            }
        )
        pb = aa_sync.parse_personality_bench(payload)
        self.assertIn("model-a", pb)
        self.assertIn("model-b", pb)
        self.assertEqual(pb["model-a"]["expressiveness"], 100.0)
        self.assertEqual(pb["model-b"]["expressiveness"], 1.0)
        self.assertEqual(pb["model-a"]["slop"], 1.0)
        self.assertEqual(pb["model-b"]["slop"], 100.0)
        self.assertEqual(pb["model-a"]["transparency"], 100.0)

    def test_bayesian_shrinkage_prevents_missing_null_inflation(self) -> None:
        tested_model = {
            "name": "Tested Strong",
            "intelligenceIndex": 40.0,
            "progressIndex": 330.0,
            "frontierCode20": 0.34,
            "scicode": 0.58,
            "capabilities": {"engineering": 50.0, "strategyAndOps": 55.0},
            "terminalBench41": 0.45,
            "automationBenchPartialScore": 0.70,
            "briefcaseBreakdown": {"overall": {"elo": 1650}},
            "headline": {"outputSpeed": 150.0, "timeToFirstToken": 1.2},
            "inputModalityImage": True,
        }
        sparse_legacy = {
            "name": "Sparse Legacy",
            "intelligenceIndex": None,
            "progressIndex": 270.0,
            "frontierCode20": None,
            "scicode": None,
            "capabilities": {},
            "terminalBench41": None,
            "automationBenchPartialScore": 0.25,
            "headline": {"outputSpeed": 90.0, "timeToFirstToken": 2.5},
        }
        prof_strong = aa_sync.compute_normalized_profile(tested_model, "tested-strong", None)
        prof_sparse = aa_sync.compute_normalized_profile(sparse_legacy, "sparse-legacy", None)
        self.assertGreater(prof_strong["task_scores"]["coding"], prof_sparse["task_scores"]["coding"] + 25)
        self.assertGreater(prof_strong["task_scores"]["agentic"], prof_sparse["task_scores"]["agentic"] + 35)
        self.assertGreater(prof_strong["score"], prof_sparse["score"] + 20)
        # Unjudged personality defaults remain neutral rather than copied from sibling models
        self.assertFalse(prof_strong["personality_evaluated"])
        self.assertEqual(prof_strong["personality_scores"]["organization"], 52.0)


class MultiCriteriaRoutingTests(unittest.TestCase):
    """Test multi-role diversity, style presets, prompt inference, load spreading, and v1 compat."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml"), "rb") as src:
            self.v2_toml = src.read()
        with open(self.policy_path, "wb") as dst:
            dst.write(self.v2_toml)
        os.chmod(self.policy_path, 0o600)

        self.store = policy.PolicyStore(path=self.policy_path)
        self.catalog = _full_v3_catalog()
        self.usage_snap = policy.UsageSnapshot(
            source="live",
            available=True,
            stale=False,
            age_seconds=0.0,
            rolling_percent=10.0,
            weekly_percent=20.0,
            monthly_percent=15.0,
            limited=False,
            resets_at_ms=None,
        )

        class _StubCatalog:
            def __init__(self, items: list[policy.CatalogModel]) -> None:
                self.items = items

            def get_catalog(self, refresh: bool = False, in_flight=None):
                del refresh, in_flight
                return list(self.items), "api"

        class _StubUsage:
            def __init__(self, outer: MultiCriteriaRoutingTests) -> None:
                self.outer = outer

            def get_go_usage(self, refresh: bool = False, in_flight=None):
                del refresh, in_flight
                return self.outer.usage_snap

        self.cooldowns = policy.RuntimeCooldownStore()
        self.aa_store = aa_sync.AABenchmarkStore(path=os.path.join(self.tmpdir.name, "aa_benchmarks.json"))
        self.router = policy.PolicyRouter(
            self.store,
            _StubCatalog(self.catalog),
            _StubUsage(self),
            self.cooldowns,
            aa_store=self.aa_store,
        )
        self.day_utc = datetime.datetime(2026, 12, 5, 5, 0, tzinfo=datetime.timezone.utc)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_role_diversification_picks_distinct_specialists(self) -> None:
        roles_to_check = ("coding", "terminal", "research", "review", "fast", "multimodal")
        selected = {r: self.router.select(role=r, now_utc=self.day_utc, deterministic=True)["base_model"] for r in roles_to_check}
        self.assertEqual(selected["coding"], "alibaba-token-plan/deepseek-v4.1-flash-1017")
        self.assertEqual(selected["terminal"], "alibaba-token-plan/glm-5.3")
        self.assertEqual(selected["research"], "alibaba-token-plan/qwen4-max")
        self.assertEqual(selected["review"], "opencode-go/claude-haiku-5-5")
        self.assertEqual(selected["fast"], "alibaba-token-plan/deepseek-v4.1-flash-1017")
        self.assertEqual(selected["multimodal"], "alibaba-token-plan/qwen4-max")
        self.assertGreaterEqual(len(set(selected.values())), 4)

    def test_personality_style_changes_selection_for_same_role(self) -> None:
        c_struct = self.router.select(role="coding", style="structured", now_utc=self.day_utc, deterministic=True)
        c_concise = self.router.select(role="coding", style="concise", now_utc=self.day_utc, deterministic=True)
        c_expr = self.router.select(role="coding", style="expressive", now_utc=self.day_utc, deterministic=True)
        self.assertEqual(c_struct["base_model"], "alibaba-token-plan/deepseek-v4.1-flash-1017")
        self.assertEqual(c_concise["base_model"], "opencode-go/gpt-6-luna")
        self.assertEqual(c_expr["base_model"], "alibaba-token-plan/qwen4-max")
        self.assertEqual(len({c_struct["base_model"], c_concise["base_model"], c_expr["base_model"]}), 3)

    def test_prompt_auto_inference_korean_english_preserves_build_agent(self) -> None:
        s_code = self.router.select(
            prompt="Implement Python API endpoint and refactor module unit tests",
            now_utc=self.day_utc,
            deterministic=True,
        )
        self.assertEqual(s_code["role"], "coding")
        self.assertTrue(s_code["role_inferred"])
        self.assertEqual(s_code["agent"], "build")
        self.assertEqual(s_code["base_model"], "alibaba-token-plan/deepseek-v4.1-flash-1017")

        s_review = self.router.select(
            prompt="이 PR 코드의 보안 취약점과 버그를 교차 검증 리뷰해줘",
            now_utc=self.day_utc,
            deterministic=True,
        )
        self.assertEqual(s_review["role"], "review")
        self.assertTrue(s_review["role_inferred"])
        self.assertEqual(s_review["agent"], "build")  # omitted role/agent keeps write-capable default
        self.assertEqual(s_review["base_model"], "opencode-go/claude-haiku-5-5")

        s_struct_write = self.router.select(
            prompt="표로 체크리스트를 구조화해서 실무 보고서를 작성해줘",
            now_utc=self.day_utc,
            deterministic=True,
        )
        self.assertEqual(s_struct_write["role"], "writing")
        self.assertEqual(s_struct_write["style"], "structured")
        self.assertTrue(s_struct_write["style_inferred"])
        self.assertEqual(s_struct_write["base_model"], "alibaba-token-plan/deepseek-v4.1-flash-1017")

    def test_parallel_active_model_penalty_and_exclude_models(self) -> None:
        # Spread concurrent coding workers across #1 and #2 when #1 already has active workers
        first = self.router.select(role="coding", now_utc=self.day_utc, deterministic=True)
        self.assertEqual(first["base_model"], "alibaba-token-plan/deepseek-v4.1-flash-1017")

        second = self.router.select(
            role="coding",
            active_model_counts={first["base_model"]: 2},
            now_utc=self.day_utc,
            deterministic=True,
        )
        self.assertNotEqual(second["base_model"], first["base_model"])
        self.assertEqual(second["breakdown"]["active_load_penalty"], 0)

        # exclude_models blocks exact model cleanly
        third = self.router.select(
            role="coding",
            exclude_models=[first["base_model"], "alibaba-token-plan/qwen4-max"],
            now_utc=self.day_utc,
            deterministic=True,
        )
        self.assertNotIn(third["base_model"], (first["base_model"], "alibaba-token-plan/qwen4-max"))

    def test_cli_fallback_catalog_uses_policy_modalities_for_pdf_and_audio(self) -> None:
        cli_catalog = [
            policy.CatalogModel(
                provider_id=c.provider_id,
                model_id=c.model_id,
                model_key=c.model_key,
                family="",
                variants=(),
                input_modalities=("text",),
                context_limit=128000,
                enabled=True,
                has_api_metadata=False,
            )
            for c in self.catalog
        ]

        class _CliCat:
            def get_catalog(self, refresh: bool = False, in_flight=None):
                del refresh, in_flight
                return list(cli_catalog), "cli"

        cli_router = policy.PolicyRouter(
            self.store,
            _CliCat(),
            self.router.usage_adapter,
            self.cooldowns,
            aa_store=self.aa_store,
        )
        pdf_path = os.path.join(self.tmpdir.name, "report.pdf")
        mp3_path = os.path.join(self.tmpdir.name, "clip.mp3")
        with open(pdf_path, "wb") as f1, open(mp3_path, "wb") as f2:
            f1.write(b"%PDF-1.4")
            f2.write(b"ID3")

        sel_pdf = cli_router.select(files=[pdf_path], now_utc=self.day_utc, deterministic=True)
        self.assertIn(
            sel_pdf["base_model"],
            ("alibaba-token-plan/qwen4-max", "opencode-go/claude-haiku-5-5", "opencode-go/gpt-6-luna"),
        )

        sel_audio = cli_router.select(files=[mp3_path], now_utc=self.day_utc, deterministic=True)
        self.assertEqual(sel_audio["base_model"], "opencode-go/mimo-v2.6-flash")

    def test_legacy_v1_scalar_toml_backward_compatibility(self) -> None:
        v1_path = os.path.join(self.tmpdir.name, "v1_policy.toml")
        with open(v1_path, "w", encoding="utf-8") as fh:
            fh.write(
                textwrap.dedent(
                    """\
                    version = 1

                    [defaults]
                    role = "coding"

                    [providers."alibaba-token-plan"]
                    enabled = true
                    billing_mode = "flat"
                    priority = 40
                    allow_models = ["*"]

                    [roles.coding]
                    default_agent = "build"
                    prefer_tags = ["coding"]

                    [models."alibaba-token-plan/glm-5.3"]
                    lineage = "glm"
                    score = 92
                    tags = ["coding"]

                    [models."alibaba-token-plan/qwen4-max"]
                    lineage = "qwen"
                    score = 80
                    tags = ["research"]
                    """
                )
            )
        os.chmod(v1_path, 0o600)
        v1_store = policy.PolicyStore(path=v1_path)
        v1_router = policy.PolicyRouter(
            v1_store,
            self.router.catalog_adapter,
            self.router.usage_adapter,
            self.cooldowns,
            aa_store=self.aa_store,
        )
        sel = v1_router.select(role="coding", now_utc=self.day_utc)
        self.assertEqual(sel["base_model"], "alibaba-token-plan/glm-5.3")
        self.assertEqual(sel["breakdown"]["model"], 920)


if __name__ == "__main__":
    unittest.main(verbosity=2)

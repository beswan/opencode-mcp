#!/usr/bin/env python3
"""Tests for v0.5.0 Manager-Discretion Scorecard, latest-only roster, quota neutrality,
and conditional output diversity routing."""

from __future__ import annotations

import collections
import datetime
import json
import os
import random
import tempfile
import unittest

import aa_sync
import policy
import server
from test_v3_aa_routing import _full_v3_catalog


def _full_v5_catalog() -> list[policy.CatalogModel]:
    return list(_full_v3_catalog()) + [
        policy.CatalogModel(
            provider_id="opencode-go",
            model_id="qwen3.8-flash",
            model_key="opencode-go/qwen3.8-flash",
            family="qwen-flash",
            variants=("none", "low", "medium", "xhigh"),
            input_modalities=("text", "image", "video"),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="glm-5.2",
            model_key="alibaba-token-plan/glm-5.2",
            family="glm",
            variants=("none", "high"),
            input_modalities=("text",),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="qwen3.7-max",
            model_key="alibaba-token-plan/qwen3.7-max",
            family="qwen-max",
            variants=("none", "high"),
            input_modalities=("text",),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
    ]


class ConditionalDiversityAndScorecardTests(unittest.TestCase):
    """Verify v0.5.0 scorecard visibility, quota neutrality, and conditional diversity."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml"), "rb") as src:
            self.base_toml = src.read()
        with open(self.policy_path, "wb") as dst:
            dst.write(self.base_toml)
        os.chmod(self.policy_path, 0o600)

        self.store = policy.PolicyStore(path=self.policy_path)
        self.catalog = _full_v5_catalog()
        self.usage_snap = policy.UsageSnapshot(
            source="live",
            available=True,
            stale=False,
            age_seconds=0.0,
            rolling_percent=5.0,
            weekly_percent=5.0,
            monthly_percent=5.0,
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
            def __init__(self, outer: ConditionalDiversityAndScorecardTests) -> None:
                self.outer = outer

            def get_go_usage(self, refresh: bool = False, in_flight=None):
                del refresh, in_flight
                return self.outer.usage_snap

        self.cooldowns = policy.RuntimeCooldownStore()
        self.aa_path = os.path.join(self.tmpdir.name, "aa_benchmarks.json")
        self.aa_store = aa_sync.AABenchmarkStore(path=self.aa_path)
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

    def test_manager_scorecard_hides_disabled_by_default_and_exposes_role_leaders(self) -> None:
        active = self.router.describe_models(role="coding")
        self.assertNotIn("alibaba-token-plan/glm-5.2", active["filtered_keys"])
        self.assertNotIn("alibaba-token-plan/qwen3.7-max", active["filtered_keys"])
        self.assertNotIn("alibaba-token-plan/qwen3.8-max", active["filtered_keys"])
        self.assertNotIn("alibaba-token-plan/deepseek-v4.1-flash", active["filtered_keys"])
        self.assertNotIn("alibaba-token-plan/kimi-k2.7-code", active["filtered_keys"])
        self.assertIn("alibaba-token-plan/qwen4-max", active["filtered_keys"])
        self.assertIn("opencode-go/claude-haiku-5-5", active["filtered_keys"])
        self.assertIn("coding", active["role_leaders"])
        self.assertIn("review", active["role_leaders"])
        self.assertTrue(active["role_leaders"]["review"]["diversify_by_default"])
        self.assertFalse(active["role_leaders"]["coding"]["diversify_by_default"])

        all_view = self.router.describe_models(role="coding", include_disabled=True)
        self.assertIn("alibaba-token-plan/glm-5.2", all_view["filtered_keys"])
        self.assertIn("alibaba-token-plan/qwen3.7-max", all_view["filtered_keys"])
        self.assertIn("alibaba-token-plan/kimi-k2.7-code", all_view["filtered_keys"])
        by_key = {d["model"]: d for d in all_view["model_details"]}
        self.assertTrue(by_key["alibaba-token-plan/glm-5.2"]["policy_disabled"])
        self.assertTrue(by_key["alibaba-token-plan/kimi-k2.7-code"]["policy_denied"])

        # Verify ToolHandlers.handle_opencode_models exposes concise scorecard even with details=False
        runner = server.OpenCodeRunner()
        locks = server.SessionLockRegistry()
        handlers = server.ToolHandlers(
            runner,
            locks,
            policy_store=self.store,
            policy_router=self.router,
            aa_store=self.aa_store,
        )
        out_default = handlers.handle_opencode_models({"role": "coding", "count": 4}, server.InFlightRequest(1))
        self.assertIn("Role Leaders:", out_default["text"])
        self.assertIn("task(", out_default["text"])
        self.assertIn("pers(", out_default["text"])
        self.assertIn("role_leaders", out_default["structured"])
        self.assertEqual(len(out_default["structured"]["batch_preview"]), 4)
        self.assertTrue(
            all(b["selection_strategy"] == "deterministic" for b in out_default["structured"]["batch_preview"])
        )

        out_review = handlers.handle_opencode_models({"role": "review", "count": 4}, server.InFlightRequest(2))
        self.assertTrue(
            all(b["diversify_active"] and b["selection_strategy"] == "proportional" for b in out_review["structured"]["batch_preview"])
        )

    def test_quota_neutral_scoring_ignores_remaining_percent_but_blocks_limited(self) -> None:
        sel_low = self.router.select(
            requested_model="opencode-go/claude-haiku-5-5",
            role="review",
            now_utc=self.day_utc,
        )
        # Switch to auto review deterministic check on claude-haiku-5-5 score
        det_low = self.router.select(role="review", deterministic=True, now_utc=self.day_utc)
        self.assertEqual(det_low["base_model"], "opencode-go/claude-haiku-5-5")
        self.assertEqual(det_low["breakdown"]["quota_penalty"], 0)

        self.usage_snap = policy.UsageSnapshot(
            source="live",
            available=True,
            stale=False,
            age_seconds=0.0,
            rolling_percent=95.0,
            weekly_percent=95.0,
            monthly_percent=90.0,
            limited=False,
            resets_at_ms=None,
        )
        det_high = self.router.select(role="review", deterministic=True, now_utc=self.day_utc)
        self.assertEqual(det_high["base_model"], det_low["base_model"])
        self.assertEqual(det_high["score"], det_low["score"])
        self.assertEqual(det_high["breakdown"]["quota_penalty"], 0)
        self.assertEqual(sel_low["model"], "opencode-go/claude-haiku-5-5")

        # Hard limited=True must still block exhausted provider completely
        self.usage_snap = policy.UsageSnapshot(
            source="live",
            available=True,
            stale=False,
            age_seconds=0.0,
            rolling_percent=100.0,
            weekly_percent=100.0,
            monthly_percent=100.0,
            limited=True,
            resets_at_ms=1796601600000,
        )
        det_dead = self.router.select(role="review", deterministic=True, now_utc=self.day_utc)
        self.assertNotEqual(det_dead["provider_id"], "opencode-go")

    def test_prefer_aa_cache_overrides_stale_toml_scores(self) -> None:
        doc = {
            "schema_version": 1,
            "source": "https://artificialanalysis.ai",
            "updated_at": "2026-12-05T12:00:00Z",
            "personality_pool_size": 80,
            "opencode_verified_slugs": ["glm-5-3"],
            "models": {
                "alibaba-token-plan/glm-5.3": {
                    "aa_slug": "glm-5-3",
                    "score": 99,
                    "lightweight": False,
                    "modalities": ["text"],
                    "task_scores": {
                        "coding": 99.0,
                        "agentic": 99.0,
                        "reasoning": 95.0,
                        "knowledge": 95.0,
                        "professional": 95.0,
                        "multimodal": 50.0,
                        "speed": 90.0,
                        "long_context": 90.0,
                    },
                    "personality_scores": {
                        "expressiveness": 90.0,
                        "organization": 99.0,
                        "informativeness": 95.0,
                        "transparency": 95.0,
                        "warmth": 80.0,
                        "conviction": 90.0,
                        "imagination": 80.0,
                        "slop": 10.0,
                        "conciseness": 85.0,
                    },
                }
            },
            "by_bare_id": {},
            "errors": [],
        }
        with open(self.aa_path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        os.chmod(self.aa_path, 0o600)

        sel = self.router.select(role="coding", now_utc=self.day_utc)
        self.assertEqual(sel["base_model"], "alibaba-token-plan/glm-5.3")
        self.assertGreater(sel["score"], 1000)

    def test_convergent_roles_are_deterministic_and_divergent_triggers_sample(self) -> None:
        # 1. Convergent roles stay deterministic top-1
        for rname in ("coding", "terminal", "research", "planning", "reasoning", "writing", "fast", "multimodal"):
            sel = self.router.select(role=rname, now_utc=self.day_utc)
            self.assertFalse(sel["diversify_active"], f"{rname} unexpectedly diversified: {sel['diversity_reason']}")
            self.assertEqual(sel["selection_strategy"], "deterministic")
            self.assertEqual(sel["selection_probability"], 1.0)
            self.assertEqual(sel["base_model"], sel["top_model"])

        # 2. Divergent roles (`review`, `creative`) auto-enable proportional sampling & prune weak tails
        rng = random.Random(99)
        seen_review = collections.Counter()
        for _ in range(120):
            srev = self.router.select(role="review", rng=rng, now_utc=self.day_utc)
            self.assertTrue(srev["diversify_active"])
            self.assertEqual(srev["selection_strategy"], "proportional")
            self.assertEqual(srev["diversity_reason"], "role:review")
            seen_review[srev["base_model"]] += 1
        self.assertGreaterEqual(len(seen_review), 3)
        self.assertNotIn("opencode-go/hy4-flash", seen_review)  # tail below 70% cutoff pruned

        scre = self.router.select(role="creative", rng=rng, now_utc=self.day_utc)
        self.assertTrue(scre["diversify_active"])
        self.assertEqual(scre["diversity_reason"], "role:creative")
        self.assertGreaterEqual(len(scre["candidate_probabilities"]), 3)

        # 3. `style="critical"` on convergent `planning` engages diversity
        scrit = self.router.select(role="planning", style="critical", rng=rng, now_utc=self.day_utc)
        self.assertTrue(scrit["diversify_active"])
        self.assertEqual(scrit["diversity_reason"], "style:critical")

        # 4. Korean & English brainstorm/debate/pros-cons & group intent engage diversity
        sk = self.router.select(
            role="planning",
            prompt="이 아키텍처에 대해 다양한 관점에서 장단점 비교와 브레인스토밍을 해줘",
            rng=rng,
            now_utc=self.day_utc,
        )
        self.assertTrue(sk["diversify_active"])
        self.assertTrue(sk["diversity_reason"].startswith("intent:"))

        sg = self.router.select(
            role="research",
            prompt="Analyze cache eviction architecture",
            group="design-debate",
            rng=rng,
            now_utc=self.day_utc,
        )
        self.assertTrue(sg["diversify_active"])
        self.assertEqual(sg["diversity_reason"], "intent:group:debate")

        # 5. Fenced code block words must NOT cause false role or diversity inference
        code_prompt = (
            "Implement a helper to fix the off-by-one bug in parser.py\n"
            "```python\n"
            "def review_brainstorm_debate_consensus_test():\n"
            "    # compare alternatives and pros and cons inside code snippet\n"
            "    return True\n"
            "```\n"
        )
        sclean = self.router.select(prompt=code_prompt, rng=rng, now_utc=self.day_utc)
        self.assertEqual(sclean["role"], "coding")
        self.assertFalse(sclean["diversify_active"])
        self.assertEqual(sclean["selection_strategy"], "deterministic")

        # 6. Explicit overrides win
        s_off = self.router.select(role="review", diversify=False, rng=rng, now_utc=self.day_utc)
        self.assertFalse(s_off["diversify_active"])
        self.assertEqual(s_off["selection_strategy"], "deterministic")
        self.assertEqual(s_off["diversity_reason"], "explicit_disabled")

        s_on = self.router.select(role="coding", diversify=True, rng=rng, now_utc=self.day_utc)
        self.assertTrue(s_on["diversify_active"])
        self.assertEqual(s_on["selection_strategy"], "proportional")
        self.assertEqual(s_on["diversity_reason"], "explicit_diversify")

    def test_deterministic_multi_agent_cohort_enforces_50_percent_lightweight(self) -> None:
        chosen = []
        light_cnt = 0
        for idx in range(4):
            sel = self.router.select(
                role="research",
                diversify=False,
                cohort_total_before=idx,
                cohort_lightweight_before=light_cnt,
                now_utc=self.day_utc,
            )
            self.assertFalse(sel["diversify_active"])
            self.assertEqual(sel["selection_strategy"], "deterministic")
            if sel["lightweight"]:
                light_cnt += 1
            chosen.append(sel)

        self.assertGreaterEqual(light_cnt, 2)
        self.assertFalse(chosen[0]["lightweight"])  # qwen4-max (#1 heavy research specialist)
        self.assertTrue(chosen[1]["lightweight"])   # claude-haiku-5-5 (#1 lightweight research specialist)
        self.assertTrue(chosen[1]["lightweight_quota_applied"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

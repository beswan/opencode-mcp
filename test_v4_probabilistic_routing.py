#!/usr/bin/env python3
"""Tests for score-proportional probabilistic routing (explicit & conditional diversity), >=50% lightweight
enforcement across multi-agent cohorts (grouped & concurrent ungrouped), and dedupe."""

from __future__ import annotations

import collections
import concurrent.futures
import datetime
import json
import os
import random
import stat
import tempfile
import textwrap
import unittest

import aa_sync
import policy
import server
from test_v3_aa_routing import _full_v3_catalog


class ProbabilisticRoutingTests(unittest.TestCase):
    """Test score-proportional probability calculation, empirical frequency, dedupe, and multi-agent quota."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml"), "rb") as src:
            self.base_toml = src.read()
        with open(self.policy_path, "wb") as dst:
            dst.write(self.base_toml)
        os.chmod(self.policy_path, 0o600)

        self.store = policy.PolicyStore(path=self.policy_path)
        self.catalog = list(_full_v3_catalog()) + [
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
        ]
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
            def __init__(self, outer: ProbabilisticRoutingTests) -> None:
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

    def test_exact_score_proportional_sampling_frequencies(self) -> None:
        custom_path = os.path.join(self.tmpdir.name, "exact_prop.toml")
        with open(custom_path, "w", encoding="utf-8") as fh:
            fh.write(
                textwrap.dedent(
                    """\
                    version = 2

                    [defaults]
                    role = "coding"
                    tag_bonus = 0
                    auto_infer_from_prompt = false
                    use_aa_cache = false
                    selection_strategy = "proportional"
                    score_exponent = 1.0

                    [providers."alibaba-token-plan"]
                    enabled = true
                    billing_mode = "flat"
                    priority = 0
                    allow_unlisted_models = false
                    allow_models = ["*"]

                    [roles.coding]
                    default_agent = "build"
                    task_blend = 1.0
                    personality_blend = 0.0
                    task_weights = { coding = 1.0 }

                    [models."alibaba-token-plan/qwen4-max"]
                    lineage = "qwen"
                    lightweight = false
                    task_scores = { coding = 60.0 }

                    [models."alibaba-token-plan/glm-5.3"]
                    lineage = "glm"
                    lightweight = false
                    task_scores = { coding = 30.0 }

                    [models."alibaba-token-plan/qwen3.8-flash"]
                    lineage = "qwen"
                    lightweight = true
                    task_scores = { coding = 10.0 }
                    """
                )
            )
        os.chmod(custom_path, 0o600)
        sub_cat = [
            c
            for c in self.catalog
            if c.model_key
            in (
                "alibaba-token-plan/qwen4-max",
                "alibaba-token-plan/glm-5.3",
                "alibaba-token-plan/qwen3.8-flash",
            )
        ]

        class _SubCatalog:
            def get_catalog(self, refresh: bool = False, in_flight=None):
                del refresh, in_flight
                return list(sub_cat), "api"

        r = policy.PolicyRouter(
            policy.PolicyStore(path=custom_path),
            _SubCatalog(),
            self.router.usage_adapter,
            policy.RuntimeCooldownStore(),
            aa_store=self.aa_store,
        )
        rng = random.Random(42)
        first = r.select(role="coding", rng=rng, now_utc=self.day_utc)
        self.assertEqual(first["selection_strategy"], "proportional")
        self.assertAlmostEqual(first["candidate_probabilities"]["alibaba-token-plan/qwen4-max"], 0.6, places=4)
        self.assertAlmostEqual(first["candidate_probabilities"]["alibaba-token-plan/glm-5.3"], 0.3, places=4)
        self.assertAlmostEqual(first["candidate_probabilities"]["alibaba-token-plan/qwen3.8-flash"], 0.1, places=4)

        counts = collections.Counter()
        draws = 2500
        for _ in range(draws):
            sel = r.select(role="coding", rng=rng, now_utc=self.day_utc)
            counts[sel["base_model"]] += 1

        self.assertAlmostEqual(counts["alibaba-token-plan/qwen4-max"] / draws, 0.60, delta=0.03)
        self.assertAlmostEqual(counts["alibaba-token-plan/glm-5.3"] / draws, 0.30, delta=0.03)
        self.assertAlmostEqual(counts["alibaba-token-plan/qwen3.8-flash"] / draws, 0.10, delta=0.03)

    def test_live_policy_probabilistic_sampling_diversifies_single_role(self) -> None:
        rng = random.Random(7)
        counts = collections.Counter()
        for _ in range(120):
            sel = self.router.select(role="research", diversify=True, rng=rng, now_utc=self.day_utc)
            counts[sel["base_model"]] += 1
        self.assertGreaterEqual(len(counts), 4)
        self.assertEqual(counts.most_common(1)[0][0], "alibaba-token-plan/qwen4-max")

    def test_multi_agent_group_enforces_at_least_50_percent_lightweight(self) -> None:
        rng = random.Random(123)
        for team_size in (2, 3, 4, 5, 6):
            for _ in range(40):
                light_cnt = 0
                for idx in range(team_size):
                    sel = self.router.select(
                        role="research",
                        diversify=True,
                        rng=rng,
                        cohort_total_before=idx,
                        cohort_lightweight_before=light_cnt,
                        now_utc=self.day_utc,
                    )
                    if sel["lightweight"]:
                        light_cnt += 1
                self.assertGreaterEqual(
                    light_cnt / team_size,
                    0.50,
                    f"Team size {team_size} yielded only {light_cnt}/{team_size} lightweight",
                )

        # Explicit heavy agent 1 forces auto agent 2 into lightweight pool
        s1 = self.router.select(
            requested_model="alibaba-token-plan/qwen4-max",
            role="research",
            cohort_total_before=0,
            cohort_lightweight_before=0,
            now_utc=self.day_utc,
        )
        self.assertFalse(s1["lightweight"])
        s2 = self.router.select(
            requested_model="auto",
            role="research",
            diversify=True,
            rng=rng,
            cohort_total_before=1,
            cohort_lightweight_before=0,
            now_utc=self.day_utc,
        )
        self.assertTrue(s2["lightweight"])
        self.assertTrue(s2["lightweight_quota_applied"])
        self.assertTrue(all(
            m != "alibaba-token-plan/qwen4-max" and m != "alibaba-token-plan/glm-5.3"
            for m in s2["candidate_probabilities"]
        ))

    def test_dedupe_cross_provider_clone_and_cooldown_fallback(self) -> None:
        # Both alibaba-token-plan/qwen3.8-flash and opencode-go/qwen3.8-flash are in catalog;
        # dedupe_same_model=true keeps only the higher-scoring alibaba entry.
        sel1 = self.router.select(role="coding", diversify=True, rng=random.Random(1), now_utc=self.day_utc)
        self.assertIn("alibaba-token-plan/qwen3.8-flash", sel1["candidate_probabilities"])
        self.assertNotIn("opencode-go/qwen3.8-flash", sel1["candidate_probabilities"])

        # Put alibaba-token-plan into cooldown -> opencode-go/qwen3.8-flash becomes eligible
        self.cooldowns.mark_provider("alibaba-token-plan", "RATE_LIMITED", 300)
        sel2 = self.router.select(role="coding", diversify=True, rng=random.Random(1), now_utc=self.day_utc)
        self.assertIn("opencode-go/qwen3.8-flash", sel2["candidate_probabilities"])


class ConcurrentCohortEnforcementTests(unittest.TestCase):
    """Test atomic pre-start + WorkerRegistry cohort tracking across concurrent ungrouped handle_run calls."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        self.state_dir = os.path.join(self.tmpdir.name, "state")
        self.work_dir = os.path.join(self.tmpdir.name, "workspace")
        os.makedirs(self.work_dir, exist_ok=True)
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")

        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml"), "r", encoding="utf-8") as fh:
            toml_text = fh.read()
        with open(self.policy_path, "w", encoding="utf-8") as fh:
            fh.write(toml_text)
        os.chmod(self.policy_path, 0o600)

        mock_code = textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import json, sys, time

            args = sys.argv[1:]
            if args == ["models"]:
                print("alibaba-token-plan/qwen4-max")
                print("alibaba-token-plan/glm-5.3")
                print("alibaba-token-plan/qwen3.8-flash")
                print("opencode-go/gpt-6-luna")
                sys.exit(0)
            if args and args[0] == "run":
                sid = "ses_cohort_mock"
                print(json.dumps({"type": "step_start", "sessionID": sid, "part": {"type": "step-start"}}), flush=True)
                time.sleep(0.35)
                print(json.dumps({"type": "text", "sessionID": sid, "part": {"type": "text", "text": "COHORT_OK"}}), flush=True)
                print(json.dumps({"type": "step_finish", "sessionID": sid, "part": {"type": "step-finish", "reason": "stop"}}), flush=True)
                sys.exit(0)
            sys.exit(0)
            """
        )
        with open(self.mock_bin, "w", encoding="utf-8") as fh:
            fh.write(mock_code)
        os.chmod(self.mock_bin, os.stat(self.mock_bin).st_mode | stat.S_IEXEC)

        self.env_patch = {
            "OPENCODE_BIN": self.mock_bin,
            "OPENCODE_MCP_POLICY_FILE": self.policy_path,
            "OPENCODE_MCP_STATE_DIR": self.state_dir,
            "OPENCODE_MCP_LOG_FILE": "",
        }
        self.orig_env = {k: os.environ.get(k) for k in self.env_patch}
        os.environ.update(self.env_patch)

    def tearDown(self) -> None:
        for k, v in self.orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmpdir.cleanup()

    def test_concurrent_ungrouped_workers_enforce_50_percent_lightweight_without_race(self) -> None:
        runner = server.OpenCodeRunner()
        locks = server.SessionLockRegistry()
        handlers = server.ToolHandlers(runner, locks)
        try:
            def _run_one(idx: int) -> dict:
                return handlers.handle_run(
                    {
                        "prompt": f"Research parallel angle {idx}",
                        "role": "research",
                        "diversify": True,
                        "directory": self.work_dir,
                    },
                    server.InFlightRequest(idx),
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_run_one, range(4)))

            self.assertEqual(len(results), 4)
            light_cnt = sum(1 for r in results if r["structured"]["lightweight"])
            self.assertGreaterEqual(light_cnt, 2, f"Expected >=2/4 lightweight, got {light_cnt}: {[r['structured']['model'] for r in results]}")
            self.assertEqual(handlers._prestart_dir, {})
            self.assertEqual(handlers._prestart_group, {})
            self.assertEqual(handlers.workers.active_counts()["total_running"], 0)
        finally:
            handlers.workers.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)

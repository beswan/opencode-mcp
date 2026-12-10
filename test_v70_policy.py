#!/usr/bin/env python3
"""Tests for opencode-mcp v0.7.0 persistent cooldowns, softmax diversity sampling,
externalized AA slug overrides, submodule re-exports, and policy integrity."""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
import subprocess
import sys
import textwrap
import time
import unittest

import aa_sync
import policy
import policy_models
import policy_parser
import policy_scoring
from test_helpers import EXAMPLE_POLICY_PATH, IsolatedEnvMixin
import version


class _StubCatalog:
    def __init__(self, items: list[policy.CatalogModel]) -> None:
        self.items = items

    def get_catalog(self, refresh: bool = False, in_flight=None):
        del refresh, in_flight
        return list(self.items), "api"


class _StubUsage:
    def get_go_usage(self, refresh: bool = False, in_flight=None):
        del refresh, in_flight
        return policy.UsageSnapshot("live", True, False, 0.0, 10.0, 10.0, 10.0, False, None)


def _two_model_catalog() -> list[policy.CatalogModel]:
    return [
        policy.CatalogModel(
            provider_id="p1",
            model_id="m-top",
            model_key="p1/m-top",
            family="m",
            variants=("low", "high"),
            input_modalities=("text",),
            context_limit=200000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="p1",
            model_id="m-alt",
            model_key="p1/m-alt",
            family="m2",
            variants=("low", "high"),
            input_modalities=("text",),
            context_limit=200000,
            enabled=True,
            has_api_metadata=True,
        ),
    ]


class PersistentCooldownStoreTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify persistent RuntimeCooldownStore cross-instance reload, pruning, locking, and modes."""

    def test_cross_instance_persistence_and_hot_reload(self) -> None:
        default_store = policy.RuntimeCooldownStore()
        self.assertEqual(default_store.path, os.path.join(self.state_dir, "cooldowns.json"))
        # Read-only lookup when absent does not create files
        self.assertIsNone(default_store.get_provider_block("p1"))
        self.assertEqual(default_store.snapshot(), {"models": {}, "providers": {}})
        self.assertFalse(os.path.exists(default_store.path))

        store1 = policy.RuntimeCooldownStore()
        store1.mark_provider("opencode-go", "RATE_LIMITED", 120, resets_at="2026-12-10T00:00:00Z")
        self.assertTrue(os.path.exists(default_store.path))
        self.assertEqual(os.stat(default_store.path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(default_store.path + ".lock").st_mode & 0o777, 0o600)

        # Fresh instance loads persisted provider block
        store2 = policy.RuntimeCooldownStore()
        self.assertEqual(store2.get_provider_block("opencode-go"), ("RATE_LIMITED", "2026-12-10T00:00:00Z"))

        # Existing store2 hot-reloads new model block written by store1
        store1.mark_model("alibaba-token-plan/glm-5.3", "MODEL_UNAVAILABLE", 120)
        self.assertEqual(store2.get_model_block("alibaba-token-plan/glm-5.3"), "MODEL_UNAVAILABLE")
        snap = store2.snapshot()
        self.assertIn("alibaba-token-plan/glm-5.3", snap["models"])
        self.assertIn("opencode-go", snap["providers"])

    def test_expiry_pruning_on_load_and_save(self) -> None:
        cd_path = os.path.join(self.state_dir, "cooldowns.json")
        store1 = policy.RuntimeCooldownStore(path=cd_path)
        store1.mark_model("p1/short-lived", "RATE_LIMITED", 0.1)
        store1.mark_provider("p-long", "QUOTA_EXHAUSTED", 120)
        time.sleep(0.15)

        store2 = policy.RuntimeCooldownStore(path=cd_path)
        self.assertIsNone(store2.get_model_block("p1/short-lived"))
        self.assertEqual(store2.get_provider_block("p-long"), ("QUOTA_EXHAUSTED", None))
        snap = store2.snapshot()
        self.assertEqual(snap["models"], {})
        self.assertIn("p-long", snap["providers"])

        # Subsequent save prunes expired entry from cooldowns.json on disk
        store2.mark_model("p1/active", "MODEL_UNAVAILABLE", 120)
        with open(cd_path, "r", encoding="utf-8") as fh:
            raw_doc = json.load(fh)
        self.assertNotIn("p1/short-lived", raw_doc["models"])
        self.assertIn("p1/active", raw_doc["models"])
        self.assertIn("p-long", raw_doc["providers"])

    def test_in_memory_mode_does_not_touch_disk(self) -> None:
        mem_store = policy.RuntimeCooldownStore(persist=False)
        self.assertIsNone(mem_store.path)
        mem_store.mark_model("p1/m1", "MODEL_UNAVAILABLE", 60)
        mem_store.mark_provider("p1", "RATE_LIMITED", 60)
        self.assertEqual(mem_store.get_model_block("p1/m1"), "MODEL_UNAVAILABLE")
        self.assertEqual(mem_store.get_provider_block("p1"), ("RATE_LIMITED", None))
        self.assertFalse(os.path.exists(os.path.join(self.state_dir, "cooldowns.json")))

    def test_concurrent_thread_and_subprocess_flock_safety(self) -> None:
        cd_path = os.path.join(self.state_dir, "cooldowns.json")

        def _worker(idx: int) -> None:
            st = policy.RuntimeCooldownStore(path=cd_path)
            st.mark_model(f"p1/m-{idx}", "MODEL_UNAVAILABLE", 120)
            st.mark_provider(f"prov-{idx}", "RATE_LIMITED", 120)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(12)))

        # Also run concurrent subprocess updates
        repo_dir = os.path.dirname(os.path.abspath(__file__))
        procs = []
        for idx in range(3):
            code = (
                f"import sys; sys.path.insert(0, {repo_dir!r}); import policy; "
                f"s = policy.RuntimeCooldownStore(path={cd_path!r}); "
                f"s.mark_model('sub/m-{idx}', 'RATE_LIMITED', 120)"
            )
            procs.append(subprocess.Popen([sys.executable, "-c", code]))
        for proc in procs:
            self.assertEqual(proc.wait(timeout=10), 0)

        verifier = policy.RuntimeCooldownStore(path=cd_path)
        snap = verifier.snapshot()
        for idx in range(12):
            self.assertIn(f"p1/m-{idx}", snap["models"])
            self.assertIn(f"prov-{idx}", snap["providers"])
        for idx in range(3):
            self.assertIn(f"sub/m-{idx}", snap["models"])
        leftovers = [f for f in os.listdir(self.state_dir) if ".tmp." in f]
        self.assertEqual(leftovers, [])


class SoftmaxDiversitySamplingTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify softmax concentration, translation invariance, extreme stability, and validation."""

    def _build_two_model_router(
        self,
        *,
        score_top: float,
        score_alt: float,
        mode: str = "softmax",
        temperature: float = 50.0,
        exponent: float = 1.0,
    ) -> policy.PolicyRouter:
        toml_text = textwrap.dedent(
            f"""\
            version = 2

            [defaults]
            role = "coding"
            tag_bonus = 0
            auto_infer_from_prompt = false
            use_aa_cache = false
            selection_strategy = "proportional"
            diversity_sampling_mode = "{mode}"
            softmax_temperature = {temperature}
            score_exponent = {exponent}

            [providers.p1]
            enabled = true
            billing_mode = "flat"
            priority = 0
            allow_unlisted_models = false
            allow_models = ["*"]

            [roles.coding]
            default_agent = "build"
            task_blend = 1.0
            personality_blend = 0.0
            task_weights = {{ coding = 1.0 }}

            [models."p1/m-top"]
            lineage = "m"
            task_scores = {{ coding = {score_top} }}

            [models."p1/m-alt"]
            lineage = "m2"
            task_scores = {{ coding = {score_alt} }}
            """
        )
        self.write_policy(toml_text)
        return policy.PolicyRouter(
            policy.PolicyStore(path=self.policy_path),
            _StubCatalog(_two_model_catalog()),
            _StubUsage(),
            policy.RuntimeCooldownStore(persist=False),
        )

    def test_softmax_concentration_1000_vs_700_at_t50(self) -> None:
        # 100.0 -> 1000 pts, 70.0 -> 700 pts
        router = self._build_two_model_router(score_top=100.0, score_alt=70.0, mode="softmax", temperature=50.0)
        sel = router.select(role="coding", diversify=True, now_utc=datetime.datetime(2026, 12, 9, tzinfo=datetime.timezone.utc))
        self.assertEqual(sel["candidate_scores"]["p1/m-top"], 1000)
        self.assertEqual(sel["candidate_scores"]["p1/m-alt"], 700)
        self.assertAlmostEqual(sel["candidate_probabilities"]["p1/m-top"], 0.9975, places=4)
        self.assertAlmostEqual(sel["candidate_probabilities"]["p1/m-alt"], 0.0025, places=4)

    def test_softmax_translation_invariance_and_extreme_stability(self) -> None:
        r_low = self._build_two_model_router(score_top=50.0, score_alt=40.0, mode="softmax", temperature=50.0)
        sel_low = r_low.select(role="coding", diversify=True)

        # Shift both scores by +400 points (+40.0 on 0..100 scale) -> identical probabilities
        r_high = self._build_two_model_router(score_top=90.0, score_alt=80.0, mode="softmax", temperature=50.0)
        sel_high = r_high.select(role="coding", diversify=True)
        self.assertEqual(sel_low["candidate_probabilities"], sel_high["candidate_probabilities"])

        # Extreme score gap directly in compute_diversity_probabilities must never raise OverflowError
        extreme_pool = [
            {"catalog": _two_model_catalog()[0], "total_score": 1_000_000},
            {"catalog": _two_model_catalog()[1], "total_score": -1_000_000},
        ]
        probs, prob_map = policy.compute_diversity_probabilities(
            extreme_pool,
            policy.DefaultsPolicy(diversity_sampling_mode="softmax", softmax_temperature=50.0),
        )
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertEqual(prob_map, {"p1/m-top": 1.0, "p1/m-alt": 0.0})

    def test_power_mode_backward_compat_and_defaults_validation(self) -> None:
        # Power mode uses score_exponent instead of softmax_temperature
        r_pow = self._build_two_model_router(
            score_top=60.0,
            score_alt=30.0,
            mode="power",
            temperature=50.0,
            exponent=2.0,
        )
        sel_pow = r_pow.select(role="coding", diversify=True)
        # 600^2 / (600^2 + 300^2) = 36 / 45 = 0.80, 9 / 45 = 0.20
        self.assertAlmostEqual(sel_pow["candidate_probabilities"]["p1/m-top"], 0.8, places=4)
        self.assertAlmostEqual(sel_pow["candidate_probabilities"]["p1/m-alt"], 0.2, places=4)

        bad_mode_toml = textwrap.dedent(
            """\
            version = 2
            [defaults]
            diversity_sampling_mode = "invalid_mode"
            [providers.p1]
            enabled = true
            billing_mode = "flat"
            allow_models = ["*"]
            """
        )
        self.write_policy(bad_mode_toml)
        with self.assertRaises(policy.PolicyError):
            policy.PolicyStore(path=self.policy_path).get_config()

        bad_temp_toml = textwrap.dedent(
            """\
            version = 2
            [defaults]
            diversity_sampling_mode = "softmax"
            softmax_temperature = 0.5
            [providers.p1]
            enabled = true
            billing_mode = "flat"
            allow_models = ["*"]
            """
        )
        self.write_policy(bad_temp_toml)
        with self.assertRaises(policy.PolicyError):
            policy.PolicyStore(path=self.policy_path).get_config()

        for non_finite_expr in (
            "softmax_temperature = nan",
            "softmax_temperature = inf",
            "softmax_temperature = -inf",
            "score_exponent = nan",
        ):
            nan_toml = textwrap.dedent(
                f"""\
                version = 2
                [defaults]
                {non_finite_expr}
                [providers.p1]
                enabled = true
                billing_mode = "flat"
                allow_models = ["*"]
                """
            )
            self.write_policy(nan_toml)
            with self.assertRaises(policy.PolicyError, msg=non_finite_expr):
                policy.PolicyStore(path=self.policy_path).get_config()

        inf_qweight_toml = textwrap.dedent(
            """\
            version = 2
            [providers.p1]
            enabled = true
            billing_mode = "flat"
            allow_models = ["*"]
            [roles.coding]
            default_agent = "build"
            quota_penalty_weight = inf
            """
        )
        self.write_policy(inf_qweight_toml)
        with self.assertRaises(policy.PolicyError):
            policy.PolicyStore(path=self.policy_path).get_config()


class ExternalizedSlugsAndPolicyConfigTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify OPENCODE_MCP_AA_SLUGS_FILE overrides, submodule re-exports, and example/live TOMLs."""

    def test_externalized_aa_slug_overrides_json_toml_missing_and_malformed(self) -> None:
        baseline = dict(aa_sync.KNOWN_SLUG_OVERRIDES)
        json_slugs = os.path.join(self.tmpdir.name, "slugs.json")
        with open(json_slugs, "w", encoding="utf-8") as fh:
            json.dump({"custom-model-x": "custom-aa-x", "glm-5.4": "glm-5-4-override"}, fh)
        self.set_env("OPENCODE_MCP_AA_SLUGS_FILE", json_slugs)

        self.assertEqual(aa_sync.resolve_aa_slug("alibaba-token-plan/custom-model-x"), "custom-aa-x")
        self.assertEqual(aa_sync.resolve_aa_slug("alibaba-token-plan/glm-5.4"), "glm-5-4-override")
        self.assertEqual(aa_sync.KNOWN_SLUG_OVERRIDES, baseline)

        # TOML format with [slugs] wrapper also merges cleanly
        toml_slugs = os.path.join(self.tmpdir.name, "slugs.toml")
        with open(toml_slugs, "w", encoding="utf-8") as fh:
            fh.write('[slugs]\n"custom-toml-y" = "aa-toml-y"\n')
        self.set_env("OPENCODE_MCP_AA_SLUGS_FILE", toml_slugs)
        self.assertEqual(aa_sync.resolve_aa_slug("opencode/custom-toml-y"), "aa-toml-y")

        # Missing file falls back gracefully with warning logged
        warnings_seen: list[tuple[str, str]] = []

        class _CaptureLogger:
            def log(self, level: str, msg: str) -> None:
                warnings_seen.append((level, msg))

        self.set_env("OPENCODE_MCP_AA_SLUGS_FILE", os.path.join(self.tmpdir.name, "missing.json"))
        fallback = aa_sync.load_slug_overrides(logger=_CaptureLogger())
        self.assertEqual(fallback, baseline)
        self.assertTrue(warnings_seen and warnings_seen[0][0] == "WARN")

        # Malformed override file raises AASyncError cleanly
        bad_json = os.path.join(self.tmpdir.name, "bad_slugs.json")
        with open(bad_json, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        self.set_env("OPENCODE_MCP_AA_SLUGS_FILE", bad_json)
        with self.assertRaises(aa_sync.AASyncError) as ctx_bad:
            aa_sync.load_slug_overrides()
        self.assertEqual(ctx_bad.exception.details.get("code"), "invalid_slug_overrides")

    def test_example_and_live_routing_policies_load_softmax_with_zero_warnings(self) -> None:
        ex_cfg = policy.PolicyStore(path=EXAMPLE_POLICY_PATH).get_config()
        self.assertEqual(ex_cfg.warnings, ())
        self.assertEqual(ex_cfg.defaults.diversity_sampling_mode, "softmax")
        self.assertEqual(ex_cfg.defaults.softmax_temperature, 50.0)
        self.assertEqual(ex_cfg.security.protected_paths, policy.MANDATORY_PROTECTED_PATHS)

        live_path = os.path.expanduser("~/.config/opencode-mcp/routing_policy.toml")
        if os.environ.get("OPENCODE_MCP_RUN_LIVE_TESTS") == "1" and os.path.exists(live_path):
            live_cfg = policy.PolicyStore(path=live_path).get_config()
            self.assertEqual(live_cfg.warnings, ())
            self.assertEqual(live_cfg.defaults.diversity_sampling_mode, "softmax")
            self.assertEqual(live_cfg.defaults.softmax_temperature, 50.0)
            for mandatory in policy.MANDATORY_PROTECTED_PATHS:
                self.assertIn(mandatory, live_cfg.security.protected_paths)

    def test_policy_reexports_submodules_and_version(self) -> None:
        self.assertEqual(policy.__version__, version.VERSION)
        self.assertIs(policy.PolicyError, policy_models.PolicyError)
        self.assertIs(policy.PolicyStore, policy_parser.PolicyStore)
        self.assertIs(policy.classify_failure, policy_scoring.classify_failure)
        self.assertIs(policy.compute_diversity_probabilities, policy_scoring.compute_diversity_probabilities)
        for name in policy.__all__:
            self.assertTrue(hasattr(policy, name), f"Missing __all__ export {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

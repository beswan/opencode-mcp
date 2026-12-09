#!/usr/bin/env python3
"""Tests for opencode-mcp v0.6.2 policy hardening and AA benchmark sync reliability."""

from __future__ import annotations

import concurrent.futures
import json
import os
import textwrap
import threading
import time
import unittest
from unittest import mock

import aa_sync
import policy
from test_helpers import EXAMPLE_POLICY_PATH, IsolatedEnvMixin
import version


def _make_rsc_html(payload: str) -> str:
    return f"<script>self.__next_f.push([1,{json.dumps(payload)}])</script>"


def _sample_model_rsc(slug: str) -> str:
    model_obj = [
        {
            "id": f"id-{slug}",
            "slug": slug,
            "name": slug.upper(),
            "release": {"slug": slug, "name": slug.upper()},
            "intelligenceIndex": 40.0,
            "progressIndex": 320.0,
            "frontierCode20": 0.30,
            "terminalBench41": 0.40,
            "headline": {"outputSpeed": 120.0, "timeToFirstToken": 1.0},
        }
    ]
    return '"initialModels":' + json.dumps(model_obj)


class MandatoryProtectedPathsTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify mandatory credential/config protected paths cannot be bypassed by TOML."""

    def test_security_policy_default_matches_mandatory_paths(self) -> None:
        sec = policy.SecurityPolicy()
        self.assertEqual(sec.protected_paths, policy.MANDATORY_PROTECTED_PATHS)
        for expected in (
            "~/.config/opencode-mcp",
            "~/.gemini",
            "~/.config/opencode",
            "~/.local/share/opencode",
            "~/.config/gh",
            "~/.config/telegram-bridge/tokens",
            "~/.ssh",
            "~/.gnupg",
        ):
            self.assertIn(expected, sec.protected_paths)

    def test_toml_override_and_empty_still_enforce_mandatory_paths(self) -> None:
        for sec_block in (
            '[security]\nprotected_paths = ["~/.ssh"]\n',
            '[security]\nprotected_paths = []\n',
            "",
        ):
            toml_text = textwrap.dedent(
                f"""\
                version = 2

                {sec_block}
                [providers.p1]
                enabled = true
                billing_mode = "flat"
                allow_models = ["*"]
                """
            )
            self.write_policy(toml_text)
            cfg = policy.PolicyStore(path=self.policy_path).get_config()
            self.assertEqual(cfg.warnings, ())
            for req_path in policy.MANDATORY_PROTECTED_PATHS:
                self.assertIn(req_path, cfg.security.protected_paths)
            self.assertEqual(cfg.security.protected_paths.count("~/.ssh"), 1)

    def test_union_deduplicates_normalized_paths_and_gemini_config_redundancy(self) -> None:
        toml_text = textwrap.dedent(
            """\
            version = 2

            [security]
            protected_paths = [
              "~/.config/opencode-mcp",
              "~/.gemini/config",
              "~/.ssh/",
              "/var/custom-secrets/",
              "/var/custom-secrets/sub",
            ]

            [providers.p1]
            enabled = true
            billing_mode = "flat"
            allow_models = ["*"]
            """
        )
        self.write_policy(toml_text)
        cfg = policy.PolicyStore(path=self.policy_path).get_config()
        self.assertEqual(cfg.warnings, ())
        self.assertNotIn("~/.gemini/config", cfg.security.protected_paths)
        self.assertIn("~/.gemini", cfg.security.protected_paths)
        self.assertIn("/var/custom-secrets", cfg.security.protected_paths)
        self.assertNotIn("/var/custom-secrets/sub", cfg.security.protected_paths)
        self.assertEqual(cfg.security.protected_paths.count("~/.ssh"), 1)
        self.assertEqual(
            cfg.security.protected_paths,
            (*policy.MANDATORY_PROTECTED_PATHS, "/var/custom-secrets"),
        )


class ClassifyFailureWordBoundaryTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify HTTP status code word boundaries avoid numeric substring false positives."""

    def test_avoids_numeric_substring_false_positives(self) -> None:
        false_positive_samples = (
            "expected 2504 tokens",
            "retry in 4293ms",
            "listening on port 4010",
            "error code 4020",
            "processed 5000 items",
            "batch 5030 failed",
        )
        for msg in false_positive_samples:
            res = policy.classify_failure(
                {"tokens": {}, "errors": [{"type": "runtime", "message": msg}]},
                stderr_text="",
                returncode=1,
                duration_ms=100,
            )
            self.assertEqual(res["error_class"], "UNKNOWN", msg)
            self.assertFalse(res["retryable"], msg)
            self.assertIsNone(res["cooldown_scope"], msg)

    def test_classifies_real_http_status_codes(self) -> None:
        cases = (
            ("HTTP 401 from provider", "AUTH_INVALID", False, None),
            ("HTTP 402 payment issue", "QUOTA_EXHAUSTED", True, "provider"),
            ("status=429 retry later", "RATE_LIMITED", True, "provider"),
            ("HTTP 500 internal failure", "PROVIDER_UNAVAILABLE", True, "provider"),
            ("status: 502 from upstream", "PROVIDER_UNAVAILABLE", True, "provider"),
            ("upstream returned 503", "PROVIDER_UNAVAILABLE", True, "provider"),
            ("gateway error [504]", "PROVIDER_UNAVAILABLE", True, "provider"),
        )
        for msg, expected_class, expected_retry, expected_scope in cases:
            res = policy.classify_failure(
                {"tokens": {}, "errors": [{"type": "http", "message": msg}]},
                stderr_text="",
                returncode=1,
                duration_ms=100,
            )
            self.assertEqual(res["error_class"], expected_class, msg)
            self.assertEqual(res["retryable"], expected_retry, msg)
            self.assertEqual(res["cooldown_scope"], expected_scope, msg)


class UnknownKeyWarningsTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify unknown TOML keys warn across all subsections while example policy has zero warnings."""

    def test_example_policy_produces_zero_warnings(self) -> None:
        store = policy.PolicyStore(path=EXAMPLE_POLICY_PATH)
        cfg = store.get_config()
        self.assertEqual(cfg.warnings, ())
        st = store.status()
        self.assertEqual(st["status"], "ok")
        self.assertEqual(st["warnings"], [])

    def test_unknown_keys_warn_across_all_subsections(self) -> None:
        toml_text = textwrap.dedent(
            """\
            version = 2

            [extra_top]
            foo = 1

            [defaults]
            role = "coding"
            typo_default = true

            [lifecycle]
            rpc_handover_second = 150

            [security]
            allow_reserved_inspect = false
            extra_sec = "ignored"

            [providers.p1]
            enabled = true
            billing_mode = "flat"
            allow_models = ["*"]
            extra_prov = 42
            discount_windows = [
              { tz = "Asia/Seoul", start = "00:00", end = "06:00", bonus = 10, models = ["*"], extra_win = "bad" }
            ]

            [roles.coding]
            default_agent = "build"
            extra_role = "typo"

            [styles.concise]
            personality_blend = 0.7
            extra_style = 99

            [models."p1/m1"]
            enabled = true
            score = 60
            extra_model = "unused"
            """
        )
        self.write_policy(toml_text)
        store = policy.PolicyStore(path=self.policy_path)
        cfg = store.get_config()
        expected = [
            "Unknown top-level section ignored: extra_top",
            "Unknown key ignored in [defaults]: typo_default",
            "Unknown key ignored in [lifecycle]: rpc_handover_second",
            "Unknown key ignored in [security]: extra_sec",
            "Unknown key ignored in [providers.p1]: extra_prov",
            "Unknown key ignored in [providers.p1.discount_windows[0]]: extra_win",
            "Unknown key ignored in [roles.coding]: extra_role",
            "Unknown key ignored in [styles.concise]: extra_style",
            "Unknown key ignored in [models.p1/m1]: extra_model",
        ]
        for msg in expected:
            self.assertIn(msg, cfg.warnings)
        self.assertEqual(len(cfg.warnings), len(expected))
        self.assertEqual(store.status()["warnings"], expected)

    def test_infer_role_and_style_uses_clean_style_scoring(self) -> None:
        role, style = policy.infer_role_and_style(
            "Please summarize concisely with bullet points",
            {"text"},
            None,
            {"coding", "writing"},
            {"concise", "structured"},
        )
        self.assertEqual(role, "writing")
        self.assertIn(style, ("concise", "structured"))


class AASyncHardeningTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify v0.6.2 version headers, atomic temp writes, and sync_from_web total deadline."""

    def test_version_docstrings_and_user_agent(self) -> None:
        self.assertEqual(policy.__version__, version.VERSION)
        self.assertEqual(aa_sync.__version__, version.VERSION)
        self.assertIn("v0.6.2", policy.__doc__ or "")
        self.assertIn("v0.6.2", aa_sync.__doc__ or "")
        self.assertEqual(
            aa_sync.AA_USER_AGENT,
            f"opencode-mcp/{version.VERSION_NUM} (+https://artificialanalysis.ai)",
        )
        self.assertEqual(
            aa_sync.AA_USER_AGENT,
            "opencode-mcp/0.6.2 (+https://artificialanalysis.ai)",
        )

        captured_headers: dict[str, str] = {}

        class _FakeResp:
            status = 200

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def read(self) -> bytes:
                return _make_rsc_html(_sample_model_rsc("glm-5-4")).encode("utf-8")

        def _fake_urlopen(req, timeout=20):
            del timeout
            captured_headers.update(dict(req.header_items()))
            return _FakeResp()

        with mock.patch("aa_sync.urllib.request.urlopen", side_effect=_fake_urlopen):
            rsc = aa_sync.fetch_rsc_text("https://artificialanalysis.ai/models/glm-5-4", timeout=15)
        self.assertIn("initialModels", rsc)
        self.assertEqual(
            captured_headers.get("User-agent"),
            "opencode-mcp/0.6.2 (+https://artificialanalysis.ai)",
        )

    def test_concurrent_atomic_write_json_0600_and_failure_cleanup(self) -> None:
        target = os.path.join(self.state_dir, "aa_benchmarks.json")

        def _writer(idx: int) -> None:
            for step in range(5):
                aa_sync._atomic_write_json_0600(target, {"writer": idx, "step": step})

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(_writer, range(12)))

        self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)
        with open(target, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        self.assertIn("writer", loaded)
        leftovers = [f for f in os.listdir(self.state_dir) if ".tmp." in f]
        self.assertEqual(leftovers, [])

        # Failed write must unlink temp file and propagate exception
        with mock.patch("aa_sync.os.write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                aa_sync._atomic_write_json_0600(target, {"broken": True})
        leftovers_after_err = [f for f in os.listdir(self.state_dir) if ".tmp." in f]
        self.assertEqual(leftovers_after_err, [])

    def test_sync_from_web_total_timeout_with_custom_one_arg_fetcher(self) -> None:
        store = aa_sync.AABenchmarkStore(path=self.aa_cache_path)
        release_blocked = threading.Event()
        self.addCleanup(release_blocked.set)

        lb_rsc = '"releases":' + json.dumps([{"slug": "glm-5-4"}, {"slug": "qwen4-max"}, {"slug": "glm-5-3"}])
        pb_rsc = '"initialModels":[],"judgedPool":[]'
        ca_rsc = '"rows":[]'

        def _one_arg_mock_fetcher(url: str) -> str:
            if url.endswith("/leaderboards/models"):
                return lb_rsc
            if url.endswith("/evaluations/aa-personalitybench"):
                return pb_rsc
            if url.endswith("/agents/coding-agents"):
                return ca_rsc
            if url.endswith("/models/glm-5-4"):
                return _sample_model_rsc("glm-5-4")
            if url.endswith("/models/qwen4-max") or url.endswith("/models/glm-5-3"):
                release_blocked.wait(timeout=3.0)
                return _sample_model_rsc("qwen4-max")
            raise AssertionError(f"Unexpected URL: {url}")

        t0 = time.monotonic()
        summary = store.sync_from_web(
            [
                "alibaba-token-plan/glm-5.4",
                "alibaba-token-plan/qwen4-max",
                "alibaba-token-plan/glm-5.3",
            ],
            max_workers=2,
            fetcher=_one_arg_mock_fetcher,
            total_timeout_seconds=0.25,
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(summary["synced_count"], 1)
        self.assertEqual(len(summary["errors"]), 2)
        self.assertTrue(any("qwen4-max" in err and "timeout" in err.lower() for err in summary["errors"]))
        self.assertTrue(any("glm-5-3" in err and "timeout" in err.lower() for err in summary["errors"]))
        self.assertEqual(os.stat(self.aa_cache_path).st_mode & 0o777, 0o600)

        # Deadline already expired before leaderboard raises AASyncError cleanly
        with self.assertRaises(aa_sync.AASyncError) as ctx_exp:
            store.sync_from_web(
                ["alibaba-token-plan/glm-5.4"],
                fetcher=_one_arg_mock_fetcher,
                total_timeout_seconds=0.0,
            )
        self.assertEqual(ctx_exp.exception.details.get("code"), "sync_timeout")

        # Deadline expires during leaderboard -> personalitybench, coding_agents, and models record timeout errors
        def _slow_lb_fetcher(url: str) -> str:
            if url.endswith("/leaderboards/models"):
                time.sleep(0.12)
                return lb_rsc
            raise AssertionError(f"Should not fetch {url} after deadline expired")

        late_summary = store.sync_from_web(
            ["alibaba-token-plan/glm-5.4"],
            fetcher=_slow_lb_fetcher,
            total_timeout_seconds=0.06,
        )
        self.assertEqual(late_summary["synced_count"], 0)
        self.assertTrue(any("personalitybench" in e and "timeout" in e.lower() for e in late_summary["errors"]))
        self.assertTrue(any("coding_agents" in e and "timeout" in e.lower() for e in late_summary["errors"]))
        self.assertTrue(any("glm-5-4" in e and "timeout" in e.lower() for e in late_summary["errors"]))

    def test_sync_from_web_default_fetcher_clamps_per_request_timeout(self) -> None:
        store = aa_sync.AABenchmarkStore(path=self.aa_cache_path)
        seen_timeouts: list[int] = []

        lb_rsc = '"releases":' + json.dumps([{"slug": "glm-5-4"}])
        pb_rsc = '"initialModels":[],"judgedPool":[]'
        ca_rsc = '"rows":[]'

        def _fake_fetch_rsc_text(url: str, timeout: int = 20) -> str:
            seen_timeouts.append(timeout)
            if url.endswith("/leaderboards/models"):
                return lb_rsc
            if url.endswith("/evaluations/aa-personalitybench"):
                return pb_rsc
            if url.endswith("/agents/coding-agents"):
                return ca_rsc
            if url.endswith("/models/glm-5-4"):
                return _sample_model_rsc("glm-5-4")
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch("aa_sync.fetch_rsc_text", side_effect=_fake_fetch_rsc_text):
            res = store.sync_from_web(["alibaba-token-plan/glm-5.4"], total_timeout_seconds=10.0)
        self.assertEqual(res["synced_count"], 1)
        self.assertEqual(len(seen_timeouts), 4)
        self.assertTrue(all(2 <= t <= 10 for t in seen_timeouts), seen_timeouts)

        seen_timeouts.clear()
        with mock.patch("aa_sync.fetch_rsc_text", side_effect=_fake_fetch_rsc_text):
            res_short = store.sync_from_web(["alibaba-token-plan/glm-5.4"], total_timeout_seconds=0.8)
        self.assertEqual(res_short["synced_count"], 1)
        self.assertEqual(seen_timeouts, [2, 2, 2, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)

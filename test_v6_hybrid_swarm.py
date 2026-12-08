#!/usr/bin/env python3
"""Tests for opencode-mcp v0.6.0 Hybrid Swarm Hub controls, day-aware discounts,
parallel build worktree guard, background 0-token auto-fallback, diff, cleanup, and compact polling."""

from __future__ import annotations

import datetime
import json
import os
import stat
import subprocess
import tempfile
import textwrap
import time
import unittest
from zoneinfo import ZoneInfo

import aa_sync
import policy
import server


def _init_temp_git_repo(repo_dir: str) -> str:
    os.makedirs(repo_dir, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", repo_dir], check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", repo_dir, "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", repo_dir, "config", "user.name", "Test User"], check=True, capture_output=True)
    readme = os.path.join(repo_dir, "README.md")
    with open(readme, "w", encoding="utf-8") as fh:
        fh.write("hello\n")
    subprocess.run(["git", "-C", repo_dir, "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", repo_dir, "commit", "-m", "initial"], check=True, capture_output=True)
    head = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return head.stdout.strip()


def _zai_alibaba_catalog() -> list[policy.CatalogModel]:
    return [
        policy.CatalogModel(
            provider_id="zai-coding-plan",
            model_id="glm-5.4",
            model_key="zai-coding-plan/glm-5.4",
            family="glm",
            variants=("none", "low", "high", "max"),
            input_modalities=("text", "image", "video"),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="zai-coding-plan",
            model_id="glm-5.3-flash",
            model_key="zai-coding-plan/glm-5.3-flash",
            family="glm-flash",
            variants=("none", "low", "high"),
            input_modalities=("text",),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="glm-5.4",
            model_key="alibaba-token-plan/glm-5.4",
            family="glm",
            variants=("none", "low", "high", "max"),
            input_modalities=("text", "image", "video"),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="qwen4-max",
            model_key="alibaba-token-plan/qwen4-max",
            family="qwen-max",
            variants=("none", "low", "high", "xhigh"),
            input_modalities=("text", "image", "video", "pdf"),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="alibaba-token-plan",
            model_id="deepseek-v4.1-flash-1017",
            model_key="alibaba-token-plan/deepseek-v4.1-flash-1017",
            family="deepseek-flash",
            variants=("none", "low", "high", "max"),
            input_modalities=("text", "image"),
            context_limit=1000000,
            enabled=True,
            has_api_metadata=True,
        ),
        policy.CatalogModel(
            provider_id="deepseek",
            model_id="deepseek-v4-pro",
            model_key="deepseek/deepseek-v4-pro",
            family="deepseek-pro",
            variants=("none", "high"),
            input_modalities=("text",),
            context_limit=128000,
            enabled=True,
            has_api_metadata=True,
        ),
    ]


class PolicyV6RoutingAndDiscountsTests(unittest.TestCase):
    """Test weekday/weekend DiscountWindow, tier overrides, and provider/exclude_providers filters."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        example_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml")
        with open(example_path, "r", encoding="utf-8") as src:
            toml_text = src.read()
        # Enable zai-coding-plan in isolated test policy
        toml_text = toml_text.replace(
            '[providers."zai-coding-plan"]\n# Z.ai Coding Plan 구독 후 `opencode auth login` 완료 시 enabled = true 로 전환하세요.\nenabled = false',
            '[providers."zai-coding-plan"]\nenabled = true',
        )
        with open(self.policy_path, "w", encoding="utf-8") as dst:
            dst.write(toml_text)
        os.chmod(self.policy_path, 0o600)

        self.store = policy.PolicyStore(path=self.policy_path)
        self.catalog = _zai_alibaba_catalog()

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

        self.cooldowns = policy.RuntimeCooldownStore()
        self.aa_store = aa_sync.AABenchmarkStore(path=os.path.join(self.tmpdir.name, "aa.json"))
        self.router = policy.PolicyRouter(
            self.store, _StubCatalog(self.catalog), _StubUsage(), self.cooldowns, aa_store=self.aa_store
        )
        self.kst = ZoneInfo("Asia/Seoul")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_zai_kst_weekday_and_weekend_discount_boundaries(self) -> None:
        # 2026-12-07 is Monday in KST
        cases = [
            (datetime.datetime(2026, 12, 7, 14, 59, tzinfo=self.kst), True, "Mon 14:59 KST"),
            (datetime.datetime(2026, 12, 7, 15, 0, tzinfo=self.kst), False, "Mon 15:00 KST"),
            (datetime.datetime(2026, 12, 7, 18, 59, tzinfo=self.kst), False, "Mon 18:59 KST"),
            (datetime.datetime(2026, 12, 7, 19, 0, tzinfo=self.kst), True, "Mon 19:00 KST"),
            (datetime.datetime(2026, 12, 12, 16, 0, tzinfo=self.kst), True, "Sat 16:00 KST"),
            (datetime.datetime(2026, 12, 13, 16, 0, tzinfo=self.kst), True, "Sun 16:00 KST"),
        ]
        cfg = self.store.get_config()
        for dt_kst, expected_active, label in cases:
            dt_utc = dt_kst.astimezone(datetime.timezone.utc)
            sel = self.router.select(
                role="coding", provider="zai-coding-plan", now_utc=dt_utc, deterministic=True
            )
            discounts = policy.active_provider_discounts(cfg, dt_utc)
            if expected_active:
                self.assertEqual(sel["breakdown"]["night_bonus"], 80, label)
                self.assertTrue(sel["discount_label"], label)
                self.assertIn("zai-coding-plan", discounts, label)
            else:
                self.assertEqual(sel["breakdown"]["night_bonus"], 0, label)
                self.assertEqual(sel["discount_label"], "", label)
                self.assertNotIn("zai-coding-plan", discounts, label)

        # Backward compat: DiscountWindow without `days` defaults to all days (0..6)
        legacy_win = policy.DiscountWindow(
            tz="Asia/Seoul", start_minutes=23 * 60, end_minutes=9 * 60, bonus=60, models=("*",)
        )
        self.assertEqual(legacy_win.days, (0, 1, 2, 3, 4, 5, 6))
        self.assertTrue(
            policy._is_discount_window_active(
                legacy_win, datetime.datetime(2026, 12, 12, 1, 0, tzinfo=self.kst).astimezone(datetime.timezone.utc)
            )
        )

    def test_tier_heavy_overrides_cohort_and_tier_lightweight_forces_light(self) -> None:
        day_utc = datetime.datetime(2026, 12, 7, 15, 30, tzinfo=self.kst).astimezone(datetime.timezone.utc)
        # With cohort_total_before=1, cohort_lightweight_before=0, tier="auto" enforces lightweight
        auto_sel = self.router.select(
            role="coding",
            tier="auto",
            cohort_total_before=1,
            cohort_lightweight_before=0,
            now_utc=day_utc,
        )
        self.assertTrue(auto_sel["lightweight"])
        self.assertTrue(auto_sel["lightweight_quota_applied"])

        # tier="heavy" overrides cohort rule to pick heavy reasoning model
        heavy_sel = self.router.select(
            role="coding",
            tier="heavy",
            cohort_total_before=1,
            cohort_lightweight_before=0,
            now_utc=day_utc,
        )
        self.assertFalse(heavy_sel["lightweight"])
        self.assertFalse(heavy_sel["lightweight_quota_applied"])
        self.assertEqual(heavy_sel["tier_requested"], "heavy")

        # tier="lightweight" forces lightweight even for a single agent
        light_sel = self.router.select(
            role="coding",
            tier="lightweight",
            cohort_total_before=0,
            cohort_lightweight_before=0,
            now_utc=day_utc,
        )
        self.assertTrue(light_sel["lightweight"])
        self.assertEqual(light_sel["tier_requested"], "lightweight")

    def test_provider_and_exclude_providers_do_not_trigger_payg_gate(self) -> None:
        day_utc = datetime.datetime(2026, 12, 7, 15, 30, tzinfo=self.kst).astimezone(datetime.timezone.utc)
        # Filter to alibaba-token-plan
        ali_sel = self.router.select(role="coding", provider="alibaba-token-plan", now_utc=day_utc)
        self.assertEqual(ali_sel["provider_id"], "alibaba-token-plan")

        # Exclude alibaba-token-plan -> picks zai-coding-plan
        no_ali = self.router.select(role="coding", exclude_providers=["alibaba-token-plan"], now_utc=day_utc)
        self.assertEqual(no_ali["provider_id"], "zai-coding-plan")

        # Bare model name respects provider filter
        bare_ali = self.router.select(requested_model="glm-5.4", provider="alibaba-token-plan", now_utc=day_utc)
        self.assertEqual(bare_ali["base_model"], "alibaba-token-plan/glm-5.4")

        # Explicit model mismatching provider raises provider_mismatch
        with self.assertRaises(policy.PolicyError) as ctx_mm:
            self.router.select(
                requested_model="alibaba-token-plan/glm-5.4", provider="zai-coding-plan", now_utc=day_utc
            )
        self.assertEqual(ctx_mm.exception.details["code"], "provider_mismatch")

        # Nonexistent provider raises no_eligible_model, NOT plan_exhausted PAYG confirmation!
        with self.assertRaises(policy.PolicyError) as ctx_none:
            self.router.select(role="coding", provider="nonexistent-provider", allow_payg=False, now_utc=day_utc)
        self.assertEqual(ctx_none.exception.details["code"], "no_eligible_model")


class HybridSwarmWorkersAndGuardTests(unittest.TestCase):
    """Test parallel build worktree guard, background 0-token auto-fallback, diff, cleanup, and compact."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.policy_path = os.path.join(self.tmpdir.name, "routing_policy.toml")
        self.state_dir = os.path.join(self.tmpdir.name, "state")
        self.repo_dir = os.path.join(self.tmpdir.name, "repo")
        self.base_commit = _init_temp_git_repo(self.repo_dir)
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")
        self.call_log = os.path.join(self.tmpdir.name, "calls.log")

        example_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_policy.example.toml")
        with open(example_path, "r", encoding="utf-8") as src:
            toml_text = src.read()
        toml_text = toml_text.replace(
            '[providers."zai-coding-plan"]\n# Z.ai Coding Plan 구독 후 `opencode auth login` 완료 시 enabled = true 로 전환하세요.\nenabled = false',
            '[providers."zai-coding-plan"]\nenabled = true',
        )
        with open(self.policy_path, "w", encoding="utf-8") as dst:
            dst.write(toml_text)
        os.chmod(self.policy_path, 0o600)

        mock_code = textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, os, subprocess, sys, time

            CALL_LOG = {self.call_log!r}
            REPO_DIR = {self.repo_dir!r}
            args = sys.argv[1:]

            if args == ["models"]:
                print("zai-coding-plan/glm-5.4")
                print("zai-coding-plan/glm-5.3-flash")
                print("alibaba-token-plan/glm-5.4")
                print("alibaba-token-plan/qwen4-max")
                print("alibaba-token-plan/deepseek-v4.1-flash-1017")
                sys.exit(0)

            if args and args[0] == "run":
                model = ""
                if "--model" in args:
                    model = args[args.index("--model") + 1]
                wt_name = ""
                has_wt = False
                for a in args:
                    if a == "--worktree":
                        has_wt = True
                    elif a.startswith("--worktree="):
                        has_wt = True
                        wt_name = a.split("=", 1)[1]
                prompt = args[-1]
                with open(CALL_LOG, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({{"model": model, "has_wt": has_wt, "wt_name": wt_name, "prompt": prompt[:60]}}) + "\\n")

                # Simulate 0-token immediate 429 rate limit for zai-coding-plan when FALLBACK_TEST is in prompt
                if "FALLBACK_TEST" in prompt and model.startswith("zai-coding-plan/"):
                    print(json.dumps({{"type": "error", "error": {{"type": "rate_limit", "message": "429 too many requests"}}}}), flush=True)
                    sys.exit(1)

                sid = "ses_v6_" + os.path.basename(os.getcwd())
                if "SLOW_HOLD" in prompt:
                    print(json.dumps({{"type": "step_start", "sessionID": sid, "part": {{"type": "step-start"}}}}), flush=True)
                    time.sleep(1.2)
                    print(json.dumps({{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": "SLOW_COMPLETE_LONG_BODY " + ("x" * 300)}}}}), flush=True)
                    print(json.dumps({{"type": "step_finish", "sessionID": sid, "part": {{"type": "step-finish", "reason": "stop"}}, "tokens": {{"input": 10, "output": 5}}}}), flush=True)
                    sys.exit(0)

                if has_wt and wt_name:
                    wt_dir = os.path.join(os.path.dirname(REPO_DIR), "wt_" + wt_name)
                    if not os.path.exists(wt_dir):
                        subprocess.run(
                            ["git", "-C", REPO_DIR, "worktree", "add", "-b", wt_name, wt_dir, "HEAD"],
                            check=True,
                            capture_output=True,
                        )
                    target_file = os.path.join(wt_dir, "README.md")
                    with open(target_file, "a", encoding="utf-8") as tfh:
                        tfh.write(f"edited by {{wt_name}}\\n")
                    if "DIRTY_WT" not in prompt:
                        subprocess.run(["git", "-C", wt_dir, "add", "README.md"], check=True, capture_output=True)
                        subprocess.run(["git", "-C", wt_dir, "commit", "-m", "worker change"], check=True, capture_output=True)
                        extra_file = os.path.join(wt_dir, "new_note.txt")
                        if "WITH_UNTRACKED" in prompt:
                            with open(extra_file, "w", encoding="utf-8") as efh:
                                efh.write("untracked token Bearer secret123456789012\\n")

                print(json.dumps({{"type": "step_start", "sessionID": sid, "part": {{"type": "step-start"}}}}), flush=True)
                print(json.dumps({{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": f"OK model={{model}}"}}}}), flush=True)
                print(json.dumps({{"type": "step_finish", "sessionID": sid, "part": {{"type": "step-finish", "reason": "stop"}}, "tokens": {{"input": 120, "output": 45}}}}), flush=True)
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

    def _new_handlers(self) -> server.ToolHandlers:
        return server.ToolHandlers(server.OpenCodeRunner(), server.SessionLockRegistry())

    def test_parallel_build_worktree_guard_and_readonly_allowed(self) -> None:
        h = self._new_handlers()
        try:
            # 1) Grouped build inside git repo without worktree=true must fail
            with self.assertRaises(server.OpenCodeExecutionError) as ctx_grp:
                h.handle_run(
                    {
                        "prompt": "Implement module A",
                        "agent": "build",
                        "group": "swarm-1",
                        "directory": self.repo_dir,
                    },
                    server.InFlightRequest(1),
                )
            self.assertEqual(ctx_grp.exception.details["code"], "worktree_required_for_parallel_build")

            # 2) Read-only `plan` in a group without worktree=true is allowed
            plan_res = h.handle_run(
                {
                    "prompt": "Analyze module A",
                    "agent": "plan",
                    "group": "swarm-1",
                    "directory": self.repo_dir,
                },
                server.InFlightRequest(2),
            )
            self.assertEqual(plan_res["structured"]["agent"], "plan")

            # 3) Concurrent ungrouped build while another worker is running in same repo without worktree=true must fail
            bg_first = h.handle_run(
                {
                    "prompt": "SLOW_HOLD primary",
                    "agent": "build",
                    "directory": self.repo_dir,
                    "run_in_background": True,
                },
                server.InFlightRequest(3),
            )
            wid_first = bg_first["structured"]["worker_id"]
            with self.assertRaises(server.OpenCodeExecutionError) as ctx_conc:
                h.handle_run(
                    {
                        "prompt": "Second build without worktree",
                        "agent": "build",
                        "directory": self.repo_dir,
                    },
                    server.InFlightRequest(4),
                )
            self.assertEqual(ctx_conc.exception.details["code"], "worktree_required_for_parallel_build")

            # 4) Explicit allow_shared_working_tree=true overrides guard
            override_res = h.handle_run(
                {
                    "prompt": "Quick shared edit",
                    "agent": "build",
                    "directory": self.repo_dir,
                    "allow_shared_working_tree": True,
                },
                server.InFlightRequest(5),
            )
            self.assertEqual(override_res["structured"]["status"], "completed")

            h.handle_opencode_workers({"action": "wait", "worker_id": wid_first, "wait_seconds": 10}, server.InFlightRequest(6))
        finally:
            h.workers.shutdown()

    def test_background_auto_fallback_preserves_worker_id_and_worktree(self) -> None:
        h = self._new_handlers()
        try:
            started = h.handle_run(
                {
                    "prompt": "FALLBACK_TEST implement feature",
                    "role": "coding",
                    "model": "zai-coding-plan/glm-5.4",
                    "tier": "heavy",
                    "group": "fb-grp",
                    "worktree": True,
                    "worktree_name": "fb-feat",
                    "run_in_background": True,
                    "auto_fallback": True,
                    "directory": self.repo_dir,
                },
                server.InFlightRequest(1),
            )
            wid = started["structured"]["worker_id"]
            waited = h.handle_opencode_workers(
                {"action": "wait", "worker_id": wid, "wait_seconds": 15},
                server.InFlightRequest(2),
            )
            w = waited["structured"]["workers"][0]
            self.assertEqual(w["state"], "DONE")
            self.assertFalse(w["provider_id"].startswith("zai-coding-plan"))
            self.assertEqual(w["provider_id"], "alibaba-token-plan")
            self.assertEqual(len(w["fallback_history"]), 1)
            self.assertEqual(w["fallback_history"][0]["model"], "zai-coding-plan/glm-5.4")
            self.assertEqual(w["fallback_history"][0]["error_class"], "RATE_LIMITED")
            self.assertEqual(w["worktree_branch"], "fb-feat")
            self.assertTrue(os.path.isdir(w["worktree_directory"]))

            # Verify fallback launch preserved --worktree=fb-feat
            with open(self.call_log, encoding="utf-8") as fh:
                calls = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(calls), 2)
            self.assertTrue(calls[1]["has_wt"])
            self.assertEqual(calls[1]["wt_name"], "fb-feat")

            # Clean up before merging: removes clean worktree, keeps unmerged branch with warning
            clean_unmerged = h.handle_opencode_workers(
                {"action": "cleanup", "worker_id": wid},
                server.InFlightRequest(3),
            )
            self.assertTrue(clean_unmerged["structured"]["worktree_removed"])
            self.assertFalse(clean_unmerged["structured"]["branch_deleted"])
            self.assertTrue(clean_unmerged["structured"]["branch_warning"])

            # Once merged into main, cleanup (idempotent on worktree) deletes the merged branch cleanly
            subprocess.run(["git", "-C", self.repo_dir, "merge", "--no-edit", "fb-feat"], check=True, capture_output=True)
            clean_merged = h.handle_opencode_workers(
                {"action": "cleanup", "worker_id": wid},
                server.InFlightRequest(4),
            )
            self.assertTrue(clean_merged["structured"]["already_absent"])
            self.assertTrue(clean_merged["structured"]["branch_deleted"])
        finally:
            h.workers.shutdown()

    def test_diff_cleanup_and_compact_only_completed(self) -> None:
        h = self._new_handlers()
        try:
            # 1) Worker with committed edit + untracked file
            w_clean_run = h.handle_run(
                {
                    "prompt": "WITH_UNTRACKED implement module",
                    "agent": "build",
                    "group": "diff-grp",
                    "worktree": True,
                    "worktree_name": "wt-clean",
                    "run_in_background": True,
                    "directory": self.repo_dir,
                },
                server.InFlightRequest(1),
            )
            wid_clean = w_clean_run["structured"]["worker_id"]

            # 2) Slower worker in same group to test compact + only_completed
            w_slow_run = h.handle_run(
                {
                    "prompt": "SLOW_HOLD waiting",
                    "agent": "plan",
                    "group": "diff-grp",
                    "run_in_background": True,
                    "directory": self.repo_dir,
                },
                server.InFlightRequest(2),
            )
            wid_slow = w_slow_run["structured"]["worker_id"]

            wait_any = h.handle_opencode_workers(
                {
                    "action": "wait",
                    "group": "diff-grp",
                    "wait_mode": "any",
                    "wait_seconds": 10,
                    "compact": True,
                    "only_completed": True,
                },
                server.InFlightRequest(3),
            )
            st_any = wait_any["structured"]
            self.assertTrue(st_any["compact"])
            self.assertTrue(st_any["only_completed"])
            self.assertEqual(st_any["total_targets"], 2)
            self.assertEqual(len(st_any["workers"]), 1)
            self.assertEqual(st_any["workers"][0]["worker_id"], wid_clean)
            self.assertNotIn("text", st_any["workers"][0])

            # Inspect diff on wid_clean
            diff_res = h.handle_opencode_workers(
                {"action": "diff", "worker_id": wid_clean, "max_chars": 8000},
                server.InFlightRequest(4),
            )
            d = diff_res["structured"]
            self.assertEqual(d["worktree_branch"], "wt-clean")
            self.assertEqual(d["base_commit"], self.base_commit)
            self.assertIn("README.md", d["stat"])
            self.assertIn("edited by wt-clean", d["patch"])
            self.assertIn("new_note.txt", d["untracked_files"])
            self.assertEqual(d["git_summary"]["ahead_commits"], 1)

            # Dirty worktree blocks cleanup without force=true, succeeds with force=true
            with self.assertRaises(server.OpenCodeExecutionError) as ctx_dirty:
                h.handle_opencode_workers(
                    {"action": "cleanup", "worker_id": wid_clean, "force": False},
                    server.InFlightRequest(5),
                )
            self.assertEqual(ctx_dirty.exception.details["code"], "worktree_dirty")

            forced_clean = h.handle_opencode_workers(
                {"action": "cleanup", "worker_id": wid_clean, "force": True, "delete_branch": True},
                server.InFlightRequest(6),
            )
            self.assertTrue(forced_clean["structured"]["worktree_removed"])
            self.assertTrue(forced_clean["structured"]["branch_deleted"])
            self.assertFalse(os.path.exists(forced_clean["structured"]["worktree_directory"]))

            # Wait for slow worker with compact=true -> text body remains concise
            wait_all = h.handle_opencode_workers(
                {"action": "wait", "worker_id": wid_slow, "wait_seconds": 10, "compact": True},
                server.InFlightRequest(7),
            )
            self.assertNotIn("SLOW_COMPLETE_LONG_BODY", wait_all["text"])
            self.assertEqual(wait_all["structured"]["pending_count"], 0)
        finally:
            h.workers.shutdown()

    def test_live_routing_policy_and_schema_integrity(self) -> None:
        live_path = os.path.expanduser("~/.config/opencode-mcp/routing_policy.toml")
        if os.path.exists(live_path):
            cfg = policy.PolicyStore(path=live_path).get_config()
            self.assertEqual(cfg.version, 2)
            self.assertEqual(cfg.warnings, ())
            self.assertIn("zai-coding-plan", cfg.providers)
            self.assertIsInstance(cfg.providers["zai-coding-plan"].enabled, bool)
            self.assertTrue(cfg.roles["writing"].diversify_by_default)
            self.assertIn("alibaba-token-plan/glm-5.4", cfg.models)
            self.assertIn("zai-coding-plan/glm-5.4", cfg.models)
            self.assertEqual(cfg.lifecycle.max_background_workers, 6)
            self.assertEqual(cfg.lifecycle.max_active_processes, 8)
        self.assertEqual(server.SERVER_VERSION, "v0.6.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)

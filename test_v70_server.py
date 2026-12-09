#!/usr/bin/env python3
"""Tests for opencode-mcp v0.7.0 disk caches, archived sessions, wait pool, env overrides, and CLI smoke."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest

import server
import server_adapters
import version
from test_helpers import IsolatedEnvMixin, REPO_ROOT, isolated_env


class ServerV70Tests(IsolatedEnvMixin, unittest.TestCase):
    """Verify v0.7.0 server adapters, archived sessions, wait pool isolation, and overrides."""

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = os.path.join(self.tmpdir.name, "workspace")
        os.makedirs(self.work_dir, exist_ok=True)
        self.bin_dir = os.path.join(self.tmpdir.name, "bin_a")
        os.makedirs(self.bin_dir, exist_ok=True)
        self.cli_trace = os.path.join(self.tmpdir.name, "cli_trace.jsonl")
        self.api_mode_file = os.path.join(self.tmpdir.name, "api_mode.txt")
        self.mock_bin = os.path.join(self.bin_dir, "opencode")
        self._write_mock_opencode(self.mock_bin, model_name="alibaba-token-plan/qwen4-max", rolling_pct=12.5)
        self.set_env("OPENCODE_BIN", self.mock_bin)

    def _write_mock_opencode(self, path: str, *, model_name: str, rolling_pct: float) -> None:
        script = textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, os, sys

            TRACE = {self.cli_trace!r}
            API_MODE_FILE = {self.api_mode_file!r}
            WORK_DIR = {self.work_dir!r}
            args = sys.argv[1:]
            with open(TRACE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(args) + "\\n")

            api_mode = "ok"
            if os.path.exists(API_MODE_FILE):
                with open(API_MODE_FILE, encoding="utf-8") as fh:
                    api_mode = fh.read().strip() or "ok"

            if args == ["api", "GET", "/api/model"]:
                pid, mid = {model_name!r}.split("/", 1)
                print(json.dumps({{
                    "data": [{{
                        "providerID": pid,
                        "id": mid,
                        "family": "qwen",
                        "variants": [{{"id": "low"}}, {{"id": "high"}}],
                        "capabilities": {{"input": ["text"]}},
                        "limit": {{"context": 128000}},
                        "enabled": True,
                        "status": "active",
                    }}]
                }}))
                sys.exit(0)

            if args == ["api", "GET", "/api/experimental/usage/limits"]:
                print(json.dumps({{
                    "data": {{
                        "go": {{
                            "rolling": {{"percent": {rolling_pct!r}, "limited": False, "resetsAt": 1800000000000}},
                            "weekly": {{"percent": 20.0, "limited": False}},
                            "monthly": {{"percent": 5.0, "limited": False}},
                        }}
                    }}
                }}))
                sys.exit(0)

            if args == ["api", "GET", "/api/session"]:
                if api_mode == "fail":
                    sys.stderr.write("api unsupported\\n")
                    sys.exit(1)
                if api_mode == "bad_json":
                    print("not json")
                    sys.exit(0)
                if api_mode == "empty":
                    print(json.dumps({{"data": []}}))
                    sys.exit(0)
                print(json.dumps({{
                    "data": [
                        {{
                            "id": "ses_active_1",
                            "title": "Active Session",
                            "location": {{"directory": WORK_DIR}},
                            "time": {{"created": 1000, "updated": 1500}},
                        }},
                        {{
                            "id": "ses_archived_2",
                            "title": "Archived Subdir Session",
                            "location": {{"directory": os.path.join(WORK_DIR, "sub")}},
                            "time": {{"created": 2000, "updated": 3000, "archived": 1700000100}},
                        }},
                        {{
                            "id": "ses_other_project",
                            "title": "Other Dir",
                            "location": {{"directory": "/tmp/completely-unrelated-project"}},
                            "time": {{"created": 9000, "updated": 9500}},
                        }},
                    ]
                }}))
                sys.exit(0)

            if args[:2] == ["session", "list"]:
                print(json.dumps([
                    {{"id": "ses_cli_only", "title": "CLI Listed", "directory": WORK_DIR, "updated": 1200, "created": 1100}}
                ]))
                sys.exit(0)

            if args == ["models"]:
                print({model_name!r})
                sys.exit(0)

            if args and args[0] == "run":
                print(json.dumps({{"type": "text", "sessionID": "ses_v70_run", "part": {{"type": "text", "text": "ok"}}}}))
                sys.exit(0)

            sys.exit(0)
            """
        )
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(script)
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)

    def _read_trace(self) -> list[list[str]]:
        if not os.path.exists(self.cli_trace):
            return []
        with open(self.cli_trace, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_catalog_and_usage_disk_caches_hit_bypass_and_invalidate(self) -> None:
        runner = server.OpenCodeRunner()
        cat1 = server_adapters.ModelCatalogAdapter(runner.run_cmd, runner.resolve_binary)
        models1, src1 = cat1.get_catalog()
        self.assertEqual(src1, "api")
        self.assertEqual([m.model_key for m in models1], ["alibaba-token-plan/qwen4-max"])

        cat_cache_file = os.path.join(self.state_dir, "catalog_cache.json")
        self.assertTrue(os.path.exists(cat_cache_file))
        self.assertEqual(stat.S_IMODE(os.stat(cat_cache_file).st_mode), 0o600)

        # Fresh instance hits disk cache without spawning CLI
        cat2 = server_adapters.ModelCatalogAdapter(runner.run_cmd, runner.resolve_binary)
        models2, src2 = cat2.get_catalog()
        self.assertEqual(src2, "api")
        self.assertEqual([m.model_key for m in models2], ["alibaba-token-plan/qwen4-max"])
        self.assertEqual(len([c for c in self._read_trace() if c == ["api", "GET", "/api/model"]]), 1)

        # refresh=True bypasses disk and memory cache
        cat2.get_catalog(refresh=True)
        self.assertEqual(len([c for c in self._read_trace() if c == ["api", "GET", "/api/model"]]), 2)

        # UsageAdapter disk cache hit + refresh bypass
        usage1 = server_adapters.UsageAdapter(runner.run_cmd, runner.resolve_binary)
        snap1 = usage1.get_go_usage()
        self.assertTrue(snap1.available)
        self.assertEqual(snap1.rolling_percent, 12.5)
        usage_cache_file = os.path.join(self.state_dir, "usage_cache.json")
        self.assertTrue(os.path.exists(usage_cache_file))
        self.assertEqual(stat.S_IMODE(os.stat(usage_cache_file).st_mode), 0o600)

        usage2 = server_adapters.UsageAdapter(runner.run_cmd, runner.resolve_binary)
        snap2 = usage2.get_go_usage()
        self.assertEqual(snap2.rolling_percent, 12.5)
        self.assertEqual(snap2.resets_at_ms, 1800000000000)
        self.assertEqual(
            len([c for c in self._read_trace() if c == ["api", "GET", "/api/experimental/usage/limits"]]), 1
        )

        usage2.get_go_usage(refresh=True)
        self.assertEqual(
            len([c for c in self._read_trace() if c == ["api", "GET", "/api/experimental/usage/limits"]]), 2
        )

        # Changing binary path / mtime invalidates both caches cleanly
        bin_b = os.path.join(self.tmpdir.name, "bin_b", "opencode")
        os.makedirs(os.path.dirname(bin_b), exist_ok=True)
        self._write_mock_opencode(bin_b, model_name="zai-coding-plan/glm-5.4", rolling_pct=44.0)
        self.set_env("OPENCODE_BIN", bin_b)

        models_b, _ = cat2.get_catalog()
        snap_b = usage2.get_go_usage()
        self.assertEqual([m.model_key for m in models_b], ["zai-coding-plan/glm-5.4"])
        self.assertEqual(snap_b.rolling_percent, 44.0)

    def test_sessions_list_archived_filtering_and_fallback(self) -> None:
        runner = server.OpenCodeRunner()
        h = server.ToolHandlers(runner, server.SessionLockRegistry())
        self.track_workers(h)

        # Default include_archived=True uses api GET /api/session, filters dir, sorts newest-first
        listed = h.handle_opencode_sessions(
            {"action": "list", "directory": self.work_dir},
            server.InFlightRequest(1),
        )
        sessions = listed["structured"]["sessions"]
        self.assertEqual([s["id"] for s in sessions], ["ses_archived_2", "ses_active_1"])
        self.assertTrue(sessions[0]["archived"])
        self.assertFalse(sessions[1]["archived"])

        # include_archived="false" raises strict invalid_args
        with self.assertRaises(server.OpenCodeExecutionError) as ctx_bool:
            h.handle_opencode_sessions(
                {"action": "list", "directory": self.work_dir, "include_archived": "false"},
                server.InFlightRequest(2),
            )
        self.assertEqual(ctx_bool.exception.details["code"], "invalid_args")

        # include_archived=False uses session list directly
        listed_no_arch = h.handle_opencode_sessions(
            {"action": "list", "directory": self.work_dir, "include_archived": False},
            server.InFlightRequest(3),
        )
        self.assertEqual([s["id"] for s in listed_no_arch["structured"]["sessions"]], ["ses_cli_only"])

        # api failure, bad JSON, or empty payload seamlessly falls back to session list
        for mode in ("fail", "bad_json", "empty"):
            with self.subTest(api_mode=mode):
                with open(self.api_mode_file, "w", encoding="utf-8") as fh:
                    fh.write(mode)
                fb = h.handle_opencode_sessions(
                    {"action": "list", "directory": self.work_dir},
                    server.InFlightRequest(4),
                )
                self.assertEqual([s["id"] for s in fb["structured"]["sessions"]], ["ses_cli_only"])

    def test_cleanup_schema_and_handler_default_delete_branch_false(self) -> None:
        workers_schema = next(t for t in server.TOOLS_SCHEMA if t["name"] == "opencode_workers")
        self.assertIs(workers_schema["inputSchema"]["properties"]["delete_branch"]["default"], False)

        h = server.ToolHandlers(server.OpenCodeRunner(), server.SessionLockRegistry())
        self.track_workers(h)
        captured: list[tuple[str, bool, bool]] = []

        def _fake_cleanup(wid: str, force: bool = False, delete_branch: bool = False) -> dict:
            captured.append((wid, force, delete_branch))
            return {
                "worker_id": wid,
                "worktree_directory": "/tmp/wt",
                "worktree_removed": True,
                "branch_deleted": False,
                "already_absent": False,
            }

        h.workers.cleanup_worker_worktree = _fake_cleanup  # type: ignore[method-assign]
        res = h.handle_opencode_workers(
            {"action": "cleanup", "worker_id": "wrk_0123456789abcdef"},
            server.InFlightRequest(1),
        )
        self.assertEqual(captured, [("wrk_0123456789abcdef", False, False)])
        self.assertFalse(res["structured"]["branch_deleted"])

    def test_wait_executor_isolates_slow_waits_from_concurrent_runs(self) -> None:
        self.assertEqual(server.MAX_WAIT_WORKERS, 16)
        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
        srv = server.MCPServer(transport=transport)
        self.track_workers(srv)
        self.assertTrue(hasattr(srv, "_wait_executor"))

        wait_started = threading.Event()
        release_waits = threading.Event()
        wait_counter_lock = threading.Lock()
        active_waits = 0

        def _slow_wait(**_kwargs: object) -> dict:
            nonlocal active_waits
            with wait_counter_lock:
                active_waits += 1
                if active_waits >= 10:
                    wait_started.set()
            release_waits.wait(timeout=5.0)
            return {
                "completed": True,
                "timed_out_waiting": False,
                "clamped_wait_seconds": 1,
                "workers": [],
            }

        srv.handlers.workers.wait_workers = _slow_wait  # type: ignore[method-assign]
        try:
            for req_id in range(1, 11):
                srv.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": "opencode_workers", "arguments": {"action": "wait", "wait_seconds": 5}},
                    },
                    "jsonl",
                )
            self.assertTrue(wait_started.wait(timeout=2.0), "10 concurrent wait calls did not enter wait_workers")

            # Now submit 2 opencode_run calls while all 10 wait calls (> MAX_WORKERS=8) are still blocked
            t0 = time.monotonic()
            for run_id in (101, 102):
                srv.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": run_id,
                        "method": "tools/call",
                        "params": {
                            "name": "opencode_run",
                            "arguments": {"prompt": "fast run during waits", "directory": self.work_dir},
                        },
                    },
                    "jsonl",
                )

            deadline = time.monotonic() + 2.0
            run_resps: dict[int, dict] = {}
            while time.monotonic() < deadline:
                for raw_line in out_buf.getvalue().splitlines():
                    if not raw_line.strip():
                        continue
                    msg = json.loads(raw_line.decode("utf-8"))
                    if msg.get("id") in (101, 102):
                        run_resps[msg["id"]] = msg
                if len(run_resps) == 2:
                    break
                time.sleep(0.01)

            self.assertEqual(len(run_resps), 2, "opencode_run blocked behind wait calls")
            self.assertLess(time.monotonic() - t0, 1.5)
            for rid in (101, 102):
                self.assertFalse(run_resps[rid]["result"].get("isError", False), run_resps[rid])

            # Release blocked waits and confirm all 10 finish cleanly
            release_waits.set()
            wait_deadline = time.monotonic() + 3.0
            while time.monotonic() < wait_deadline:
                lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
                if len(lines) >= 12:
                    break
                time.sleep(0.01)
            all_ids = {json.loads(line)["id"] for line in out_buf.getvalue().splitlines() if line.strip()}
            self.assertEqual(all_ids, set(range(1, 11)) | {101, 102})
        finally:
            release_waits.set()
            srv.cancel_all()
            srv._executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv._wait_executor.shutdown(wait=True)

    def test_env_overrides_default_models_and_provider_priority(self) -> None:
        runner = server.OpenCodeRunner()
        avail = ["opencode-go/gpt-6-luna", "alibaba-token-plan/qwen4-max", "zai-coding-plan/gpt-6-luna"]
        self.set_env("OPENCODE_MCP_DEFAULT_MODELS", "opencode-go/gpt-6-luna, alibaba-token-plan/qwen4-max")
        self.assertEqual(runner._pick_default_model(avail), "opencode-go/gpt-6-luna")

        self.set_env("OPENCODE_MCP_PROVIDER_PRIORITY", "opencode-go, zai-coding-plan, alibaba-token-plan")
        self.assertEqual(runner._match_in_list("gpt-6-luna", avail), "opencode-go/gpt-6-luna")

    def test_sync_aa_fallback_uses_load_slug_overrides(self) -> None:
        slug_file = os.path.join(self.tmpdir.name, "custom_slugs.json")
        with open(slug_file, "w", encoding="utf-8") as fh:
            json.dump({"custom-v7-model": "custom-v7-slug"}, fh)
        self.set_env("OPENCODE_MCP_AA_SLUGS_FILE", slug_file)

        captured_keys: list[str] = []
        orig_runner_cls = server.OpenCodeRunner
        orig_store_cls = server.AABenchmarkStore
        orig_argv = list(sys.argv)

        class _FailingRunner(orig_runner_cls):
            def get_models(self, refresh: bool = False, in_flight: object = None) -> list[str]:
                raise RuntimeError("no cli")

        class _FakeStore:
            def __init__(self, logger: object = None) -> None:
                del logger

            def sync_from_web(self, keys: list[str]) -> dict:
                captured_keys.extend(keys)
                return {"synced_count": len(keys), "personality_pool_size": 0}

        server.OpenCodeRunner = _FailingRunner  # type: ignore[misc]
        server.AABenchmarkStore = _FakeStore  # type: ignore[misc]
        sys.argv = ["server.py", "--sync-aa"]
        try:
            rc = server.main()
        finally:
            server.OpenCodeRunner = orig_runner_cls  # type: ignore[misc]
            server.AABenchmarkStore = orig_store_cls  # type: ignore[misc]
            sys.argv = orig_argv

        self.assertEqual(rc, 0)
        self.assertIn("opencode/custom-v7-model", captured_keys)


class ServerV70CliSmokeTests(unittest.TestCase):
    """Smoke-test launching server.py directly from an arbitrary cwd under clean HOME."""

    def test_direct_stdio_execution_from_foreign_cwd_under_clean_home(self) -> None:
        empty_home = tempfile.TemporaryDirectory(prefix="opencode-mcp-v70-home-")
        foreign_cwd = tempfile.TemporaryDirectory(prefix="opencode-mcp-v70-cwd-")
        self.addCleanup(empty_home.cleanup)
        self.addCleanup(foreign_cwd.cleanup)

        with isolated_env(extra_env={"HOME": empty_home.name}):
            proc = subprocess.Popen(
                [sys.executable, os.path.join(REPO_ROOT, "server.py")],
                cwd=foreign_cwd.name,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=os.environ.copy(),
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(
                    (
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
                        + "\n"
                        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                        + "\n"
                    ).encode("utf-8")
                )
                proc.stdin.flush()
                init_resp = json.loads(proc.stdout.readline().decode("utf-8"))
                list_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            finally:
                proc.stdin.close()
                rc = proc.wait(timeout=5)
                proc.stdout.close()
                proc.stderr.close()

            self.assertEqual(rc, 0)
            self.assertEqual(init_resp["result"]["serverInfo"]["version"], version.VERSION)
            self.assertEqual(init_resp["result"]["serverInfo"]["version"], "v0.7.0")
            tools = list_resp["result"]["tools"]
            self.assertEqual(
                [t["name"] for t in tools],
                ["opencode_run", "opencode_models", "opencode_sessions", "opencode_health", "opencode_workers"],
            )
            sessions_schema = next(t for t in tools if t["name"] == "opencode_sessions")
            self.assertIs(sessions_schema["inputSchema"]["properties"]["include_archived"]["default"], True)
            workers_schema = next(t for t in tools if t["name"] == "opencode_workers")
            self.assertIs(workers_schema["inputSchema"]["properties"]["delete_branch"]["default"], False)

        self.assertEqual(os.listdir(empty_home.name), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

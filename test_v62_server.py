#!/usr/bin/env python3
"""Tests for opencode-mcp v0.6.2 server hardening, validation, permissions, and docs."""

from __future__ import annotations

import io
import json
import os
import stat
import textwrap
import time
import unittest

import aa_sync
import server
import version
from test_helpers import IsolatedEnvMixin


class ServerV62HardeningTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify v0.6.2 server security, strict arg validation, error handling, and logging."""

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = os.path.join(self.tmpdir.name, "workspace")
        os.makedirs(self.work_dir, exist_ok=True)
        self.cli_trace = os.path.join(self.tmpdir.name, "cli_trace.jsonl")
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")

        script = textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, sys

            TRACE = {self.cli_trace!r}
            args = sys.argv[1:]
            with open(TRACE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(args) + "\\n")

            if args == ["models"]:
                print("alibaba-token-plan/qwen4-max")
                print("alibaba-token-plan/qwen3.8-flash")
                sys.exit(0)

            if args[:2] == ["session", "export"]:
                sid = args[-1]
                print(json.dumps({{
                    "info": {{
                        "id": sid,
                        "title": "Sanitized Session",
                        "location": {{"directory": "/tmp/ws"}},
                        "model": {{"providerID": "alibaba-token-plan", "id": "qwen4-max"}},
                        "outcome": "completed",
                        "tokens": {{"input": 10, "output": 5}},
                    }},
                    "messages": [{{"type": "user", "text": "hello"}}],
                }}))
                sys.exit(0)

            if args[:2] == ["session", "delete"]:
                print(f"deleted {{args[-1]}}")
                sys.exit(0)

            if args and args[0] == "run":
                sid = "ses_v62_test"
                if "--session" in args:
                    sid = args[args.index("--session") + 1]
                print(json.dumps({{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": "ok"}}}}))
                sys.exit(0)

            sys.exit(0)
            """
        )
        with open(self.mock_bin, "w", encoding="utf-8") as fh:
            fh.write(script)
        os.chmod(self.mock_bin, os.stat(self.mock_bin).st_mode | stat.S_IEXEC)
        self.set_env("OPENCODE_BIN", self.mock_bin)

    def _new_handlers(self) -> server.ToolHandlers:
        runner = server.OpenCodeRunner()
        locks = server.SessionLockRegistry()
        h = server.ToolHandlers(runner, locks)
        self.track_workers(h)
        return h

    def _read_cli_trace(self) -> list[list[str]]:
        if not os.path.exists(self.cli_trace):
            return []
        with open(self.cli_trace, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_version_and_inactivity_schema_updated(self) -> None:
        self.assertEqual(server.SERVER_VERSION, version.VERSION)
        self.assertRegex(server.SERVER_VERSION, r"^v\d+\.\d+\.\d+$")

        run_schema = next(t for t in server.TOOLS_SCHEMA if t["name"] == "opencode_run")
        inactivity = run_schema["inputSchema"]["properties"]["inactivity_timeout_seconds"]
        self.assertEqual(inactivity["maximum"], 7200)
        self.assertIn("max_wall_timeout_seconds", inactivity["description"])

        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
        srv = server.MCPServer(transport=transport)
        self.track_workers(srv)
        try:
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                "jsonl",
            )
            resp = json.loads(out_buf.getvalue().splitlines()[0].decode("utf-8"))
            self.assertEqual(resp["result"]["serverInfo"]["version"], version.VERSION)
            self.assertIn(version.VERSION, resp["result"]["instructions"])
            self.assertNotIn("v0.6.0", resp["result"]["instructions"])
        finally:
            srv.cancel_all()
            srv._executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv._wait_executor.shutdown(wait=True)

    def test_files_attachment_and_symlink_into_gemini_token_blocked_even_under_allowed_roots(self) -> None:
        fake_home = os.path.join(self.tmpdir.name, "fake_home")
        gemini_dir = os.path.join(fake_home, ".gemini")
        os.makedirs(gemini_dir, exist_ok=True)
        token_file = os.path.join(gemini_dir, "token")
        with open(token_file, "w", encoding="utf-8") as fh:
            fh.write("dummy-token-content")

        symlink_in_ws = os.path.join(self.work_dir, "innocent.txt")
        os.symlink(token_file, symlink_in_ws)

        allowed_file = os.path.join(self.work_dir, "safe.txt")
        with open(allowed_file, "w", encoding="utf-8") as fh:
            fh.write("safe")

        self.set_env("HOME", fake_home)
        self.set_env("OPENCODE_MCP_ALLOWED_ROOTS", f"{self.work_dir}:{fake_home}")

        h = self._new_handlers()
        for target in (token_file, symlink_in_ws):
            with self.subTest(target=target):
                with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                    h.handle_run(
                        {
                            "prompt": "Read attachment",
                            "agent": "plan",
                            "directory": self.work_dir,
                            "files": [target],
                        },
                        server.InFlightRequest(1),
                    )
                self.assertEqual(ctx.exception.details["code"], "protected_path_blocked")

        # Verify fail-closed when policy fails to load (cfg is None)
        with self.assertRaises(server.OpenCodeExecutionError) as ctx_none:
            server._check_protected_paths(token_file, None)
        self.assertEqual(ctx_none.exception.details["code"], "protected_path_blocked")

        orig_safe_get = h._safe_get_policy
        h._safe_get_policy = lambda: None  # type: ignore[method-assign]
        try:
            with self.assertRaises(server.OpenCodeExecutionError) as ctx_fail_closed:
                h.handle_run(
                    {
                        "prompt": "Read attachment",
                        "agent": "plan",
                        "directory": self.work_dir,
                        "files": [symlink_in_ws],
                    },
                    server.InFlightRequest(2),
                )
            self.assertEqual(ctx_fail_closed.exception.details["code"], "protected_path_blocked")
        finally:
            h._safe_get_policy = orig_safe_get  # type: ignore[method-assign]

        # Normal file in workspace succeeds
        ok = h.handle_run(
            {
                "prompt": "Summarize safe file",
                "agent": "plan",
                "directory": self.work_dir,
                "files": [allowed_file],
            },
            server.InFlightRequest(3),
        )
        self.assertEqual(ok["structured"]["status"], "completed")

        # Protected directory also blocked for read-only agent and opencode_sessions
        with self.assertRaises(server.OpenCodeExecutionError) as ctx_dir:
            h.handle_run({"prompt": "hi", "agent": "plan", "directory": gemini_dir}, server.InFlightRequest(4))
        self.assertEqual(ctx_dir.exception.details["code"], "protected_path_blocked")

        with self.assertRaises(server.OpenCodeExecutionError) as ctx_sess_dir:
            h.handle_opencode_sessions({"action": "list", "directory": gemini_dir}, server.InFlightRequest(5))
        self.assertEqual(ctx_sess_dir.exception.details["code"], "protected_path_blocked")

    def test_sessions_reject_leading_dash_and_invalid_ids_without_spawning_cli(self) -> None:
        h = self._new_handlers()

        for action in ("delete", "inspect"):
            for bad_sid in ("-h", "--help", "ses bad", "../etc"):
                with self.subTest(action=action, session_id=bad_sid):
                    with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                        h.handle_opencode_sessions(
                            {"action": action, "session_id": bad_sid, "directory": self.work_dir},
                            server.InFlightRequest(1),
                        )
                    self.assertEqual(ctx.exception.details["code"], "invalid_args")

        # Even if allow_reserved_inspect=true, leading "-" is still rejected before CLI spawn
        with open(self.policy_path, encoding="utf-8") as fh:
            base_toml = fh.read()
        self.write_policy(base_toml.replace("allow_reserved_inspect = false", "allow_reserved_inspect = true"))
        with self.assertRaises(server.OpenCodeExecutionError) as ctx_res_dash:
            h.handle_opencode_sessions(
                {"action": "inspect", "session_id": "-h", "directory": self.work_dir},
                server.InFlightRequest(2),
            )
        self.assertEqual(ctx_res_dash.exception.details["code"], "invalid_args")

        self.assertEqual(self._read_cli_trace(), [])

    def test_sessions_inspect_invokes_export_with_sanitize(self) -> None:
        h = self._new_handlers()
        res = h.handle_opencode_sessions(
            {"action": "inspect", "session_id": "ses_demo_123", "directory": self.work_dir},
            server.InFlightRequest(1),
        )
        self.assertEqual(res["structured"]["action"], "inspect")
        trace = self._read_cli_trace()
        self.assertEqual(trace, [["session", "export", "--sanitize", "ses_demo_123"]])

    def test_aa_sync_error_returns_structured_is_error_without_internal_error(self) -> None:
        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
        srv = server.MCPServer(transport=transport)
        self.track_workers(srv)

        def _raise_aa_err(_keys: list[str]) -> dict:
            raise aa_sync.AASyncError("Artificial Analysis unavailable", {"code": "aa_sync_failed"})

        srv.handlers.aa_store.sync_from_web = _raise_aa_err  # type: ignore[method-assign]
        try:
            srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "opencode_models", "arguments": {"refresh_benchmarks": True}},
                },
                "jsonl",
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                lines = [line for line in out_buf.getvalue().splitlines() if line.strip()]
                if lines:
                    break
                time.sleep(0.02)
        finally:
            srv.cancel_all()
            srv._executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv._wait_executor.shutdown(wait=True)

        lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        result = lines[0]["result"]
        self.assertTrue(result.get("isError"))
        self.assertNotIn("Internal error", result["content"][0]["text"])
        self.assertIn("Artificial Analysis unavailable", result["content"][0]["text"])
        self.assertEqual(result["structuredContent"]["code"], "aa_sync_failed")

    def test_strict_boolean_validation_rejects_string_false_and_preserves_defaults(self) -> None:
        h = self._new_handlers()

        run_bool_keys = (
            "fork",
            "worktree",
            "thinking",
            "archived",
            "run_in_background",
            "strict_variant",
            "allow_payg",
            "auto_fallback",
            "inject_context",
            "allow_shared_working_tree",
            "zdr_only",
            "diversify",
        )
        for key in run_bool_keys:
            with self.subTest(tool="opencode_run", key=key):
                args: dict[str, object] = {"prompt": "hi", "directory": self.work_dir, key: "false"}
                if key == "fork":
                    args["session_id"] = "ses_existing_1"
                with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                    h.handle_run(args, server.InFlightRequest(1))
                self.assertEqual(ctx.exception.details["code"], "invalid_args")

        for key in ("blind", "compact", "only_completed"):
            with self.subTest(tool="opencode_workers", key=key):
                with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                    h.handle_opencode_workers({"action": "list", key: "false"}, server.InFlightRequest(2))
                self.assertEqual(ctx.exception.details["code"], "invalid_args")

        for key in ("force", "delete_branch"):
            with self.subTest(tool="opencode_workers", key=key):
                with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                    h.handle_opencode_workers(
                        {"action": "cleanup", "worker_id": "wrk_0123456789abcdef", key: "false"},
                        server.InFlightRequest(3),
                    )
                self.assertEqual(ctx.exception.details["code"], "invalid_args")

        for key in ("refresh", "refresh_benchmarks", "details", "zdr_only", "diversify", "include_disabled"):
            with self.subTest(tool="opencode_models", key=key):
                with self.assertRaises(server.OpenCodeExecutionError) as ctx:
                    h.handle_opencode_models({key: "false"}, server.InFlightRequest(4))
                self.assertEqual(ctx.exception.details["code"], "invalid_args")

        # Omitted or None preserves archived=True default (passes --archived to CLI)
        ok_none = h.handle_run(
            {"prompt": "Check defaults", "directory": self.work_dir, "archived": None, "fork": None},
            server.InFlightRequest(5),
        )
        self.assertEqual(ok_none["structured"]["status"], "completed")
        run_calls = [c for c in self._read_cli_trace() if c and c[0] == "run"]
        self.assertEqual(len(run_calls), 1)
        self.assertIn("--archived", run_calls[0])

    def test_rotating_logger_enforces_0700_dir_and_0600_file_perms(self) -> None:
        # 1) Fresh directory & log file creation
        fresh_dir = os.path.join(self.tmpdir.name, "logs_fresh_perm_test", "nested")
        fresh_file = os.path.join(fresh_dir, "server.log")
        self.set_env("OPENCODE_MCP_LOG_FILE", fresh_file)
        server.RotatingLogger().log("INFO", "fresh log init")
        self.assertEqual(stat.S_IMODE(os.stat(fresh_dir).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(fresh_file).st_mode), 0o600)

        # 2) Pre-existing overly permissive file (0644) is hardened to 0600 without mutating existing parent dir (0755)
        log_dir = os.path.join(self.tmpdir.name, "logs_perm_test")
        os.makedirs(log_dir, mode=0o755, exist_ok=True)
        os.chmod(log_dir, 0o755)
        log_file = os.path.join(log_dir, "server.log")
        with open(log_file, "w", encoding="utf-8") as fh:
            fh.write("existing\n")
        os.chmod(log_file, 0o644)

        self.set_env("OPENCODE_MCP_LOG_FILE", log_file)
        logger = server.RotatingLogger()
        logger.log("INFO", "token check Bearer abcdefghijklmnop")

        self.assertEqual(stat.S_IMODE(os.stat(log_dir).st_mode), 0o755)
        self.assertEqual(stat.S_IMODE(os.stat(log_file).st_mode), 0o600)
        with open(log_file, encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn("[REDACTED]", content)
        self.assertNotIn("abcdefghijklmnop", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)

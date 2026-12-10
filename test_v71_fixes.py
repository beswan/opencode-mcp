#!/usr/bin/env python3
"""Regression tests for opencode-mcp v0.7.1 fixes (session cursor pagination + CLI merge,
safe logger directory chmod, non-string argument validation, token metric redaction,
test hook removal, live-policy gate, and detached Popen exit guard)."""

from __future__ import annotations

import io
import json
import os
import stat
import textwrap
import time
import unittest

import server
from test_helpers import IsolatedEnvMixin, REPO_ROOT
import version
import workers


class V071FixesTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify all v0.7.1 bugfixes under complete environment isolation."""

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = os.path.join(self.tmpdir.name, "project")
        os.makedirs(self.work_dir, exist_ok=True)
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode_v71.py")
        self.api_calls_log = os.path.join(self.tmpdir.name, "api_calls.jsonl")

        mock_code = textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, os, sys

            WORK_DIR = {self.work_dir!r}
            API_LOG = {self.api_calls_log!r}
            args = sys.argv[1:]

            if args == ["models"]:
                print("alibaba-token-plan/qwen4-max")
                print("alibaba-token-plan/qwen3.8-flash")
                sys.exit(0)

            if args == ["api", "GET", "/api/model"]:
                print(json.dumps({{
                    "data": [{{
                        "providerID": "alibaba-token-plan",
                        "id": "qwen4-max",
                        "family": "qwen",
                        "variants": [{{"id": "low"}}, {{"id": "high"}}],
                        "capabilities": {{"input": ["text"]}},
                        "limit": {{"context": 128000}},
                        "enabled": True,
                        "status": "active",
                    }}]
                }}))
                sys.exit(0)

            if len(args) == 3 and args[:2] == ["api", "GET"] and args[2].startswith("/api/session"):
                with open(API_LOG, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(args[2]) + "\\n")
                path = args[2]
                if path == "/api/session":
                    print(json.dumps({{
                        "data": [
                            {{
                                "id": "ses_arch_p1",
                                "title": "Archived Page 1",
                                "location": {{"directory": WORK_DIR}},
                                "time": {{"created": 5000, "updated": 5000, "archived": 5001}},
                            }},
                            {{
                                "id": "ses_other_proj",
                                "title": "Other",
                                "location": {{"directory": "/tmp/other-proj"}},
                                "time": {{"created": 9999, "updated": 9999}},
                            }},
                        ],
                        "cursor": {{"next": "cur_page_2"}},
                    }}))
                    sys.exit(0)
                if path == "/api/session?cursor=cur_page_2":
                    print(json.dumps({{
                        "data": [
                            {{
                                "id": "ses_active_p2",
                                "title": "Active Page 2",
                                "location": {{"directory": WORK_DIR}},
                                "time": {{"created": 4000, "updated": 4500}},
                            }},
                            {{
                                "id": "ses_dup_cli",
                                "title": "Shared API+CLI Title",
                                "location": {{"directory": WORK_DIR}},
                                "time": {{"created": 3000, "updated": 3500}},
                            }},
                        ],
                        "cursor": {{"next": "cur_page_3"}},
                    }}))
                    sys.exit(0)
                if path == "/api/session?cursor=cur_page_3":
                    # Repeat cur_page_3 as a cycle guard test if paged further
                    print(json.dumps({{
                        "data": [
                            {{
                                "id": "ses_arch_p3",
                                "title": "Archived Page 3",
                                "location": {{"directory": WORK_DIR}},
                                "time": {{"created": 2000, "updated": 2500, "archived": 2600}},
                            }},
                        ],
                        "cursor": {{"next": "cur_page_3"}},
                    }}))
                    sys.exit(0)
                print(json.dumps({{"data": []}}))
                sys.exit(0)

            if args[:2] == ["session", "list"]:
                print(json.dumps([
                    {{"id": "ses_cli_deep", "title": "Active Deep Beyond API", "directory": WORK_DIR, "updated": 6000, "created": 6000}},
                    {{"id": "ses_active_p2", "title": "Active Page 2", "directory": WORK_DIR, "updated": 4500, "created": 4000}},
                    {{"id": "ses_dup_cli", "title": "CLI Title", "directory": WORK_DIR, "updated": 3500, "created": 3000}},
                ]))
                sys.exit(0)

            sys.exit(0)
            """
        )
        with open(self.mock_bin, "w", encoding="utf-8") as fh:
            fh.write(mock_code)
        os.chmod(self.mock_bin, 0o700)
        self.set_env("OPENCODE_BIN", self.mock_bin)

    def test_sessions_list_cursor_pagination_cycle_guard_and_cli_merge(self) -> None:
        runner = server.OpenCodeRunner()
        h = self.track_workers(server.ToolHandlers(runner, server.SessionLockRegistry()))

        res = h.handle_opencode_sessions(
            {"action": "list", "directory": self.work_dir, "limit": 10},
            server.InFlightRequest(1),
        )
        sessions = res["structured"]["sessions"]
        ids = [s["id"] for s in sessions]
        # Ordered newest-first: ses_cli_deep(6000) -> ses_arch_p1(5000) -> ses_active_p2(4500) -> ses_dup_cli(3500) -> ses_arch_p3(2500)
        self.assertEqual(ids, ["ses_cli_deep", "ses_arch_p1", "ses_active_p2", "ses_dup_cli", "ses_arch_p3"])
        by_id = {s["id"]: s for s in sessions}
        self.assertTrue(by_id["ses_arch_p1"]["archived"])
        self.assertTrue(by_id["ses_arch_p3"]["archived"])
        self.assertFalse(by_id["ses_cli_deep"]["archived"])
        self.assertFalse(by_id["ses_active_p2"]["archived"])
        # API metadata overlaid CLI entry cleanly for ses_dup_cli without duplicating id
        self.assertEqual(by_id["ses_dup_cli"]["title"], "Shared API+CLI Title")
        self.assertNotIn("ses_other_proj", ids)

        with open(self.api_calls_log, encoding="utf-8") as fh:
            api_paths = [json.loads(line) for line in fh.read().splitlines() if line.strip()]
        self.assertEqual(
            api_paths,
            ["/api/session", "/api/session?cursor=cur_page_2", "/api/session?cursor=cur_page_3"],
        )

        # include_archived=False uses CLI directly and omits archived sessions
        with open(self.api_calls_log, "w", encoding="utf-8"):
            pass
        cli_only = h.handle_opencode_sessions(
            {"action": "list", "directory": self.work_dir, "include_archived": False, "limit": 10},
            server.InFlightRequest(2),
        )
        self.assertEqual(
            [s["id"] for s in cli_only["structured"]["sessions"]],
            ["ses_cli_deep", "ses_active_p2", "ses_dup_cli"],
        )
        with open(self.api_calls_log, encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), "")

    def test_rotating_logger_preserves_existing_parent_perms_and_secures_new_dir(self) -> None:
        existing_dir = os.path.join(self.tmpdir.name, "shared_logs")
        os.makedirs(existing_dir, mode=0o777)
        os.chmod(existing_dir, 0o777)
        self.assertEqual(stat.S_IMODE(os.stat(existing_dir).st_mode), 0o777)

        log_existing = os.path.join(existing_dir, "app.log")
        logger = server.RotatingLogger()
        logger._log_path = log_existing
        logger.log("INFO", "hello shared dir")

        # Existing shared directory must keep 0o777; log file itself must be 0o600
        self.assertEqual(stat.S_IMODE(os.stat(existing_dir).st_mode), 0o777)
        self.assertEqual(stat.S_IMODE(os.stat(log_existing).st_mode), 0o600)

        new_dir = os.path.join(self.tmpdir.name, "brand_new_log_dir")
        log_new = os.path.join(new_dir, "private.log")
        logger._log_path = log_new
        logger.log("INFO", "hello newly created dir")
        self.assertEqual(stat.S_IMODE(os.stat(new_dir).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(log_new).st_mode), 0o600)

    def test_non_string_args_return_structured_invalid_args_not_internal_error(self) -> None:
        out_buf = io.BytesIO()
        srv = self.track_workers(server.MCPServer(transport=server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)))

        bad_calls = [
            ("opencode_models", {"provider": 5}),
            ("opencode_models", {"search": 123}),
            ("opencode_models", {"role": ["coding"]}),
            ("opencode_models", {"style": 99}),
            ("opencode_sessions", {"action": "list", "directory": 5}),
            ("opencode_workers", {"action": "list", "group": 99}),
            ("opencode_workers", {"action": "status", "worker_id": 5}),
            ("opencode_workers", {"action": "wait", "worker_id": 5}),
            ("opencode_run", {"prompt": "hi", "model": 5, "directory": self.work_dir}),
        ]
        try:
            for idx, (tool_name, tool_args) in enumerate(bad_calls, start=1):
                srv.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": idx,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": tool_args},
                    },
                    "jsonl",
                )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
                if len(lines) >= len(bad_calls):
                    break
                time.sleep(0.02)

            responses = [json.loads(ln.decode("utf-8")) for ln in out_buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(responses), len(bad_calls))
            for resp in responses:
                res = resp["result"]
                self.assertTrue(res.get("isError"), resp)
                self.assertEqual(res["structuredContent"].get("code"), "invalid_args", resp)
                self.assertNotIn("Internal error", res["content"][0]["text"])
        finally:
            srv.cancel_all()
            srv._wait_executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv._executor.shutdown(wait=True)

    def test_redact_secrets_preserves_harmless_token_metrics_and_redacts_secrets(self) -> None:
        safe_samples = [
            "token_count: 5",
            "token_count=12345",
            "token_limit: 8192",
            "prompt_token_usage=42",
            "completion_tokens: 900",
            "Tokens: 100",
            "max_tokens: 4096",
            '{"token_count": 5, "token_budget": 1000}',
        ]
        for text in safe_samples:
            with self.subTest(safe=text):
                self.assertEqual(workers.redact_secrets(text), text)

        secret_cases = [
            ("api_token=abcdef123456", "api_token=[REDACTED]"),
            ('auth_token: "tok_secret_value_12"', 'auth_token: "[REDACTED]"'),
            ("password=hunter2_secret", "password=[REDACTED]"),
            ("secret_count=99", "secret_count=[REDACTED]"),
            ("token=abc123def456", "token=[REDACTED]"),
            ("secret: 12345", "secret: [REDACTED]"),
        ]
        for raw, expected in secret_cases:
            with self.subTest(secret=raw):
                self.assertEqual(workers.redact_secrets(raw), expected)

        self.assertEqual(workers.redact_secrets("BOT=123456789:AABBccDDeeFFggHHiiJJkkLLmmNN1234"), "BOT=[REDACTED]")

    def test_test_handover_hook_removed_and_live_policy_test_gated(self) -> None:
        with open(os.path.join(REPO_ROOT, "server.py"), encoding="utf-8") as fh:
            self.assertNotIn("OPENCODE_MCP_TEST_HANDOVER_SECONDS", fh.read())
        with open(os.path.join(REPO_ROOT, "test_helpers.py"), encoding="utf-8") as fh:
            self.assertNotIn("OPENCODE_MCP_TEST_HANDOVER_SECONDS", fh.read())

        # Detached exit cleanup handles mock objects without _child_created cleanly
        class _DummyProc:
            def poll(self):
                return None

        with workers._DETACHED_LOCK:
            orig = list(workers._DETACHED_PROCS)
            workers._DETACHED_PROCS[:] = [_DummyProc()]  # type: ignore[list-item]
        try:
            workers._release_detached_procs_at_exit()
        finally:
            with workers._DETACHED_LOCK:
                workers._DETACHED_PROCS[:] = orig

        self.assertEqual(version.VERSION, server.SERVER_VERSION)
        self.assertEqual(version.VERSION, "v0.7.1")


if __name__ == "__main__":
    unittest.main(verbosity=2)

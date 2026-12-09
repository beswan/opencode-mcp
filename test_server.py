#!/usr/bin/env python3
"""Unit and live integration tests for opencode-mcp server."""

from __future__ import annotations

import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

import server
from test_helpers import IsolatedEnvMixin, isolated_env


class FramingAndProtocolTests(IsolatedEnvMixin, unittest.TestCase):
    """Test JSONL & LSP Content-Length framing, UTF-8 Korean text, and JSON-RPC protocol."""

    def test_dual_framing_jsonl_and_lsp_with_korean_and_newlines(self) -> None:
        sample = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "opencode_run", "arguments": {"prompt": "안녕하세요\n둘째 줄 테스트"}},
        }
        jsonl_bytes = (json.dumps(sample, ensure_ascii=False) + "\n").encode("utf-8")
        encoded_body = json.dumps(sample, ensure_ascii=False).encode("utf-8")
        lsp_bytes = f"Content-Length: {len(encoded_body)}\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n".encode("ascii") + encoded_body

        in_buf = io.BytesIO(jsonl_bytes + lsp_bytes)
        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=in_buf, stdout_buf=out_buf)

        msg1, framing1, err1 = transport.read_message()
        self.assertIsNone(err1)
        self.assertEqual(framing1, "jsonl")
        self.assertEqual(msg1, sample)

        msg2, framing2, err2 = transport.read_message()
        self.assertIsNone(err2)
        self.assertEqual(framing2, "lsp")
        self.assertEqual(msg2, sample)

        msg3, framing3, err3 = transport.read_message()
        self.assertIsNone(msg3)
        self.assertIsNone(framing3)
        self.assertIsNone(err3)

        # Verify response framing preserves embedded newlines safely.
        transport.send_message({"jsonrpc": "2.0", "id": 1, "result": {"text": "첫줄\n둘줄"}}, framing="jsonl")
        transport.send_message({"jsonrpc": "2.0", "id": 2, "result": {"text": "한글\n테스트"}}, framing="lsp")
        raw_out = out_buf.getvalue()
        first_nl = raw_out.index(b"\n")
        jsonl_line = raw_out[:first_nl]
        self.assertEqual(json.loads(jsonl_line.decode("utf-8"))["result"]["text"], "첫줄\n둘줄")

        rest = raw_out[first_nl + 1 :].decode("utf-8")
        self.assertTrue(rest.startswith("Content-Length: "))
        hdr, body = rest.split("\r\n\r\n", 1)
        declared_len = int(hdr.split(":", 1)[1].strip())
        self.assertEqual(declared_len, len(body.encode("utf-8")))
        self.assertEqual(json.loads(body)["result"]["text"], "한글\n테스트")

    def test_protocol_lifecycle_methods_and_errors(self) -> None:
        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
        srv = server.MCPServer(transport=transport)
        self.track_workers(srv)

        try:
            # Supported version echoed
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                "jsonl",
            )
            # Unsupported version falls back to DEFAULT_PROTOCOL_VERSION
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
                "jsonl",
            )
            srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, "jsonl")
            srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping"}, "jsonl")
            srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}, "jsonl")
            srv.handle_message({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"}, "jsonl")
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "opencode_run", "arguments": {"prompt": ""}}},
                "jsonl",
            )
            # Wait briefly for executor task id=6
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                lines = [l for l in out_buf.getvalue().splitlines() if l.strip()]
                if len(lines) >= 6:
                    break
                time.sleep(0.02)
        finally:
            srv.cancel_all()
            srv._executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv.handlers.workers.shutdown()

        responses = {json.loads(line)["id"]: json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()}
        self.assertEqual(responses[1]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(responses[2]["result"]["protocolVersion"], server.DEFAULT_PROTOCOL_VERSION)
        self.assertEqual(responses[3]["result"], {})
        tool_names = [t["name"] for t in responses[4]["result"]["tools"]]
        self.assertEqual(tool_names, ["opencode_run", "opencode_models", "opencode_sessions", "opencode_health", "opencode_workers"])
        self.assertEqual(responses[5]["error"]["code"], -32601)
        self.assertTrue(responses[6]["result"]["isError"])


class ModelResolverTests(IsolatedEnvMixin, unittest.TestCase):
    """Test model caching, bare-name resolution, #variant handling, and typo suggestions."""

    def setUp(self) -> None:
        super().setUp()
        self.runner = server.OpenCodeRunner()
        self.sample_models = [
            "alibaba-token-plan/qwen4-max",
            "alibaba-token-plan/qwen3.8-max",
            "alibaba-token-plan/qwen3.8-flash",
            "alibaba-token-plan/kimi-k2.7-code",
            "opencode-go/gpt-6-luna",
            "opencode-go/qwen3.8-flash",
            "deepseek/deepseek-v4-pro",
        ]
        self.runner._cached_models = list(self.sample_models)
        self.runner._models_fetched_at = time.monotonic()
        # Stub get_models so refresh-once doesn't invoke real binary during unit test
        self.orig_get_models = self.runner.get_models
        self.runner.get_models = lambda refresh=False, in_flight=None: list(self.sample_models)  # type: ignore[method-assign]

    def test_default_exact_bare_variant_and_suggestions(self) -> None:
        # Default prefers alibaba-token-plan/qwen4-max
        self.assertEqual(self.runner.resolve_model(None), "alibaba-token-plan/qwen4-max")
        # Exact match
        self.assertEqual(self.runner.resolve_model("opencode-go/gpt-6-luna"), "opencode-go/gpt-6-luna")
        # Bare name prefers alibaba-token-plan over opencode-go when both offer qwen3.8-flash
        self.assertEqual(self.runner.resolve_model("qwen3.8-flash"), "alibaba-token-plan/qwen3.8-flash")
        self.assertEqual(self.runner.resolve_model("gpt-6-luna"), "opencode-go/gpt-6-luna")
        # Variant preservation
        self.assertEqual(self.runner.resolve_model("qwen4-max#high"), "alibaba-token-plan/qwen4-max#high")
        self.assertEqual(
            self.runner.resolve_model("alibaba-token-plan/kimi-k2.7-code#xhigh"),
            "alibaba-token-plan/kimi-k2.7-code#xhigh",
        )
        # Typo suggestions
        with self.assertRaises(server.OpenCodeExecutionError) as ctx:
            self.runner.resolve_model("qwen4-mxx")
        self.assertIn("alibaba-token-plan/qwen4-max", str(ctx.exception))


class SubprocessMockTests(IsolatedEnvMixin, unittest.TestCase):
    """Test timeout process-group kill, cancellation, reserved session guard, and concurrency."""

    def setUp(self) -> None:
        super().setUp()
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")
        self.pid_file = os.path.join(self.tmpdir.name, "grandchild.pid")
        self.trace_file = os.path.join(self.tmpdir.name, "trace.log")

        script = textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, os, subprocess, sys, time

            PID_FILE = {self.pid_file!r}
            TRACE_FILE = {self.trace_file!r}
            args = sys.argv[1:]

            if args == ["models"]:
                print("alibaba-token-plan/qwen4-max")
                print("alibaba-token-plan/qwen3.8-flash")
                print("opencode-go/gpt-6-luna")
                sys.exit(0)

            if args and args[0] == "run":
                prompt = args[-1]
                sid = "ses_mock_new"
                if "--session" in args:
                    sid = args[args.index("--session") + 1]

                if "SPAWN_AND_SLEEP" in prompt:
                    child = subprocess.Popen(["sleep", "30"])
                    with open(PID_FILE, "w") as fh:
                        fh.write(str(child.pid))
                    time.sleep(30)
                    sys.exit(0)

                if "CONCURRENCY_TRACE" in prompt:
                    t0 = time.time()
                    time.sleep(0.35)
                    t1 = time.time()
                    with open(TRACE_FILE, "a") as fh:
                        fh.write(f"{{sid}}|{{t0:.4f}}|{{t1:.4f}}\\n")
                    print(json.dumps({{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": f"done:{{sid}}"}}}}))
                    sys.exit(0)

                print(json.dumps({{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": "ok"}}}}))
                sys.exit(0)

            sys.exit(0)
            """
        )
        with open(self.mock_bin, "w", encoding="utf-8") as fh:
            fh.write(script)
        os.chmod(self.mock_bin, os.stat(self.mock_bin).st_mode | stat.S_IEXEC)
        self.set_env("OPENCODE_BIN", self.mock_bin)

    def tearDown(self) -> None:
        try:
            if os.path.exists(self.pid_file):
                try:
                    with open(self.pid_file, encoding="utf-8") as fh:
                        pid = int(fh.read().strip())
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
        finally:
            super().tearDown()

    @staticmethod
    def _is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def test_timeout_kills_process_group_including_grandchild(self) -> None:
        runner = server.OpenCodeRunner()
        res = runner.run_cmd(
            ["run", "--format", "json", "--", "SPAWN_AND_SLEEP"],
            cwd=self.tmpdir.name,
            timeout_seconds=1,
        )
        self.assertTrue(res["timed_out"])
        self.assertTrue(os.path.exists(self.pid_file))
        with open(self.pid_file, encoding="utf-8") as fh:
            grandchild_pid = int(fh.read().strip())
        # Wait briefly for kernel reap if needed
        time.sleep(0.15)
        self.assertFalse(self._is_alive(grandchild_pid), f"Grandchild {grandchild_pid} survived timeout!")

    def test_cancelled_notification_kills_process_group_and_suppresses_reply(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=os.environ.copy(),
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            def send(obj: dict) -> None:
                proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
                proc.stdin.flush()

            send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            init_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            self.assertEqual(init_resp["id"], 1)

            send(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": "opencode_run", "arguments": {"prompt": "SPAWN_AND_SLEEP", "directory": self.tmpdir.name}},
                }
            )
            # Wait until mock script writes grandchild PID file
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not os.path.exists(self.pid_file):
                time.sleep(0.05)
            self.assertTrue(os.path.exists(self.pid_file), "Mock opencode did not start grandchild in time")
            with open(self.pid_file, encoding="utf-8") as fh:
                grandchild_pid = int(fh.read().strip())

            send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}})
            # Give server time to kill process group, then ping to confirm server remains responsive and id=99 suppressed
            time.sleep(0.3)
            send({"jsonrpc": "2.0", "id": 100, "method": "ping"})
            ping_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            self.assertEqual(ping_resp["id"], 100)
            self.assertFalse(self._is_alive(grandchild_pid), f"Grandchild {grandchild_pid} survived cancellation!")
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()

    def test_reserved_sestelegram_session_blocked(self) -> None:
        runner = server.OpenCodeRunner()
        locks = server.SessionLockRegistry()
        handlers = server.ToolHandlers(runner, locks)
        self.track_workers(handlers)
        req = server.InFlightRequest(1)

        try:
            with self.assertRaises(server.OpenCodeExecutionError) as ctx_run:
                handlers.handle_run({"prompt": "hi", "session_id": "sestelegram-bridge"}, req)
            self.assertIn("reserved", str(ctx_run.exception).lower())

            with self.assertRaises(server.OpenCodeExecutionError) as ctx_del:
                handlers.handle_opencode_sessions({"action": "delete", "session_id": "sestelegram-bridge"}, req)
            self.assertIn("reserved", str(ctx_del.exception).lower())
        finally:
            handlers.workers.shutdown()

    def test_parallel_vs_same_session_serialization(self) -> None:
        out_buf = io.BytesIO()
        transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
        srv = server.MCPServer(transport=transport)
        self.track_workers(srv)

        try:
            # 1) Two new sessions run concurrently (~0.35s total, not 0.70s)
            t_start = time.monotonic()
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "opencode_run", "arguments": {"prompt": "CONCURRENCY_TRACE 1", "directory": self.tmpdir.name}}},
                "jsonl",
            )
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "opencode_run", "arguments": {"prompt": "CONCURRENCY_TRACE 2", "directory": self.tmpdir.name}}},
                "jsonl",
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                lines = [l for l in out_buf.getvalue().splitlines() if l.strip()]
                if len(lines) >= 2:
                    break
                time.sleep(0.02)
            elapsed_parallel = time.monotonic() - t_start
            self.assertLess(elapsed_parallel, 0.65, f"Parallel calls took too long: {elapsed_parallel:.2f}s")

            # 2) Two calls to the SAME session_id serialize (intervals do not overlap)
            with open(self.trace_file, "w", encoding="utf-8"):
                pass
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "opencode_run", "arguments": {"prompt": "CONCURRENCY_TRACE s1", "session_id": "ses_shared", "directory": self.tmpdir.name}}},
                "jsonl",
            )
            srv.handle_message(
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "opencode_run", "arguments": {"prompt": "CONCURRENCY_TRACE s2", "session_id": "ses_shared", "directory": self.tmpdir.name}}},
                "jsonl",
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                lines = [l for l in out_buf.getvalue().splitlines() if l.strip()]
                if len(lines) >= 4:
                    break
                time.sleep(0.02)

            intervals = []
            with open(self.trace_file, encoding="utf-8") as fh:
                for row in fh.read().splitlines():
                    _, s, e = row.split("|")
                    intervals.append((float(s), float(e)))
            self.assertEqual(len(intervals), 2)
            intervals.sort()
            self.assertLessEqual(intervals[0][1], intervals[1][0] + 0.01, f"Same-session calls overlapped: {intervals}")
        finally:
            srv.cancel_all()
            srv._executor.shutdown(wait=True)
            srv._control_executor.shutdown(wait=True)
            srv.handlers.workers.shutdown()


class EmptyHomeIsolationTests(unittest.TestCase):
    """Verify isolated execution under an empty HOME creates nothing in ~/.local/state/opencode-mcp."""

    def test_empty_home_does_not_create_local_state(self) -> None:
        empty_home = tempfile.TemporaryDirectory(prefix="opencode-mcp-empty-home-")
        work_dir = tempfile.TemporaryDirectory(prefix="opencode-mcp-empty-work-")
        self.addCleanup(empty_home.cleanup)
        self.addCleanup(work_dir.cleanup)

        mock_bin = os.path.join(work_dir.name, "mock_opencode.py")
        with open(mock_bin, "w", encoding="utf-8") as fh:
            fh.write(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import json, sys
                    args = sys.argv[1:]
                    if args == ["--version"]:
                        print("opencode 0.0.0-mock")
                    elif args[:2] == ["service", "status"]:
                        print("stopped")
                    elif args[:2] == ["auth", "list"]:
                        print("Alibaba Token Plan  stored")
                    elif args == ["models"]:
                        print("alibaba-token-plan/qwen4-max")
                    elif args and args[0] == "run":
                        print(json.dumps({"type": "text", "sessionID": "ses_iso", "part": {"type": "text", "text": "ok"}}))
                    sys.exit(0)
                    """
                )
            )
        os.chmod(mock_bin, os.stat(mock_bin).st_mode | stat.S_IEXEC)

        with isolated_env(extra_env={"HOME": empty_home.name, "OPENCODE_BIN": mock_bin}) as env:
            server.LOGGER.log("INFO", "empty-home isolation probe")
            out_buf = io.BytesIO()
            transport = server.JsonRpcTransport(stdin_buf=io.BytesIO(), stdout_buf=out_buf)
            srv = server.MCPServer(transport=transport)
            env.track_workers(srv)
            try:
                srv.handle_message(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "opencode_health", "arguments": {}}},
                    "jsonl",
                )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if [line for line in out_buf.getvalue().splitlines() if line.strip()]:
                        break
                    time.sleep(0.02)
            finally:
                srv.cancel_all()
                srv._executor.shutdown(wait=True)
                srv._control_executor.shutdown(wait=True)
                srv.handlers.workers.shutdown()

            lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertFalse(lines[0]["result"].get("isError", False), lines[0])

            # Also verify a fresh server.py subprocess under empty HOME leaves HOME untouched.
            proc = subprocess.Popen(
                [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")],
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
                        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "opencode_health", "arguments": {}}})
                        + "\n"
                    ).encode("utf-8")
                )
                proc.stdin.flush()
                init_resp = json.loads(proc.stdout.readline().decode("utf-8"))
                health_resp = json.loads(proc.stdout.readline().decode("utf-8"))
                self.assertEqual(init_resp["id"], 1)
                self.assertEqual(health_resp["id"], 2)
                self.assertFalse(health_resp["result"].get("isError", False), health_resp)
            finally:
                proc.stdin.close()
                rc = proc.wait(timeout=5)
                proc.stdout.close()
                proc.stderr.close()
                self.assertEqual(rc, 0)

        self.assertFalse(os.path.exists(os.path.join(empty_home.name, ".local", "state", "opencode-mcp")))
        self.assertFalse(os.path.exists(os.path.join(empty_home.name, ".local")))
        self.assertFalse(os.path.exists(os.path.join(empty_home.name, ".config")))
        self.assertEqual(os.listdir(empty_home.name), [])


@unittest.skipUnless(
    os.environ.get("OPENCODE_MCP_RUN_LIVE_TESTS") == "1",
    "Set OPENCODE_MCP_RUN_LIVE_TESTS=1 to run live integration tests",
)
class LiveIntegrationTests(unittest.TestCase):
    """End-to-end stdio integration test against the real local OpenCode CLI."""

    def test_live_multiturn_session_lifecycle(self) -> None:
        env = os.environ.copy()
        env.pop("OPENCODE_BIN", None)
        proc = subprocess.Popen(
            [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        created_session_id: str | None = None

        def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
            payload: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                self.assertTrue(line, "Server closed stdout unexpectedly")
                resp = json.loads(line.decode("utf-8"))
                if resp.get("id") == req_id:
                    return resp

        try:
            init = rpc(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}})
            self.assertEqual(init["result"]["serverInfo"]["name"], "opencode-mcp")
            proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
            proc.stdin.flush()

            tools = rpc(2, "tools/list")["result"]["tools"]
            self.assertEqual(len(tools), 5)

            health = rpc(3, "tools/call", {"name": "opencode_health", "arguments": {}})["result"]
            self.assertFalse(health.get("isError", False), health)
            self.assertIn("alibaba-token-plan", health["structuredContent"]["provider_counts"])

            models = rpc(4, "tools/call", {"name": "opencode_models", "arguments": {"provider": "alibaba-token-plan"}})["result"]
            self.assertFalse(models.get("isError", False), models)
            self.assertGreater(models["structuredContent"]["matching_count"], 0)

            codeword = "ORCHID-7492"
            turn1 = rpc(
                5,
                "tools/call",
                {
                    "name": "opencode_run",
                    "arguments": {
                        "prompt": f"Remember this exact codeword for our next turn: {codeword}. Reply only with ACK.",
                        "model": "alibaba-token-plan/qwen3.8-flash",
                        "agent": "plan",
                        "directory": os.path.dirname(os.path.abspath(__file__)),
                        "archived": True,
                        "timeout_seconds": 60,
                    },
                },
            )["result"]
            self.assertFalse(turn1.get("isError", False), turn1)
            created_session_id = turn1["structuredContent"]["session_id"]
            self.assertIsNotNone(created_session_id)
            self.assertTrue(str(created_session_id).startswith("ses_"))

            turn2 = rpc(
                6,
                "tools/call",
                {
                    "name": "opencode_run",
                    "arguments": {
                        "prompt": "What exact codeword did I ask you to remember in the previous message? Reply with just the codeword.",
                        "session_id": created_session_id,
                        "model": "alibaba-token-plan/qwen3.8-flash",
                        "agent": "plan",
                        "directory": os.path.dirname(os.path.abspath(__file__)),
                        "timeout_seconds": 60,
                    },
                },
            )["result"]
            self.assertFalse(turn2.get("isError", False), turn2)
            self.assertIn(codeword, turn2["structuredContent"]["text"])

            inspected = rpc(
                7,
                "tools/call",
                {"name": "opencode_sessions", "arguments": {"action": "inspect", "session_id": created_session_id, "limit": 5}},
            )["result"]
            self.assertFalse(inspected.get("isError", False), inspected)
            self.assertGreaterEqual(inspected["structuredContent"]["total_messages"], 2)

            deleted = rpc(
                8,
                "tools/call",
                {"name": "opencode_sessions", "arguments": {"action": "delete", "session_id": created_session_id}},
            )["result"]
            self.assertFalse(deleted.get("isError", False), deleted)
            self.assertTrue(deleted["structuredContent"]["deleted"])
            created_session_id = None
        finally:
            if created_session_id:
                subprocess.run(
                    [os.path.expanduser("~/.opencode/bin/opencode"), "session", "delete", created_session_id],
                    capture_output=True,
                    timeout=15,
                )
            proc.stdin.close()
            rc = proc.wait(timeout=10)
            proc.stdout.close()
            proc.stderr.close()
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Tests for opencode-mcp v0.6.2 workers.py: direct spool FDs, cross-process survival &
reconcile, file-based activity tracking, expanded secret redaction, and interrupt state."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
import time
import unittest

import server
from test_helpers import IsolatedEnvMixin
import workers


def _make_mock_worker_script(path: str) -> None:
    code = textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import json, os, sys, time

        args = sys.argv[1:]
        if args == ["models"]:
            print("alibaba-token-plan/glm-5.3")
            sys.exit(0)

        if args and args[0] == "run":
            prompt = args[-1]
            sid = "ses_v62_mock"
            if "--session" in args:
                sid = args[args.index("--session") + 1]

            if "SURVIVAL_6_LINES" in prompt:
                time.sleep(1.2)
                events = [
                    {"type": "step_start", "sessionID": sid, "part": {"type": "step-start"}},
                    {"type": "reasoning", "sessionID": sid, "part": {"type": "reasoning", "text": "THINKING_STEP_2"}},
                    {"type": "tool_use", "sessionID": sid, "part": {"tool": "read", "state": {"status": "completed", "input": {"filePath": "/tmp/demo.py"}}}},
                    {"type": "text", "sessionID": sid, "part": {"type": "text", "text": "LINE_4_ALPHA"}},
                    {"type": "text", "sessionID": sid, "part": {"type": "text", "text": "LINE_5_OMEGA"}},
                    {"type": "step_finish", "sessionID": sid, "part": {"type": "step-finish", "reason": "stop", "tokens": {"input": 42, "output": 17}, "cost": 0.001}},
                ]
                for ev in events:
                    print(json.dumps(ev), flush=True)
                sys.exit(0)

            if "FAST_6_LINES" in prompt:
                time.sleep(1.0)
                events = [
                    {"type": "step_start", "sessionID": sid, "part": {"type": "step-start"}},
                    {"type": "reasoning", "sessionID": sid, "part": {"type": "reasoning", "text": "FAST_REASONING"}},
                    {"type": "tool_use", "sessionID": sid, "part": {"tool": "bash", "state": {"status": "completed", "input": {"command": "echo ok"}}}},
                    {"type": "text", "sessionID": sid, "part": {"type": "text", "text": "FAST_LINE_4"}},
                    {"type": "text", "sessionID": sid, "part": {"type": "text", "text": "FAST_LINE_5"}},
                    {"type": "step_finish", "sessionID": sid, "part": {"type": "step-finish", "reason": "stop", "tokens": {"input": 10, "output": 5}}},
                ]
                for ev in events:
                    print(json.dumps(ev), flush=True)
                sys.exit(0)

            if "ACTIVITY_GROWTH" in prompt:
                time.sleep(0.85)
                print(json.dumps({"type": "step_start", "sessionID": "ses_act_growth", "part": {"type": "step-start"}}), flush=True)
                print(json.dumps({"type": "text", "sessionID": "ses_act_growth", "part": {"type": "text", "text": "CHUNK_1 " + ("a" * 120)}}), flush=True)
                time.sleep(1.0)
                print(json.dumps({"type": "text", "sessionID": "ses_act_growth", "part": {"type": "text", "text": "CHUNK_2"}}), flush=True)
                print(json.dumps({"type": "step_finish", "sessionID": "ses_act_growth", "part": {"type": "step-finish", "reason": "stop"}}), flush=True)
                sys.exit(0)

            if "INTERRUPT_HOLD" in prompt:
                print(json.dumps({"type": "step_start", "sessionID": sid, "part": {"type": "step-start"}}), flush=True)
                time.sleep(15)
                sys.exit(0)

            if "REDACT_PAYLOAD:" in prompt:
                payload = prompt.split("REDACT_PAYLOAD:", 1)[1]
                print(json.dumps({"type": "step_start", "sessionID": sid, "part": {"type": "step-start"}}), flush=True)
                print(json.dumps({"type": "reasoning", "sessionID": sid, "part": {"type": "reasoning", "text": "R:" + payload}}), flush=True)
                print(json.dumps({"type": "text", "sessionID": sid, "part": {"type": "text", "text": "T:" + payload}}), flush=True)
                print("NONJSON:" + payload, flush=True)
                print("STDERR:" + payload, file=sys.stderr, flush=True)
                print(json.dumps({"type": "step_finish", "sessionID": sid, "part": {"type": "step-finish", "reason": "stop", "tokens": {"input": 11, "output": 7}}}), flush=True)
                sys.exit(0)

        sys.exit(0)
        """
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class V62WorkersTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify v0.6.2 worker direct FDs, cross-process survival, reconcile, redaction, and interrupt."""

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = os.path.join(self.tmpdir.name, "work")
        os.makedirs(self.work_dir, exist_ok=True)
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")
        _make_mock_worker_script(self.mock_bin)
        self.set_env("OPENCODE_BIN", self.mock_bin)

    def _new_registry(self) -> workers.WorkerRegistry:
        return self.track_workers(
            workers.WorkerRegistry(
                lambda: self.mock_bin,
                lambda: os.environ.copy(),
                lambda: self.work_dir,
                state_root=self.state_dir,
            )
        )

    def _start_bg(self, reg: workers.WorkerRegistry, prompt: str, **extra) -> dict:
        cli_args = ["run", "--format", "json", "--auto", "--model", "alibaba-token-plan/glm-5.3", "--agent", "plan", "--", prompt]
        return reg.start_worker(
            cli_args=cli_args,
            work_dir=self.work_dir,
            model="alibaba-token-plan/glm-5.3",
            provider_id="alibaba-token-plan",
            agent="plan",
            role="fast",
            prompt=prompt,
            session_id=None,
            fork=False,
            worktree=False,
            worktree_name=None,
            run_in_background=True,
            group=None,
            wall_timeout_seconds=30,
            inactivity_timeout_seconds=20,
            on_rpc_timeout="promote",
            thinking=True,
            **extra,
        )

    def test_cross_process_survival_reattach_and_wait(self) -> None:
        reg1 = self._new_registry()
        started = self._start_bg(reg1, "SURVIVAL_6_LINES")
        w0 = started["worker"]
        wid = w0["worker_id"]
        pid = w0["pid"]
        st = w0["proc_starttime"]
        self.assertEqual(started["mode"], "background_started")
        self.assertEqual(w0["state"], "RUNNING")
        self.assertTrue(pid and st)
        self.assertTrue(workers.is_process_alive(pid, st))

        # Shut down reg1 immediately while child is still sleeping ~1.2s
        reg1.shutdown()
        self.assertTrue(workers.is_process_alive(pid, st))

        # Immediately start reg2 pointing at same state_root and wait for recovery
        reg2 = self._new_registry()
        snap_mid = reg2.get_worker_snapshot(wid)
        self.assertEqual(snap_mid["state"], "RUNNING")

        waited = reg2.wait_workers(worker_ids=[wid], wait_seconds=10)
        self.assertTrue(waited["completed"])
        w = waited["workers"][0]
        self.assertEqual(w["state"], "DONE")
        self.assertEqual(w["session_id"], "ses_v62_mock")
        self.assertEqual(w["reasoning"], "THINKING_STEP_2")
        self.assertEqual(len(w["tools_used"]), 1)
        self.assertEqual(w["tools_used"][0]["tool"], "read")
        self.assertIn("LINE_4_ALPHA", w["text"])
        self.assertIn("LINE_5_OMEGA", w["text"])
        self.assertEqual(w["finish_reasons"], ["stop"])
        self.assertEqual(w["tokens"]["input"], 42)
        self.assertEqual(w["tokens"]["output"], 17)
        self.assertGreater(w["stdout_bytes"], 0)

    def test_reconcile_finalizes_exited_pid_on_init_and_after_init(self) -> None:
        # 1) Child exits after reg1 shutdown before reg2 initializes -> finalized during reg2.__init__()
        reg1 = self._new_registry()
        started1 = self._start_bg(reg1, "FAST_6_LINES")
        wid1 = started1["worker"]["worker_id"]
        pid1 = started1["worker"]["pid"]
        st1 = started1["worker"]["proc_starttime"]
        reg1.shutdown()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and workers.is_process_alive(pid1, st1):
            time.sleep(0.05)
        self.assertFalse(workers.is_process_alive(pid1, st1))

        reg2 = self._new_registry()
        snap1 = reg2.get_worker_snapshot(wid1)
        self.assertEqual(snap1["state"], "DONE")
        self.assertIn("FAST_LINE_4", snap1["text"])
        self.assertIn("FAST_LINE_5", snap1["text"])
        self.assertEqual(snap1["reasoning"], "FAST_REASONING")
        self.assertEqual(snap1["finish_reasons"], ["stop"])

        # 2) Reattach while child is alive, stop reaper so reconcile() itself finalizes after child exits
        reg3 = self._new_registry()
        started2 = self._start_bg(reg3, "SURVIVAL_6_LINES")
        wid2 = started2["worker"]["worker_id"]
        pid2 = started2["worker"]["pid"]
        st2 = started2["worker"]["proc_starttime"]
        reg3.shutdown()

        reg4 = self._new_registry()
        self.assertEqual(reg4.get_worker_snapshot(wid2)["state"], "RUNNING")
        # Pause background reaper so we deterministically exercise reg4.reconcile() directly
        reg4._stop_event.set()
        reg4._reaper_thread.join(timeout=2.0)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and workers.is_process_alive(pid2, st2):
            time.sleep(0.05)
        self.assertFalse(workers.is_process_alive(pid2, st2))

        rec_summary = reg4.reconcile()
        self.assertEqual(rec_summary["finalized"], 1)
        self.assertEqual(rec_summary["reattached"], 0)
        snap2 = reg4.get_worker_snapshot(wid2)
        self.assertEqual(snap2["state"], "DONE")
        self.assertIn("LINE_4_ALPHA", snap2["text"])
        self.assertIn("LINE_5_OMEGA", snap2["text"])

    def test_reconcile_empty_spool_lost_and_api_fallback(self) -> None:
        reg = self._new_registry()
        wid_lost = "wrk_" + ("a" * 16)
        wid_api = "wrk_" + ("b" * 16)
        for wid, sid in ((wid_lost, None), (wid_api, "ses_from_api")):
            stdout_p = reg._safe_worker_path(wid, ".stdout.ndjson")
            stderr_p = reg._safe_worker_path(wid, ".stderr.log")
            with open(stdout_p, "w", encoding="utf-8"):
                pass
            with open(stderr_p, "w", encoding="utf-8"):
                pass
            rec = {
                "worker_id": wid,
                "state": "RUNNING",
                "is_background": True,
                "promoted_to_background": False,
                "blind": False,
                "group": "",
                "model": "alibaba-token-plan/glm-5.3",
                "provider_id": "alibaba-token-plan",
                "lineage": "",
                "lightweight": False,
                "agent": "plan",
                "role": "fast",
                "directory": self.work_dir,
                "worktree": False,
                "worktree_name": "",
                "worktree_directory": "",
                "worktree_branch": "",
                "worktree_unresolved": False,
                "worktree_cleaned_up": False,
                "base_commit": "",
                "git_summary": None,
                "auto_fallback": False,
                "fallback_history": [],
                "session_id": sid,
                "parent_session_id": None,
                "thinking": False,
                "created_at": time.time() - 10,
                "started_at": time.time() - 10,
                "finished_at": None,
                "last_activity_at": time.time() - 10,
                "wall_timeout_seconds": 30,
                "inactivity_timeout_seconds": 20,
                "wall_deadline_at": time.time() + 20,
                "pid": 99999999,
                "proc_starttime": 1,
                "returncode": None,
                "stalled": False,
                "silent_seconds": 0,
                "cancel_confirmed": None,
                "termination_reason": None,
                "stdout_path": stdout_p,
                "stderr_path": stderr_p,
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "truncated": False,
                "turn_count": 1,
                "queued_prompts": [],
                "queue_state": "IDLE",
                "text": "",
                "reasoning": "",
                "tools_used": [],
                "errors": [],
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0},
                "cost": 0.0,
                "finish_reasons": [],
                "non_json": "",
            }
            reg._persist_record(rec)

        reg._fetch_session_info_api = lambda sid: (  # type: ignore[method-assign]
            {"outcome": "completed", "text": "RECOVERED_FROM_API"} if sid == "ses_from_api" else None
        )
        res = reg.reconcile()
        self.assertEqual(res["finalized"], 2)
        self.assertEqual(reg.get_worker_snapshot(wid_lost)["state"], "LOST")
        snap_api = reg.get_worker_snapshot(wid_api)
        self.assertEqual(snap_api["state"], "DONE")
        self.assertEqual(snap_api["text"], "RECOVERED_FROM_API")

    def test_interrupted_reason_yields_interrupted_in_wait_turn_and_reconcile(self) -> None:
        # 1) _wait_turn path (both via ToolHandlers action="interrupt" and direct _finalize_exited_worker)
        h = self.track_workers(server.ToolHandlers(server.OpenCodeRunner(), server.SessionLockRegistry()))
        started = h.handle_run(
            {"prompt": "INTERRUPT_HOLD", "agent": "plan", "directory": self.work_dir, "run_in_background": True},
            server.InFlightRequest(1),
        )
        wid = started["structured"]["worker_id"]
        inter = h.handle_opencode_workers(
            {"action": "interrupt", "worker_id": wid},
            server.InFlightRequest(2),
        )
        self.assertEqual(inter["structured"]["worker"]["state"], "INTERRUPTED")
        self.assertEqual(inter["structured"]["worker"]["termination_reason"], "interrupted")

        # Explicitly verify _wait_turn setting termination_reason="interrupted" before natural non-zero exit
        reg = self._new_registry()
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys,time; time.sleep(0.2); sys.exit(1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        wid_wt = "wrk_" + ("c" * 16)
        stdout_p = reg._safe_worker_path(wid_wt, ".stdout.ndjson")
        stderr_p = reg._safe_worker_path(wid_wt, ".stderr.log")
        with open(stdout_p, "w", encoding="utf-8"):
            pass
        with open(stderr_p, "w", encoding="utf-8"):
            pass
        with reg._lock:
            reg._workers[wid_wt] = {
                "worker_id": wid_wt,
                "state": "RUNNING",
                "directory": self.work_dir,
                "worktree": False,
                "worktree_name": "",
                "worktree_directory": "",
                "worktree_branch": "",
                "worktree_unresolved": False,
                "base_commit": "",
                "model": "alibaba-token-plan/glm-5.3",
                "provider_id": "alibaba-token-plan",
                "started_at": time.time(),
                "finished_at": None,
                "last_activity_at": time.time(),
                "termination_reason": "interrupted",
                "stdout_path": stdout_p,
                "stderr_path": stderr_p,
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "truncated": False,
                "queued_prompts": ["next"],
                "queue_state": "QUEUED",
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0},
                "cost": 0.0,
                "text": "",
                "reasoning": "",
                "tools_used": [],
                "errors": [],
                "finish_reasons": [],
                "non_json": "",
            }
            reg._turn_events[wid_wt] = threading.Event()
        rc = proc.wait()
        final_state = reg._finalize_exited_worker(wid_wt, rc=rc)
        self.assertEqual(final_state, "INTERRUPTED")
        snap_wt = reg.get_worker_snapshot(wid_wt)
        self.assertEqual(snap_wt["state"], "INTERRUPTED")
        self.assertEqual(snap_wt["queue_state"], "BLOCKED")

        # 2) reconcile() path with dead PID and termination_reason="interrupted"
        wid_rec = "wrk_" + ("d" * 16)
        stdout_r = reg._safe_worker_path(wid_rec, ".stdout.ndjson")
        stderr_r = reg._safe_worker_path(wid_rec, ".stderr.log")
        with open(stdout_r, "w", encoding="utf-8"):
            pass
        with open(stderr_r, "w", encoding="utf-8"):
            pass
        reg._persist_record(
            {
                "worker_id": wid_rec,
                "state": "RUNNING",
                "directory": self.work_dir,
                "worktree": False,
                "worktree_name": "",
                "worktree_directory": "",
                "worktree_branch": "",
                "worktree_unresolved": False,
                "base_commit": "",
                "model": "alibaba-token-plan/glm-5.3",
                "provider_id": "alibaba-token-plan",
                "started_at": time.time() - 5,
                "finished_at": None,
                "last_activity_at": time.time() - 5,
                "pid": 99999998,
                "proc_starttime": 1,
                "termination_reason": "interrupted",
                "stdout_path": stdout_r,
                "stderr_path": stderr_r,
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "truncated": False,
                "queued_prompts": [],
                "queue_state": "IDLE",
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0},
                "cost": 0.0,
                "text": "",
                "reasoning": "",
                "tools_used": [],
                "errors": [],
                "finish_reasons": [],
                "non_json": "",
            }
        )
        reg_new = self._new_registry()
        self.assertEqual(reg_new.get_worker_snapshot(wid_rec)["state"], "INTERRUPTED")

    def test_expanded_secret_redaction_and_safe_urls(self) -> None:
        tg_raw = "123456789:" + ("A" * 35)
        tg_bot = "bot987654321:" + ("B" * 35)
        jwt = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3OCJ9." + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6y"
        aws_akia = "AKIA" + "IOSFODNN7EXAMPLE"
        aws_asia = "ASIA" + "IOSFODNN7EXAMPLE"
        sk_proj = "sk-proj-" + "a1b2c3d4e5f6g7h8i9j0"
        sk_ant = "sk-ant-" + "api03_abcDEF1234567890"
        gh_pat = "github_pat_" + "11ABCDEFG_0123456789abcdef"
        safe_url = "https://api.telegram.org/bots/api"

        sample = (
            f"docs={safe_url} tg1={tg_raw} tg2=https://api.telegram.org/{tg_bot}/getMe "
            f"jwt={jwt} aws1={aws_akia} aws2={aws_asia} "
            f"p={sk_proj} a={sk_ant} gh={gh_pat} "
            f'MY_API_KEY=secret123 DB_PASSWORD="pass word" AUTH_KEY: tok_val_99 '
            f"Tokens: in=10, out=5"
        )
        red = workers.redact_secrets(sample)
        for secret in (
            tg_raw,
            tg_bot,
            jwt,
            aws_akia,
            aws_asia,
            sk_proj,
            sk_ant,
            gh_pat,
            "secret123",
            "pass word",
            "tok_val_99",
        ):
            self.assertNotIn(secret, red)
        self.assertIn(safe_url, red)
        self.assertIn("MY_API_KEY=[REDACTED]", red)
        self.assertIn('DB_PASSWORD="[REDACTED]"', red)
        self.assertIn("AUTH_KEY: [REDACTED]", red)
        self.assertIn("Tokens: in=10, out=5", red)

        # Test parse_run_events redacts text, reasoning, non_json, errors, and tool summaries
        ndjson = "\n".join(
            [
                json.dumps({"type": "text", "sessionID": "ses_red", "part": {"text": f"t {tg_raw} {safe_url} MY_API_KEY=secret123"}}),
                json.dumps({"type": "reasoning", "part": {"text": f"r {jwt} {aws_akia}"}}),
                json.dumps({"type": "tool_use", "part": {"tool": "bash", "state": {"status": "ok", "input": {"command": f"echo {gh_pat}"}}}}),
                json.dumps({"type": "error", "error": {"type": "auth", "message": f"bad {sk_proj}"}}),
                json.dumps({"type": "step_finish", "part": {"reason": "stop", "tokens": {"input": 10, "output": 5}}}),
                f"nonjson {aws_asia} {sk_ant}",
            ]
        )
        parsed = workers.parse_run_events(ndjson)
        self.assertIn(safe_url, parsed["text"])
        self.assertIn("MY_API_KEY=[REDACTED]", parsed["text"])
        self.assertEqual(parsed["tokens"]["input"], 10)
        self.assertEqual(parsed["tokens"]["output"], 5)
        for field in (
            parsed["text"],
            parsed["reasoning"],
            parsed["non_json"],
            parsed["tools_used"][0]["summary"],
            parsed["errors"][0]["message"],
            parsed["errors"][0]["raw"],
        ):
            for secret in (tg_raw, jwt, aws_akia, aws_asia, sk_proj, sk_ant, gh_pat, "secret123"):
                self.assertNotIn(secret, field)

        # End-to-end get_worker_snapshot & disk spool redaction
        reg = self._new_registry()
        cli_args = [
            "run", "--format", "json", "--auto", "--model", "alibaba-token-plan/glm-5.3", "--agent", "plan", "--",
            f"REDACT_PAYLOAD:{safe_url} {tg_raw} {jwt} {aws_akia} {sk_proj} {gh_pat} MY_API_KEY=secret123",
        ]
        res = reg.start_worker(
            cli_args=cli_args,
            work_dir=self.work_dir,
            model="alibaba-token-plan/glm-5.3",
            provider_id="alibaba-token-plan",
            agent="plan",
            role="fast",
            prompt="REDACT",
            session_id=None,
            fork=False,
            worktree=False,
            worktree_name=None,
            run_in_background=False,
            group=None,
            wall_timeout_seconds=30,
            inactivity_timeout_seconds=20,
            on_rpc_timeout="hard",
            thinking=True,
        )
        snap = res["worker"]
        self.assertEqual(snap["state"], "DONE")
        self.assertIn(safe_url, snap["text"])
        self.assertIn("MY_API_KEY=[REDACTED]", snap["text"])
        for blob in (snap["text"], snap["reasoning"], snap["non_json"], snap["stderr_tail"]):
            for secret in (tg_raw, jwt, aws_akia, sk_proj, gh_pat, "secret123"):
                self.assertNotIn(secret, blob)
        self.assertEqual(os.stat(snap["stdout_path"]).st_mode & 0o777, 0o600)
        with open(snap["stdout_path"], encoding="utf-8") as fh:
            raw_disk = fh.read()
        for secret in (tg_raw, jwt, aws_akia, sk_proj, gh_pat, "secret123"):
            self.assertNotIn(secret, raw_disk)

    def test_activity_tracking_spool_cap_and_session_validation(self) -> None:
        reg = self._new_registry()
        started = self._start_bg(reg, "ACTIVITY_GROWTH")
        wid = started["worker"]["worker_id"]

        # Wait until CHUNK_1 is written while worker is still sleeping 1.0s
        snap0 = started["worker"]
        wid = snap0["worker_id"]
        initial_act = snap0["last_activity_at"]
        self.assertEqual(snap0["stdout_bytes"], 0)
        self.assertIsNone(snap0["session_id"])

        deadline = time.monotonic() + 3.0
        snap_mid = snap0
        while time.monotonic() < deadline:
            snap_mid = reg.get_worker_snapshot(wid)
            if snap_mid["stdout_bytes"] > 0 and snap_mid["state"] == "RUNNING":
                break
            time.sleep(0.05)

        self.assertEqual(snap_mid["state"], "RUNNING")
        self.assertGreater(snap_mid["stdout_bytes"], 0)
        self.assertGreater(snap_mid["last_activity_at"], initial_act)
        self.assertFalse(snap_mid["stalled"])
        self.assertEqual(snap_mid["session_id"], "ses_act_growth")

        # Simulate stalled=True then advance mtime via _reap_once
        with reg._lock:
            reg._workers[wid]["stalled"] = True
            prev_act = reg._workers[wid]["last_activity_at"]
            future_mtime = prev_act + 5.0
            os.utime(reg._workers[wid]["stdout_path"], (future_mtime, future_mtime))
        reg._reap_once()
        snap_reaped = reg.get_worker_snapshot(wid)
        self.assertGreaterEqual(snap_reaped["last_activity_at"], future_mtime)
        self.assertFalse(snap_reaped["stalled"])

        waited = reg.wait_workers(worker_ids=[wid], wait_seconds=10)
        self.assertEqual(waited["workers"][0]["state"], "DONE")
        self.assertIn("CHUNK_2", waited["workers"][0]["text"])

        # Verify MAX_OUTPUT_BYTES cap in _parse_worker_spool drops only cut-off partial line
        wid_cap = "wrk_" + ("e" * 16)
        out_p = reg._safe_worker_path(wid_cap, ".stdout.ndjson")
        err_p = reg._safe_worker_path(wid_cap, ".stderr.log")
        line1 = json.dumps({"type": "text", "part": {"text": "FIRST_OK"}}) + "\n"
        line2 = json.dumps({"type": "text", "part": {"text": "SECOND_" + ("Z" * 200)}}) + "\n"
        with open(out_p, "w", encoding="utf-8") as fh:
            fh.write(line1 + line2)
        with open(err_p, "w", encoding="utf-8"):
            pass
        with reg._lock:
            reg._workers[wid_cap] = {"stdout_path": out_p, "stderr_path": err_p}

        orig_max = workers.MAX_OUTPUT_BYTES
        workers.MAX_OUTPUT_BYTES = len(line1) + 20
        try:
            parsed_cap = reg._parse_worker_spool(wid_cap)
        finally:
            workers.MAX_OUTPUT_BYTES = orig_max
        self.assertIsNotNone(parsed_cap)
        assert parsed_cap is not None
        self.assertTrue(parsed_cap["truncated"])
        self.assertEqual(parsed_cap["stdout_bytes"], len(line1) + len(line2))
        self.assertEqual(parsed_cap["text"], "FIRST_OK")
        self.assertEqual(parsed_cap["non_json"], "")

        # Verify validate_safe_session_id allow_reserved flag & SAFE_ID_RE
        self.assertTrue(workers.SAFE_ID_RE.fullmatch("ses_ok_123"))
        self.assertEqual(workers.validate_safe_session_id("ses_ok_123"), "ses_ok_123")
        with self.assertRaises(workers.WorkerExecutionError) as ctx_res:
            workers.validate_safe_session_id("sestelegram-1")
        self.assertEqual(ctx_res.exception.details["code"], "reserved_session")
        self.assertEqual(
            workers.validate_safe_session_id("sestelegram-1", allow_reserved=True),
            "sestelegram-1",
        )
        with self.assertRaises(workers.WorkerExecutionError) as ctx_dash:
            workers.validate_safe_session_id("-h")
        self.assertEqual(ctx_dash.exception.details["code"], "invalid_args")


if __name__ == "__main__":
    unittest.main(verbosity=2)

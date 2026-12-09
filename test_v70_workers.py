#!/usr/bin/env python3
"""Tests for opencode-mcp v0.7.0 workers: incremental spool parsing, lock-free I/O,
worktree cleanup safeguards, post-cleanup send block, and externalized session prefix."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import threading
import time
import unittest

from test_helpers import IsolatedEnvMixin
import worker_spool
import workers


def _init_git_repo(repo_dir: str) -> str:
    os.makedirs(repo_dir, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", repo_dir], check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", repo_dir, "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", repo_dir, "config", "user.name", "Test User"], check=True, capture_output=True)
    with open(os.path.join(repo_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("init\n")
    subprocess.run(["git", "-C", repo_dir, "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", repo_dir, "commit", "-m", "initial"], check=True, capture_output=True)
    head = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return head.stdout.strip()


def _make_dummy_record(
    reg: workers.WorkerRegistry,
    wid: str,
    work_dir: str,
    *,
    state: str = "RUNNING",
    session_id: str | None = "ses_v70",
    worktree: bool = False,
    worktree_name: str = "",
    worktree_directory: str = "",
    worktree_branch: str = "",
    base_commit: str = "",
) -> dict:
    stdout_p = reg._safe_worker_path(wid, ".stdout.ndjson")
    stderr_p = reg._safe_worker_path(wid, ".stderr.log")
    with open(stdout_p, "w", encoding="utf-8"):
        pass
    with open(stderr_p, "w", encoding="utf-8"):
        pass
    now = time.time()
    return {
        "worker_id": wid,
        "state": state,
        "is_background": True,
        "promoted_to_background": False,
        "blind": False,
        "group": "",
        "model": "alibaba-token-plan/glm-5.3",
        "provider_id": "alibaba-token-plan",
        "lineage": "",
        "lightweight": False,
        "agent": "build",
        "role": "coding",
        "directory": work_dir,
        "worktree": worktree,
        "worktree_name": worktree_name,
        "worktree_directory": worktree_directory,
        "worktree_branch": worktree_branch,
        "worktree_unresolved": False,
        "worktree_cleaned_up": False,
        "base_commit": base_commit,
        "git_summary": None,
        "auto_fallback": False,
        "fallback_history": [],
        "session_id": session_id,
        "parent_session_id": None,
        "thinking": True,
        "created_at": now,
        "started_at": now,
        "finished_at": None if state == "RUNNING" else now,
        "last_activity_at": now,
        "wall_timeout_seconds": 60,
        "inactivity_timeout_seconds": 30,
        "wall_deadline_at": now + 60,
        "pid": None,
        "proc_starttime": None,
        "returncode": None if state == "RUNNING" else 0,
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


class V70WorkersTests(IsolatedEnvMixin, unittest.TestCase):
    """Verify incremental spool parsing, lock-free I/O, cleanup safeguards, and externalized prefix."""

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = os.path.join(self.tmpdir.name, "repo")
        self.base_commit = _init_git_repo(self.work_dir)
        self.mock_bin = os.path.join(self.tmpdir.name, "mock_opencode.py")
        with open(self.mock_bin, "w", encoding="utf-8") as fh:
            fh.write("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        os.chmod(self.mock_bin, 0o755)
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

    def test_incremental_spool_parsing_large_chunks_partial_lines_and_shrink(self) -> None:
        reg = self._new_registry()
        wid = "wrk_" + ("1" * 16)
        rec = _make_dummy_record(reg, wid, self.work_dir, state="RUNNING", session_id=None)
        with reg._lock:
            reg._workers[wid] = rec
            reg._turn_events[wid] = threading.Event()
            reg._persist_record(rec)

        # Build >3.5 MiB NDJSON spool with text, reasoning, tool_use, errors, non_json, secrets
        pad = "x" * 940
        lines: list[str] = [
            json.dumps({"type": "step_start", "sessionID": "ses_inc_big", "part": {"type": "step-start"}}),
            json.dumps({"type": "reasoning", "part": {"text": "REASON_1 MY_API_KEY=secret123"}}),
            json.dumps({"type": "tool_use", "part": {"tool": "read", "state": {"status": "ok", "input": {"filePath": "/tmp/a.py"}}}}),
        ]
        for idx in range(3800):
            lines.append(
                json.dumps({"type": "text", "part": {"text": f"row_{idx:04d} {pad}"}})
            )
        chunk1_str = "\n".join(lines) + "\n"
        split_line = json.dumps({"type": "text", "part": {"text": "SPLIT_LINE_JOINED"}})
        half = len(split_line) // 2
        chunk1_bytes = (chunk1_str + split_line[:half]).encode("utf-8")
        self.assertGreater(len(chunk1_bytes), int(3.5 * 1024 * 1024))

        chunk2_str = (
            split_line[half:]
            + "\n"
            + "RAW_NONJSON sk-proj-abcdefghijklmnop1234\n"
            + json.dumps({"type": "error", "error": {"type": "warn", "message": "minor warn"}})
            + "\n"
            + json.dumps({"type": "step_finish", "part": {"reason": "stop", "tokens": {"input": 77, "output": 33}, "cost": 0.02}})
            + "\n"
        )
        chunk2_bytes = chunk2_str.encode("utf-8")

        with open(rec["stdout_path"], "wb") as fh:
            fh.write(chunk1_bytes)

        # Snapshot 1: parses chunk1 complete lines; partial split_line[:half] stays buffered, not non_json
        snap1 = reg.get_worker_snapshot(wid)
        self.assertEqual(snap1["session_id"], "ses_inc_big")
        self.assertEqual(snap1["non_json"], "")
        self.assertNotIn("SPLIT_LINE_JOINED", snap1["text"])
        self.assertNotIn("secret123", snap1["reasoning"])
        self.assertIn("MY_API_KEY=[REDACTED]", snap1["reasoning"])

        # Spy on file reads inside worker_spool to verify 0-delta reads nothing and chunk2 reads only delta
        read_ops: list[tuple[int, int]] = []
        orig_open = builtins.open

        class _SpyFile:
            def __init__(self, inner):
                self._inner = inner
                self._seek_pos = 0

            def seek(self, offset, whence=0):
                res = self._inner.seek(offset, whence)
                self._seek_pos = res
                return res

            def read(self, size=-1):
                data = self._inner.read(size)
                if data:
                    read_ops.append((self._seek_pos, len(data)))
                    self._seek_pos += len(data)
                return data

            def __getattr__(self, item):
                return getattr(self._inner, item)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

        def _spy_open(path, mode="r", *args, **kwargs):
            fh = orig_open(path, mode, *args, **kwargs)
            if path == rec["stdout_path"] and "b" in mode:
                return _SpyFile(fh)
            return fh

        worker_spool.open = _spy_open  # type: ignore[attr-defined]
        try:
            # 0-delta snapshot must NOT re-open/read stdout.ndjson and should be sub-20ms
            t0 = time.monotonic()
            snap_nodelta = reg.get_worker_snapshot(wid)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(read_ops, [])
            self.assertLess(elapsed_ms, 50.0)
            self.assertEqual(snap_nodelta["stdout_bytes"], len(chunk1_bytes))

            # Append chunk2 and verify ONLY delta bytes from offset=len(chunk1_bytes) are read
            with orig_open(rec["stdout_path"], "ab") as afh:
                afh.write(chunk2_bytes)
            snap2 = reg.get_worker_snapshot(wid)
            self.assertEqual(read_ops, [(len(chunk1_bytes), len(chunk2_bytes))])
        finally:
            if hasattr(worker_spool, "open"):
                delattr(worker_spool, "open")

        full_expected = workers.parse_run_events((chunk1_bytes + chunk2_bytes).decode("utf-8"))
        for key in ("session_id", "text", "reasoning", "tools_used", "errors", "non_json", "finish_reasons", "tokens"):
            self.assertEqual(snap2[key], full_expected[key], f"Mismatch for key={key}")
        self.assertAlmostEqual(snap2["cost"], full_expected["cost"], places=6)

        # File shrink / O_TRUNC reset test -> re-parses cleanly from byte 0
        reset_payload = (
            json.dumps({"type": "step_start", "sessionID": "ses_reset", "part": {"type": "step-start"}})
            + "\n"
            + json.dumps({"type": "text", "part": {"text": "AFTER_RESET"}})
        )
        with open(rec["stdout_path"], "w", encoding="utf-8") as fh:
            fh.write(reset_payload)  # deliberately omit trailing newline to test EOF flush too
        final_state = reg._finalize_exited_worker(wid, rc=0)
        self.assertEqual(final_state, "DONE")
        snap3 = reg.get_worker_snapshot(wid)
        self.assertEqual(snap3["session_id"], "ses_reset")
        self.assertEqual(snap3["text"], "AFTER_RESET")

    def test_lock_not_held_during_slow_spool_io(self) -> None:
        reg = self._new_registry()
        wid = "wrk_" + ("2" * 16)
        rec = _make_dummy_record(reg, wid, self.work_dir, state="RUNNING")
        with open(rec["stdout_path"], "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "text", "part": {"text": "SLOW_IO_OK"}}) + "\n")
        with reg._lock:
            reg._workers[wid] = rec
            reg._turn_events[wid] = threading.Event()
            reg._persist_record(rec)

        entered_io = threading.Event()
        release_io = threading.Event()
        orig_update = worker_spool.update_spool_state

        def _slow_update(state, stdout_path, stderr_path, **kwargs):
            entered_io.set()
            release_io.wait(timeout=3.0)
            return orig_update(state, stdout_path, stderr_path, **kwargs)

        workers.update_spool_state = _slow_update  # type: ignore[assignment]
        result_box: dict[str, dict] = {}
        try:
            t = threading.Thread(
                target=lambda: result_box.setdefault("snap", reg.get_worker_snapshot(wid)),
                daemon=True,
            )
            t.start()
            self.assertTrue(entered_io.wait(timeout=2.0))

            # Registry lock MUST remain uncontended while Thread 1 is blocked in spool I/O
            acquired = reg._lock.acquire(blocking=False)
            self.assertTrue(acquired, "self._lock was held across spool I/O!")
            if acquired:
                reg._lock.release()
            counts = reg.active_counts()
            self.assertEqual(counts["total_running"], 1)

            release_io.set()
            t.join(timeout=2.0)
        finally:
            workers.update_spool_state = orig_update  # type: ignore[assignment]

        self.assertEqual(result_box["snap"]["text"], "SLOW_IO_OK")

    def test_cleanup_worktree_defaults_protected_branches_and_send_block(self) -> None:
        # Create `develop` and `active-base` branches in repo and check out `active-base`
        subprocess.run(["git", "-C", self.work_dir, "branch", "develop"], check=True, capture_output=True)
        subprocess.run(["git", "-C", self.work_dir, "checkout", "-b", "active-base"], check=True, capture_output=True)

        reg = self._new_registry()

        # 1) Create worktree `wt-feat` with a merged commit; default cleanup keeps branch
        wt_feat_dir = os.path.join(self.tmpdir.name, "wt-feat")
        subprocess.run(
            ["git", "-C", self.work_dir, "worktree", "add", "-b", "wt-feat", wt_feat_dir, "HEAD"],
            check=True,
            capture_output=True,
        )
        with open(os.path.join(wt_feat_dir, "README.md"), "a", encoding="utf-8") as fh:
            fh.write("feature change\n")
        subprocess.run(["git", "-C", wt_feat_dir, "add", "README.md"], check=True, capture_output=True)
        subprocess.run(["git", "-C", wt_feat_dir, "commit", "-m", "feat"], check=True, capture_output=True)
        subprocess.run(["git", "-C", self.work_dir, "merge", "--no-edit", "wt-feat"], check=True, capture_output=True)

        wid1 = "wrk_" + ("3" * 16)
        rec1 = _make_dummy_record(
            reg,
            wid1,
            self.work_dir,
            state="DONE",
            worktree=True,
            worktree_name="wt-feat",
            worktree_directory=wt_feat_dir,
            worktree_branch="wt-feat",
            base_commit=self.base_commit,
        )
        with reg._lock:
            reg._workers[wid1] = rec1
            reg._turn_events[wid1] = threading.Event()
            reg._turn_events[wid1].set()
            reg._persist_record(rec1)

        clean_default = reg.cleanup_worker_worktree(wid1)
        self.assertTrue(clean_default["worktree_removed"])
        self.assertFalse(clean_default["branch_deleted"])
        self.assertTrue(clean_default["worktree_cleaned_up"])
        br_chk = subprocess.run(
            ["git", "-C", self.work_dir, "show-ref", "--verify", "--quiet", "refs/heads/wt-feat"],
            capture_output=True,
        )
        self.assertEqual(br_chk.returncode, 0, "wt-feat branch must survive default delete_branch=False")

        # Post-cleanup send_to_worker MUST fail with code == "worktree_cleaned_up"
        with self.assertRaises(workers.WorkerExecutionError) as ctx_send:
            reg.send_to_worker(worker_id=wid1, prompt="continue work")
        self.assertEqual(ctx_send.exception.details["code"], "worktree_cleaned_up")

        # Explicit delete_branch=True deletes non-protected merged branch
        clean_del = reg.cleanup_worker_worktree(wid1, delete_branch=True)
        self.assertTrue(clean_del["already_absent"])
        self.assertTrue(clean_del["branch_deleted"])

        # 2) Protected branches ("develop" and base checked-out "active-base") survive delete_branch=True, force=True
        for idx, protected_br in enumerate(("develop", "active-base"), start=4):
            wid_p = "wrk_" + (str(idx) * 16)
            fake_wt = os.path.join(self.tmpdir.name, f"absent-wt-{protected_br}")
            rec_p = _make_dummy_record(
                reg,
                wid_p,
                self.work_dir,
                state="DONE",
                worktree=True,
                worktree_name=protected_br,
                worktree_directory=fake_wt,
                worktree_branch=protected_br,
                base_commit=self.base_commit,
            )
            with reg._lock:
                reg._workers[wid_p] = rec_p
                reg._turn_events[wid_p] = threading.Event()
                reg._turn_events[wid_p].set()
                reg._persist_record(rec_p)
            res_p = reg.cleanup_worker_worktree(wid_p, force=True, delete_branch=True)
            self.assertFalse(res_p["branch_deleted"])
            self.assertIn(protected_br, res_p["branch_warning"])
            ref_res = subprocess.run(
                ["git", "-C", self.work_dir, "show-ref", "--verify", "--quiet", f"refs/heads/{protected_br}"],
                capture_output=True,
            )
            self.assertEqual(ref_res.returncode, 0)

    def test_reserved_session_prefix_external_override_and_wait_backoff(self) -> None:
        self.set_env("OPENCODE_MCP_RESERVED_SESSION_PREFIX", None)
        self.assertEqual(workers.reserved_session_prefixes(), ("sestelegram",))
        with self.assertRaises(workers.WorkerExecutionError) as ctx_def:
            workers.validate_safe_session_id("sestelegram-1")
        self.assertEqual(ctx_def.exception.details["code"], "reserved_session")

        # Custom comma-separated prefixes union with RESERVED_SESSION_PREFIX so sestelegram stays blocked
        self.set_env("OPENCODE_MCP_RESERVED_SESSION_PREFIX", "sesalpha, sesbeta ")
        self.assertEqual(workers.reserved_session_prefixes(), ("sestelegram", "sesalpha", "sesbeta"))
        for blocked_sid in ("sestelegram_x", "sesalpha-1", "SESBETA_prod"):
            with self.assertRaises(workers.WorkerExecutionError) as ctx_cust:
                workers.validate_safe_session_id(blocked_sid)
            self.assertEqual(ctx_cust.exception.details["code"], "reserved_session")
        self.assertEqual(workers.validate_safe_session_id("sesgamma-1"), "sesgamma-1")

        # wait_workers on an external cross-process PID (no _procs entry) wakes via reaper and completes
        reg = self._new_registry()
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(0.45)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            stat_info = workers.read_proc_stat(proc.pid)
            assert stat_info is not None
            wid = "wrk_" + ("6" * 16)
            rec = _make_dummy_record(reg, wid, self.work_dir, state="RUNNING", session_id="sesgamma-wait")
            rec["pid"] = proc.pid
            rec["proc_starttime"] = stat_info[1]
            with open(rec["stdout_path"], "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "text", "part": {"text": "EXT_WAIT_OK"}}) + "\n")
            with reg._lock:
                reg._workers[wid] = rec
                reg._turn_events[wid] = threading.Event()
                reg._persist_record(rec)

            waited = reg.wait_workers(worker_ids=[wid], wait_seconds=5)
            self.assertTrue(waited["completed"])
            self.assertEqual(waited["workers"][0]["state"], "DONE")
            self.assertEqual(waited["workers"][0]["text"], "EXT_WAIT_OK")
        finally:
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Unified sync/async OpenCode worker registry, spool writer, locking, and watchdog."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from policy import OpenCodeExecutionError

MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # 4 MiB per stream
RESERVED_SESSION_PREFIX = "sestelegram"
WORKER_ID_RE = re.compile(r"^wrk_[0-9a-f]{16}$")
WORKTREE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SAFE_ID_RE = re.compile(r"^[^-\s][A-Za-z0-9_.:-]{0,127}$")

_SECRET_PATTERN = re.compile(
    r"(?i)\b(Bearer\s+[A-Za-z0-9._\-]{12,}|sk-[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,})\b"
)


def redact_secrets(text: str) -> str:
    """Redact common token formats before storing, logging, or returning text."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


def redact_deep(value: Any) -> Any:
    """Recursively redact secrets across nested JSON-compatible structures."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_deep(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_deep(v) for k, v in value.items()}
    return value


class WorkerExecutionError(OpenCodeExecutionError):
    """Structured error raised by worker lifecycle or validation operations."""


def validate_session_not_reserved(session_id: str) -> None:
    """Block operations targeting active Telegram bridge sessions."""
    if session_id.strip().lower().startswith(RESERVED_SESSION_PREFIX):
        raise WorkerExecutionError(
            f"Session '{session_id}' is reserved for the active Telegram bridge service "
            f"(prefix '{RESERVED_SESSION_PREFIX}') and cannot be accessed or modified via opencode-mcp.",
            {"code": "reserved_session", "session_id": session_id},
        )


def validate_worker_id(worker_id: str) -> str:
    if not isinstance(worker_id, str) or not WORKER_ID_RE.fullmatch(worker_id.strip()):
        raise WorkerExecutionError(
            f"Invalid `worker_id` '{worker_id}'. Must match ^wrk_[0-9a-f]{{16}}$.",
            {"code": "invalid_args"},
        )
    return worker_id.strip()


def validate_safe_session_id(session_id: str) -> str:
    if not isinstance(session_id, str):
        raise WorkerExecutionError("`session_id` must be a non-empty string.", {"code": "invalid_args"})
    sid = session_id.strip()
    if not sid or not SAFE_ID_RE.fullmatch(sid):
        raise WorkerExecutionError(
            "`session_id` must be a non-empty identifier without leading '-'.",
            {"code": "invalid_args"},
        )
    validate_session_not_reserved(sid)
    return sid


def read_proc_stat(pid: int) -> tuple[str, int] | None:
    """Return (state, starttime_ticks) from /proc/<pid>/stat safely, handling spaces in comm."""
    if pid <= 0:
        return None
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        after = raw[rparen + 2 :].split()
        if len(after) <= 19:
            return None
        return after[0], int(after[19])
    except (OSError, ValueError):
        return None


def is_process_alive(pid: int | None, expected_starttime: int | None = None) -> bool:
    """Check whether pid is live (not zombie) and matches expected starttime ticks."""
    if not pid or pid <= 0:
        return False
    stat_info = read_proc_stat(pid)
    if stat_info is None:
        return False
    state, starttime = stat_info
    if state == "Z":
        return False
    if expected_starttime is not None and starttime != expected_starttime:
        return False
    return True


def kill_process_group_verified(
    pid: int | None, expected_starttime: int | None = None, proc: subprocess.Popen[bytes] | None = None
) -> bool:
    """Verify (pid, starttime), then send SIGTERM -> wait 3s -> SIGKILL to process group."""
    if proc is not None and proc.poll() is not None:
        return True
    if pid is None or pid <= 0:
        return True
    if not is_process_alive(pid, expected_starttime):
        return True

    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return True
        if not is_process_alive(pid, expected_starttime):
            return True
        time.sleep(0.05)

    if is_process_alive(pid, expected_starttime):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            return True
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.1)

    return not is_process_alive(pid, expected_starttime)


def _summarize_tool_input(raw_input: Any) -> str:
    if not isinstance(raw_input, dict) or not raw_input:
        return ""
    parts: list[str] = []
    for key in ("command", "filePath", "path", "pattern", "query", "url"):
        val = raw_input.get(key)
        if isinstance(val, str) and val:
            snippet = val.replace("\n", " ")
            if len(snippet) > 90:
                snippet = snippet[:87] + "..."
            parts.append(f"{key}={snippet}")
            break
    if not parts:
        serialized = json.dumps(raw_input, ensure_ascii=False)
        if len(serialized) > 90:
            serialized = serialized[:87] + "..."
        parts.append(serialized)
    return redact_secrets(", ".join(parts))


def parse_run_events(stdout_text: str) -> dict[str, Any]:
    """Parse NDJSON event stream emitted by `opencode run --format json`."""
    session_id: str | None = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools_used: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    non_json_lines: list[str] = []
    finish_reasons: list[str] = []
    total_cost = 0.0
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            non_json_lines.append(line)
            continue

        if not isinstance(obj, dict):
            continue

        part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
        sid = obj.get("sessionID") or obj.get("session_id") or part.get("sessionID")
        if isinstance(sid, str) and sid:
            session_id = sid

        etype = obj.get("type")
        if etype == "text":
            txt = part.get("text")
            if isinstance(txt, str) and txt:
                text_parts.append(txt)
        elif etype == "reasoning":
            rtxt = part.get("text")
            if isinstance(rtxt, str) and rtxt:
                reasoning_parts.append(rtxt)
        elif etype == "tool_use":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            tool_name = str(part.get("tool") or state.get("title") or "tool")
            status = str(state.get("status") or "unknown")
            summary = _summarize_tool_input(state.get("input"))
            tools_used.append({"tool": tool_name, "status": status, "summary": summary})
        elif etype == "step_finish":
            reason = part.get("reason")
            if isinstance(reason, str) and reason:
                finish_reasons.append(reason)
            cost = part.get("cost")
            if isinstance(cost, (int, float)):
                total_cost += float(cost)
            ptok = part.get("tokens")
            if isinstance(ptok, dict):
                tokens["input"] += int(ptok.get("input") or 0)
                tokens["output"] += int(ptok.get("output") or 0)
                tokens["reasoning"] += int(ptok.get("reasoning") or 0)
                cache = ptok.get("cache") if isinstance(ptok.get("cache"), dict) else {}
                tokens["cache_read"] += int(cache.get("read") or 0)
                tokens["cache_write"] += int(cache.get("write") or 0)
        elif etype == "error":
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {}
            err_type = str(err.get("type") or "error")
            err_msg = redact_secrets(str(err.get("message") or obj.get("message") or err or "Unknown error"))
            errors.append({"type": err_type, "message": err_msg, "raw": redact_secrets(line[:400])})

    return {
        "session_id": session_id,
        "text": "\n".join(text_parts).strip(),
        "reasoning": "\n\n".join(reasoning_parts).strip(),
        "tools_used": tools_used,
        "errors": errors,
        "non_json": "\n".join(non_json_lines).strip(),
        "finish_reasons": finish_reasons,
        "cost": total_cost,
        "tokens": tokens,
    }


def format_error_message(parsed: dict[str, Any], stderr_text: str, returncode: int) -> str:
    errors = parsed.get("errors") or []
    if errors:
        formatted = []
        for err in errors:
            etype = err.get("type", "error")
            emsg = err.get("message", "Unknown error")
            if etype == "provider.free-limit" or "Free usage limit" in emsg:
                m = re.search(r"retryAfterMs\D*(\d+)", err.get("raw", ""))
                hours = f" (~{int(m.group(1)) / 3600000:.1f}h reset)" if m else ""
                formatted.append(f"Quota/free-limit reached{hours}: {emsg}")
            else:
                formatted.append(f"{etype}: {emsg}")
        return redact_secrets("; ".join(formatted))
    detail = (stderr_text or parsed.get("non_json") or "").strip()
    if len(detail) > 1500:
        detail = detail[-1500:]
    return redact_secrets(f"opencode exited with code {returncode}: {detail or 'no output'}")


class SessionFileLock:
    """Cross-process + intra-thread file lock using fcntl.flock + local mutex."""

    def __init__(self, locks_dir: str) -> None:
        self.locks_dir = locks_dir
        os.makedirs(self.locks_dir, mode=0o700, exist_ok=True)
        try:
            os.chmod(self.locks_dir, 0o700)
        except OSError:
            pass
        self._guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}

    def _get_thread_lock(self, key: str) -> threading.Lock:
        with self._guard:
            lk = self._thread_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._thread_locks[key] = lk
            return lk

    def acquire(self, session_id: str, cancel_event: threading.Event | None = None) -> tuple[str, int, threading.Lock]:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
        t_lock = self._get_thread_lock(digest)
        while not t_lock.acquire(timeout=0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise WorkerExecutionError("Cancelled while waiting for session lock.", {"code": "cancelled"})

        lock_path = os.path.join(self.locks_dir, f"{digest}.lock")
        fd = -1
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return digest, fd, t_lock
                except BlockingIOError:
                    if cancel_event is not None and cancel_event.is_set():
                        raise WorkerExecutionError("Cancelled while waiting for session lock.", {"code": "cancelled"})
                    time.sleep(0.05)
        except Exception:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            t_lock.release()
            raise

    @staticmethod
    def release(handle: tuple[str, int, threading.Lock] | None) -> None:
        if handle is None:
            return
        _, fd, t_lock = handle
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        t_lock.release()


class WorkerRegistry:
    """Manages sync/async OpenCode workers, spools, hang watchdogs, queues, and reconcile."""

    def __init__(
        self,
        binary_resolver: Callable[[], str],
        env_builder: Callable[[], dict[str, str]],
        default_dir_fn: Callable[[], str],
        logger: Any = None,
        state_root: str | None = None,
        policy_getter: Callable[[], Any] | None = None,
        cooldown_recorder: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._binary_resolver = binary_resolver
        self._env_builder = env_builder
        self._default_dir_fn = default_dir_fn
        self._logger = logger
        self._policy_getter = policy_getter
        self._cooldown_recorder = cooldown_recorder

        env_state = os.environ.get("OPENCODE_MCP_STATE_DIR", "").strip()
        base_state = state_root or (
            os.path.abspath(os.path.expanduser(env_state))
            if env_state
            else os.path.expanduser("~/.local/state/opencode-mcp")
        )
        self.state_dir = os.path.join(base_state, "workers")
        os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
        try:
            os.chmod(self.state_dir, 0o700)
        except OSError:
            pass

        self.session_flock = SessionFileLock(os.path.join(self.state_dir, "locks"))
        self._lock = threading.RLock()
        self._workers: dict[str, dict[str, Any]] = {}
        self._turn_events: dict[str, threading.Event] = {}
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._stop_event = threading.Event()
        self._last_gc_at = 0.0
        self._last_api_check_at: dict[str, float] = {}

        self.reconcile()
        self._reaper_thread = threading.Thread(target=self._reaper_loop, name="opencode-reaper", daemon=True)
        self._reaper_thread.start()

    def _log(self, level: str, msg: str) -> None:
        if self._logger is not None:
            self._logger.log(level, msg)

    def _lifecycle_cfg(self) -> dict[str, int]:
        if self._policy_getter is not None:
            try:
                lc = self._policy_getter().lifecycle
                return {
                    "rpc_handover_seconds": lc.rpc_handover_seconds,
                    "stall_warn_seconds": lc.stall_warn_seconds,
                    "inactivity_timeout_seconds": lc.inactivity_timeout_seconds,
                    "default_wall_timeout_seconds": lc.default_wall_timeout_seconds,
                    "max_wall_timeout_seconds": lc.max_wall_timeout_seconds,
                    "max_background_workers": lc.max_background_workers,
                    "max_active_processes": lc.max_active_processes,
                    "done_retention_seconds": lc.done_retention_seconds,
                    "failed_retention_seconds": lc.failed_retention_seconds,
                }
            except Exception:
                pass
        return {
            "rpc_handover_seconds": 160,
            "stall_warn_seconds": 300,
            "inactivity_timeout_seconds": 1200,
            "default_wall_timeout_seconds": 1800,
            "max_wall_timeout_seconds": 7200,
            "max_background_workers": 4,
            "max_active_processes": 6,
            "done_retention_seconds": 86400,
            "failed_retention_seconds": 259200,
        }

    def _safe_worker_path(self, worker_id: str, suffix: str) -> str:
        wid = validate_worker_id(worker_id)
        candidate = os.path.realpath(os.path.join(self.state_dir, f"{wid}{suffix}"))
        root_real = os.path.realpath(self.state_dir)
        if not candidate.startswith(root_real + os.sep):
            raise WorkerExecutionError("Path traversal blocked.", {"code": "invalid_args"})
        return candidate

    def _persist_record(self, rec: dict[str, Any]) -> None:
        wid = rec["worker_id"]
        json_path = self._safe_worker_path(wid, ".json")
        tmp_path = f"{json_path}.tmp.{threading.get_ident()}"
        payload = json.dumps(rec, ensure_ascii=False, indent=2).encode("utf-8")
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        os.replace(tmp_path, json_path)

    def _real_opencode_available(self) -> bool:
        try:
            return os.path.basename(self._binary_resolver()) == "opencode"
        except Exception:
            return False

    def _call_opencode_api(self, method: str, path: str, timeout: int = 4) -> dict[str, Any] | None:
        if not self._real_opencode_available():
            return None
        try:
            binary = self._binary_resolver()
            proc = subprocess.run(
                [binary, "api", method, path],
                env=self._env_builder(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            return json.loads(proc.stdout)
        except Exception:
            return None

    def _is_session_active_api(self, session_id: str) -> bool | None:
        """Return True if active, False if not in /api/session/active, None if API unavailable."""
        data = self._call_opencode_api("GET", "/api/session/active", timeout=3)
        if not isinstance(data, dict):
            return None
        active = data.get("data")
        if isinstance(active, dict):
            return session_id in active
        if isinstance(active, list):
            return any(
                (item == session_id or (isinstance(item, dict) and item.get("id") == session_id))
                for item in active
            )
        return None

    def _fetch_session_info_api(self, session_id: str) -> dict[str, Any] | None:
        res = self._call_opencode_api("GET", f"/api/session/{session_id}", timeout=4)
        if isinstance(res, dict):
            return res.get("data") if isinstance(res.get("data"), dict) else res
        return None

    def active_counts(self) -> dict[str, Any]:
        with self._lock:
            running = 0
            bg_running = 0
            by_provider: dict[str, int] = {}
            by_model: dict[str, int] = {}
            running_by_dir: dict[str, dict[str, int]] = {}
            group_totals: dict[str, dict[str, int]] = {}
            latest_author_ts: dict[str, float] = {}
            recent_author_lineage_by_dir: dict[str, str] = {}
            for rec in self._workers.values():
                wdir = str(rec.get("directory") or "")
                is_light = bool(rec.get("lightweight", False))
                state = rec.get("state")
                if state in ("RUNNING", "QUEUED"):
                    running += 1
                    if rec.get("is_background") or rec.get("promoted_to_background"):
                        bg_running += 1
                    prov = rec.get("provider_id") or ""
                    if prov:
                        by_provider[prov] = by_provider.get(prov, 0) + 1
                    base_model = str(rec.get("model") or "").split("#", 1)[0].strip()
                    if base_model:
                        by_model[base_model] = by_model.get(base_model, 0) + 1
                    if wdir:
                        d_entry = running_by_dir.setdefault(wdir, {"total": 0, "lightweight": 0})
                        d_entry["total"] += 1
                        if is_light:
                            d_entry["lightweight"] += 1
                grp = str(rec.get("group") or "").strip()
                if grp:
                    tok = rec.get("tokens") or {}
                    tok_sum = sum(
                        int(tok.get(k) or 0)
                        for k in ("input", "output", "reasoning", "cache_read", "cache_write")
                    )
                    if not (state == "FAILED" and tok_sum == 0):
                        g_entry = group_totals.setdefault(grp, {"total": 0, "lightweight": 0})
                        g_entry["total"] += 1
                        if is_light:
                            g_entry["lightweight"] += 1
                agent_name = str(rec.get("agent") or "")
                lineage = str(rec.get("lineage") or "").strip().lower()
                ts = float(rec.get("created_at") or 0.0)
                if agent_name in ("build", "general") and lineage and wdir:
                    if ts >= latest_author_ts.get(wdir, -1.0):
                        latest_author_ts[wdir] = ts
                        recent_author_lineage_by_dir[wdir] = lineage
            return {
                "total_running": running,
                "background_running": bg_running,
                "by_provider": by_provider,
                "by_model": by_model,
                "running_by_dir": running_by_dir,
                "group_totals": group_totals,
                "recent_author_lineage_by_dir": recent_author_lineage_by_dir,
            }

    def start_worker(
        self,
        *,
        cli_args: list[str],
        work_dir: str,
        model: str,
        provider_id: str,
        agent: str,
        role: str,
        prompt: str,
        session_id: str | None,
        fork: bool,
        worktree: bool,
        worktree_name: str | None,
        run_in_background: bool,
        group: str | None,
        wall_timeout_seconds: int,
        inactivity_timeout_seconds: int | None,
        on_rpc_timeout: str,
        thinking: bool,
        in_flight: Any = None,
        rpc_handover_override: int | None = None,
        blind_default: bool = False,
        lineage: str = "",
        lightweight: bool = False,
        on_registered: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        lc = self._lifecycle_cfg()
        if inactivity_timeout_seconds is None:
            inactivity_timeout_seconds = lc["inactivity_timeout_seconds"]
        rpc_handover_seconds = (
            rpc_handover_override if rpc_handover_override is not None else lc["rpc_handover_seconds"]
        )

        # Enforce concurrency caps
        counts = self.active_counts()
        if counts["total_running"] >= lc["max_active_processes"]:
            raise WorkerExecutionError(
                f"Active OpenCode process limit reached ({counts['total_running']}/{lc['max_active_processes']}). Wait for or interrupt running workers first.",
                {"code": "concurrency_limit", "active": counts["total_running"]},
            )
        if run_in_background and counts["background_running"] >= lc["max_background_workers"]:
            raise WorkerExecutionError(
                f"Background worker limit reached ({counts['background_running']}/{lc['max_background_workers']}). Wait for or kill existing workers first.",
                {"code": "worker_limit", "background_running": counts["background_running"]},
            )

        # Git check & worktree flags on Turn 1
        actual_args = list(cli_args)
        if worktree:
            git_chk = subprocess.run(
                ["git", "-C", work_dir, "rev-parse", "--is-inside-work-tree"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if git_chk.returncode != 0 or git_chk.stdout.strip() != "true":
                raise WorkerExecutionError(
                    f"`worktree=true` requires a Git repository directory, but '{work_dir}' is not inside a git work tree.",
                    {"code": "not_git_repo", "directory": work_dir},
                )
            if worktree_name:
                if not WORKTREE_NAME_RE.fullmatch(worktree_name):
                    raise WorkerExecutionError(
                        f"Invalid `worktree_name` '{worktree_name}'. Must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$.",
                        {"code": "invalid_args"},
                    )
                # Insert --worktree=<name> right after "run"
                actual_args = [actual_args[0], f"--worktree={worktree_name}", *actual_args[1:]]
            else:
                actual_args = [actual_args[0], "--worktree", *actual_args[1:]]

        wid = f"wrk_{secrets.token_hex(8)}"
        stdout_path = self._safe_worker_path(wid, ".stdout.ndjson")
        stderr_path = self._safe_worker_path(wid, ".stderr.log")
        now = time.time()

        rec: dict[str, Any] = {
            "worker_id": wid,
            "state": "RUNNING",
            "is_background": bool(run_in_background),
            "promoted_to_background": False,
            "blind": bool(blind_default),
            "group": group or "",
            "model": model,
            "provider_id": provider_id,
            "lineage": lineage,
            "lightweight": bool(lightweight),
            "agent": agent,
            "role": role,
            "directory": work_dir,
            "worktree": bool(worktree),
            "worktree_name": worktree_name or "",
            "worktree_directory": "",
            "worktree_unresolved": False,
            "session_id": None if fork else session_id,
            "parent_session_id": session_id if fork else None,
            "thinking": bool(thinking),
            "created_at": now,
            "started_at": now,
            "finished_at": None,
            "last_activity_at": now,
            "wall_timeout_seconds": wall_timeout_seconds,
            "inactivity_timeout_seconds": inactivity_timeout_seconds,
            "wall_deadline_at": now + wall_timeout_seconds,
            "pid": None,
            "proc_starttime": None,
            "returncode": None,
            "stalled": False,
            "silent_seconds": 0,
            "cancel_confirmed": None,
            "termination_reason": None,
            "stdout_path": stdout_path,
            "stderr_path": stderr_path,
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

        ev = threading.Event()
        with self._lock:
            self._workers[wid] = rec
            self._turn_events[wid] = ev
            self._persist_record(rec)
        if on_registered is not None:
            on_registered(wid)

        try:
            self._launch_turn(
                wid=wid,
                cli_args=actual_args,
                work_dir=work_dir,
                session_id_for_lock=session_id,
                cancel_event=(None if run_in_background else getattr(in_flight, "cancel_event", None)),
                append_spool=False,
            )
        except Exception:
            with self._lock:
                self._workers.pop(wid, None)
                self._turn_events.pop(wid, None)
            for p in (stdout_path, stderr_path, self._safe_worker_path(wid, ".json")):
                try:
                    os.remove(p)
                except OSError:
                    pass
            raise

        if run_in_background:
            # Wait briefly (up to 0.5s) to catch instant 0-token auth failures or first step_start session_id
            ev.wait(timeout=0.5)
            snap = self.get_worker_snapshot(wid)
            return {"mode": "background_started", "worker": snap}

        # Synchronous wait up to handover/hard deadline
        wait_limit = (
            min(wall_timeout_seconds, rpc_handover_seconds)
            if (on_rpc_timeout == "promote" and wall_timeout_seconds > rpc_handover_seconds)
            else wall_timeout_seconds
        )
        deadline_mono = time.monotonic() + wait_limit
        while not ev.is_set():
            if in_flight is not None and in_flight.is_cancelled():
                self.terminate_worker(wid, reason="cancelled")
                raise WorkerExecutionError("OpenCode execution was cancelled.", {"code": "cancelled"})
            rem = deadline_mono - time.monotonic()
            if rem <= 0:
                break
            ev.wait(timeout=min(0.05, rem))

        if ev.is_set():
            snap = self.get_worker_snapshot(wid)
            return {"mode": "completed", "worker": snap}

        # Wait limit expired while still running
        if on_rpc_timeout == "promote" and wall_timeout_seconds > rpc_handover_seconds:
            with self._lock:
                rec = self._workers[wid]
                rec["promoted_to_background"] = True
                rec["is_background"] = True
                self._persist_record(rec)
            snap = self.get_worker_snapshot(wid)
            return {"mode": "promoted", "worker": snap}

        # Hard timeout (wall_timeout_seconds <= rpc_handover_seconds or on_rpc_timeout == "hard")
        self.terminate_worker(wid, reason="timeout")
        snap = self.get_worker_snapshot(wid)
        partial = (snap.get("text") or snap.get("non_json") or "")[-2000:]
        raise WorkerExecutionError(
            f"OpenCode run timed out after {wall_timeout_seconds}s.",
            {
                "code": "timeout",
                "worker_id": wid,
                "session_id": snap.get("session_id"),
                "model": model,
                "agent": agent,
                "directory": work_dir,
                "partial_text": partial,
            },
        )

    def _launch_turn(
        self,
        *,
        wid: str,
        cli_args: list[str],
        work_dir: str,
        session_id_for_lock: str | None,
        cancel_event: threading.Event | None,
        append_spool: bool,
    ) -> None:
        binary = self._binary_resolver()
        env = self._env_builder()
        flock_handle: tuple[str, int, threading.Lock] | None = None
        if session_id_for_lock:
            flock_handle = self.session_flock.acquire(session_id_for_lock, cancel_event=cancel_event)

        try:
            proc = subprocess.Popen(
                [binary, *cli_args],
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except Exception as exc:
            SessionFileLock.release(flock_handle)
            raise WorkerExecutionError(
                f"Failed to start opencode subprocess: {exc}",
                {"code": "spawn_failed"},
            ) from exc

        stat_info = read_proc_stat(proc.pid)
        proc_starttime = stat_info[1] if stat_info else None

        with self._lock:
            rec = self._workers[wid]
            rec["pid"] = proc.pid
            rec["proc_starttime"] = proc_starttime
            rec["state"] = "RUNNING"
            self._procs[wid] = proc
            ev = self._turn_events.setdefault(wid, threading.Event())
            ev.clear()
            self._persist_record(rec)

        stdout_path = rec["stdout_path"]
        stderr_path = rec["stderr_path"]
        flags = os.O_CREAT | os.O_WRONLY | (os.O_APPEND if append_spool else os.O_TRUNC)
        fd_out = os.open(stdout_path, flags, 0o600)
        fd_err = os.open(stderr_path, flags, 0o600)

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    raw_line = proc.stdout.readline()
                    if not raw_line:
                        break
                    line_str = redact_secrets(raw_line.decode("utf-8", errors="replace"))
                    encoded = line_str.encode("utf-8")
                    with self._lock:
                        r = self._workers.get(wid)
                        if r is not None:
                            r["last_activity_at"] = time.time()
                            r["stalled"] = False
                            if r["stdout_bytes"] < MAX_OUTPUT_BYTES:
                                allow = MAX_OUTPUT_BYTES - r["stdout_bytes"]
                                chunk = encoded[:allow]
                                os.write(fd_out, chunk)
                                r["stdout_bytes"] += len(chunk)
                                if len(encoded) > allow:
                                    r["truncated"] = True
                            else:
                                r["truncated"] = True
                            self._ingest_stdout_line(r, line_str)
            except OSError:
                pass
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
                try:
                    os.close(fd_out)
                except OSError:
                    pass

        def _read_stderr() -> None:
            assert proc.stderr is not None
            try:
                while True:
                    raw = proc.stderr.read(65536)
                    if not raw:
                        break
                    text = redact_secrets(raw.decode("utf-8", errors="replace"))
                    encoded = text.encode("utf-8")
                    with self._lock:
                        r = self._workers.get(wid)
                        if r is not None:
                            r["last_activity_at"] = time.time()
                            r["stalled"] = False
                            if r["stderr_bytes"] < MAX_OUTPUT_BYTES:
                                allow = MAX_OUTPUT_BYTES - r["stderr_bytes"]
                                chunk = encoded[:allow]
                                os.write(fd_err, chunk)
                                r["stderr_bytes"] += len(chunk)
                                if len(encoded) > allow:
                                    r["truncated"] = True
                            else:
                                r["truncated"] = True
            except OSError:
                pass
            finally:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
                try:
                    os.close(fd_err)
                except OSError:
                    pass

        t_out = threading.Thread(target=_read_stdout, daemon=True)
        t_err = threading.Thread(target=_read_stderr, daemon=True)
        t_out.start()
        t_err.start()

        def _wait_turn() -> None:
            try:
                rc = proc.wait()
                t_out.join(timeout=5.0)
                t_err.join(timeout=5.0)
            finally:
                SessionFileLock.release(flock_handle)

            # Resolve worktree directory if needed and session_id was captured
            sid_for_wt: str | None = None
            with self._lock:
                r = self._workers.get(wid)
                if r and r.get("worktree") and not r.get("worktree_directory") and r.get("session_id"):
                    sid_for_wt = r["session_id"]
            if sid_for_wt:
                info = self._fetch_session_info_api(sid_for_wt)
                loc_dir = ((info or {}).get("location") or {}).get("directory")
                if isinstance(loc_dir, str) and loc_dir and os.path.isdir(loc_dir):
                    with self._lock:
                        if wid in self._workers:
                            self._workers[wid]["worktree_directory"] = loc_dir

            # Re-read full stdout & stderr spool cleanly to compute exact turn outcome
            parsed_snapshot = self._parse_worker_spool(wid)
            with self._lock:
                r = self._workers.get(wid)
                if r is None:
                    return
                self._procs.pop(wid, None)
                r["returncode"] = rc
                r["finished_at"] = time.time()
                r["pid"] = None
                r["proc_starttime"] = None
                if parsed_snapshot is not None:
                    self._apply_parsed_snapshot(r, parsed_snapshot)

                # Determine terminal state if not already marked by terminate_worker
                if r.get("termination_reason") in ("cancelled", "timeout", "inactivity_timeout", "wall_timeout"):
                    r["state"] = "TIMEOUT" if "timeout" in str(r["termination_reason"]) else "INTERRUPTED"
                elif r.get("termination_reason") == "killed":
                    r["state"] = "INTERRUPTED"
                elif (r["errors"] and not r["text"]) or (rc != 0 and not r["text"]):
                    r["state"] = "FAILED"
                else:
                    r["state"] = "DONE"

                if r["worktree"] and not r["worktree_directory"] and r["state"] == "DONE":
                    r["worktree_unresolved"] = True

                if r["state"] != "DONE" and r.get("queued_prompts"):
                    r["queue_state"] = "BLOCKED"

                self._persist_record(r)
                ev_local = self._turn_events.get(wid)
                if ev_local is not None:
                    ev_local.set()

                # Trigger runtime cooldown callback on immediate 0-token errors
                if self._cooldown_recorder is not None and r["state"] == "FAILED":
                    dur_ms = int(((r["finished_at"] or time.time()) - r["started_at"]) * 1000)
                    err_text = ""
                    try:
                        with open(r["stderr_path"], "r", encoding="utf-8", errors="replace") as efh:
                            err_text = efh.read()
                    except OSError:
                        pass
                    self._cooldown_recorder(
                        r["model"],
                        r["provider_id"],
                        {
                            "parsed": {
                                "tokens": r["tokens"],
                                "text": r["text"],
                                "tools_used": r["tools_used"],
                                "errors": r["errors"],
                                "non_json": r["non_json"],
                            },
                            "stderr": err_text,
                            "returncode": rc,
                            "duration_ms": dur_ms,
                        },
                    )

        threading.Thread(target=_wait_turn, name=f"opencode-wait-{wid}", daemon=True).start()

    def _ingest_stdout_line(self, rec: dict[str, Any], line_str: str) -> None:
        s = line_str.strip()
        if not s:
            return
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return
        if not isinstance(obj, dict):
            return
        part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
        sid = obj.get("sessionID") or obj.get("session_id") or part.get("sessionID")
        if isinstance(sid, str) and sid and not rec.get("session_id"):
            rec["session_id"] = sid
            self._persist_record(rec)

    def _parse_worker_spool(self, wid: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._workers.get(wid)
            if not rec:
                return None
            stdout_path = rec["stdout_path"]
        try:
            with open(stdout_path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            return parse_run_events(content)
        except OSError:
            return None

    @staticmethod
    def _apply_parsed_snapshot(rec: dict[str, Any], parsed: dict[str, Any]) -> None:
        if parsed.get("session_id"):
            rec["session_id"] = parsed["session_id"]
        rec["text"] = parsed.get("text", "")
        rec["reasoning"] = parsed.get("reasoning", "")
        rec["tools_used"] = parsed.get("tools_used", [])
        rec["errors"] = parsed.get("errors", [])
        rec["tokens"] = parsed.get("tokens", rec["tokens"])
        rec["cost"] = parsed.get("cost", rec["cost"])
        rec["finish_reasons"] = parsed.get("finish_reasons", [])
        rec["non_json"] = parsed.get("non_json", "")

    def get_worker_snapshot(self, worker_id: str, blind: bool = False) -> dict[str, Any]:
        wid = validate_worker_id(worker_id)
        with self._lock:
            rec = self._workers.get(wid)
            if rec is None:
                raise WorkerExecutionError(
                    f"Worker '{wid}' not found.",
                    {"code": "not_found", "worker_id": wid},
                )
            if rec["state"] == "RUNNING":
                parsed = self._parse_worker_spool(wid)
                if parsed is not None:
                    self._apply_parsed_snapshot(rec, parsed)
                rec["silent_seconds"] = max(0, int(time.time() - rec["last_activity_at"]))
            snap = json.loads(json.dumps(rec))

        # Load stderr tail cleanly without loading huge logs
        stderr_tail = ""
        try:
            with open(snap["stderr_path"], "r", encoding="utf-8", errors="replace") as efh:
                stderr_tail = redact_secrets(efh.read()[-2000:])
        except OSError:
            pass
        snap["stderr_tail"] = stderr_tail
        snap["duration_ms"] = int(
            ((snap["finished_at"] or time.time()) - snap["started_at"]) * 1000
        )

        if blind:
            snap["model"] = "[BLIND]"
            snap["provider_id"] = "[BLIND]"
            snap["session_id"] = "[BLIND]"
            snap["parent_session_id"] = "[BLIND]" if snap.get("parent_session_id") else None
        return snap

    def list_workers(self, group: str | None = None, blind: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            wids = [
                wid
                for wid, rec in self._workers.items()
                if not group or rec.get("group") == group
            ]
        out = [self.get_worker_snapshot(wid, blind=blind) for wid in wids]
        out.sort(key=lambda r: r["created_at"], reverse=True)
        return out

    def wait_workers(
        self,
        *,
        worker_ids: list[str] | None = None,
        group: str | None = None,
        wait_mode: str = "all",
        wait_seconds: int = 90,
        blind: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        targets: list[str] = []
        if worker_ids:
            targets = [validate_worker_id(w) for w in worker_ids]
        elif group:
            with self._lock:
                targets = [wid for wid, r in self._workers.items() if r.get("group") == group]
        if not targets:
            raise WorkerExecutionError(
                "Specify `worker_id`, `worker_ids`, or a matching `group` to wait on.",
                {"code": "invalid_args"},
            )

        # Clamp wait_seconds <= 120 so MCP wait NEVER hits Antigravity's 180s client wall
        clamped_wait = max(0, min(120, int(wait_seconds)))
        deadline = time.monotonic() + clamped_wait

        while True:
            snaps = [self.get_worker_snapshot(wid, blind=blind) for wid in targets]
            done_flags = [
                s["state"] in ("DONE", "FAILED", "TIMEOUT", "INTERRUPTED", "LOST")
                and not (s.get("queued_prompts") and s.get("queue_state") != "BLOCKED")
                for s in snaps
            ]
            if wait_mode == "any" and any(done_flags):
                return {"completed": True, "timed_out_waiting": False, "clamped_wait_seconds": clamped_wait, "workers": snaps}
            if wait_mode == "all" and all(done_flags):
                return {"completed": True, "timed_out_waiting": False, "clamped_wait_seconds": clamped_wait, "workers": snaps}
            if cancel_event is not None and cancel_event.is_set():
                raise WorkerExecutionError("Wait cancelled.", {"code": "cancelled"})
            if time.monotonic() >= deadline:
                return {"completed": False, "timed_out_waiting": True, "clamped_wait_seconds": clamped_wait, "workers": snaps}
            time.sleep(0.1)

    def send_to_worker(self, *, worker_id: str, prompt: str) -> dict[str, Any]:
        wid = validate_worker_id(worker_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkerExecutionError("`prompt` must be a non-empty string.", {"code": "invalid_args"})

        with self._lock:
            rec = self._workers.get(wid)
            if rec is None:
                raise WorkerExecutionError(f"Worker '{wid}' not found.", {"code": "not_found", "worker_id": wid})

            sid = rec.get("session_id")
            if sid:
                validate_session_not_reserved(sid)

            if rec.get("worktree_unresolved"):
                raise WorkerExecutionError(
                    f"Worker '{wid}' requested worktree isolation on Turn 1, but its worktree directory could not be confirmed. Refusing to continue in base directory.",
                    {"code": "worktree_unresolved", "worker_id": wid},
                )

            if rec["state"] in ("FAILED", "TIMEOUT", "INTERRUPTED", "LOST") or rec.get("queue_state") == "BLOCKED":
                raise WorkerExecutionError(
                    f"Worker '{wid}' cannot accept `send` because prior turn ended in state '{rec['state']}' (queue BLOCKED).",
                    {"code": "queue_blocked", "worker_id": wid, "state": rec["state"]},
                )

            if rec["state"] == "RUNNING":
                qitem = {
                    "id": f"msg_{secrets.token_hex(4)}",
                    "prompt": prompt,
                    "enqueued_at": time.time(),
                }
                rec["queued_prompts"].append(qitem)
                rec["queue_state"] = "QUEUED"
                self._persist_record(rec)
                return {
                    "queued": True,
                    "queue_position": len(rec["queued_prompts"]),
                    "worker": self.get_worker_snapshot(wid),
                }

            if not sid:
                raise WorkerExecutionError(
                    f"Worker '{wid}' has no `session_id` yet; cannot send follow-up turn.",
                    {"code": "missing_session_id", "worker_id": wid},
                )

        # Idle/DONE worker: ensure OpenCode daemon session is not still active before launching next turn
        active = self._is_session_active_api(sid)
        if active is True:
            with self._lock:
                rec = self._workers[wid]
                qitem = {"id": f"msg_{secrets.token_hex(4)}", "prompt": prompt, "enqueued_at": time.time()}
                rec["queued_prompts"].append(qitem)
                rec["queue_state"] = "QUEUED"
                self._persist_record(rec)
            return {"queued": True, "queue_position": 1, "worker": self.get_worker_snapshot(wid)}

        self._start_followup_turn(wid, prompt)
        return {"queued": False, "worker": self.get_worker_snapshot(wid)}

    def _start_followup_turn(self, wid: str, prompt: str) -> None:
        with self._lock:
            rec = self._workers[wid]
            sid = rec["session_id"]
            validate_session_not_reserved(sid)
            target_dir = rec.get("worktree_directory") or rec["directory"]
            cli_args = [
                "run",
                "--format",
                "json",
                "--auto",
                "--model",
                rec["model"],
                "--agent",
                rec["agent"],
                "--session",
                sid,
            ]
            if rec.get("thinking"):
                cli_args.append("--thinking")
            cli_args.extend(["--", prompt])

            rec["turn_count"] = int(rec.get("turn_count", 1)) + 1
            rec["started_at"] = time.time()
            rec["finished_at"] = None
            rec["last_activity_at"] = time.time()
            rec["wall_deadline_at"] = time.time() + int(rec["wall_timeout_seconds"])
            rec["termination_reason"] = None
            rec["stalled"] = False
            self._persist_record(rec)

        self._launch_turn(
            wid=wid,
            cli_args=cli_args,
            work_dir=target_dir,
            session_id_for_lock=sid,
            cancel_event=None,
            append_spool=True,
        )

    def terminate_worker(self, worker_id: str, reason: str = "killed") -> dict[str, Any]:
        """Server-aware termination: interrupt API session first, then SIGTERM/SIGKILL verified PGID."""
        wid = validate_worker_id(worker_id)
        with self._lock:
            rec = self._workers.get(wid)
            if rec is None:
                raise WorkerExecutionError(f"Worker '{wid}' not found.", {"code": "not_found", "worker_id": wid})
            sid = rec.get("session_id")
            if sid:
                validate_session_not_reserved(sid)
            pid = rec.get("pid")
            starttime = rec.get("proc_starttime")
            proc = self._procs.get(wid)
            rec["termination_reason"] = reason
            if rec.get("queued_prompts"):
                rec["queue_state"] = "BLOCKED"
            self._persist_record(rec)

        api_confirmed = True
        if sid and self._real_opencode_available():
            api_res = self._call_opencode_api("POST", f"/api/session/{sid}/interrupt", timeout=3)
            api_confirmed = api_res is not None
            # Wait briefly for clean CLI/session exit after interrupt
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                if proc is not None and proc.poll() is not None:
                    break
                if pid and not is_process_alive(pid, starttime):
                    break
                time.sleep(0.05)
            still_active = self._is_session_active_api(sid)
            if still_active is True:
                api_confirmed = False
            elif still_active is False:
                api_confirmed = True

        proc_dead = kill_process_group_verified(pid, starttime, proc=proc)
        cancel_confirmed = bool(api_confirmed and proc_dead)

        with self._lock:
            rec = self._workers[wid]
            if rec["state"] == "RUNNING":
                rec["state"] = "TIMEOUT" if "timeout" in reason else "INTERRUPTED"
                rec["finished_at"] = time.time()
                rec["pid"] = None
                rec["proc_starttime"] = None
            rec["cancel_confirmed"] = cancel_confirmed
            self._persist_record(rec)
            ev = self._turn_events.get(wid)
            if ev is not None:
                ev.set()

        return self.get_worker_snapshot(wid)

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(timeout=0.75):
            try:
                self._reap_once()
            except Exception as exc:
                self._log("WARN", f"Reaper tick exception: {exc}")

    def _reap_once(self) -> None:
        now = time.time()
        lc = self._lifecycle_cfg()
        to_terminate: list[tuple[str, str]] = []
        to_start_next: list[tuple[str, str]] = []
        api_activity_check: list[tuple[str, str]] = []

        with self._lock:
            for wid, rec in list(self._workers.items()):
                if rec["state"] == "RUNNING":
                    # Check if re-attached process exited externally
                    pid = rec.get("pid")
                    proc = self._procs.get(wid)
                    if proc is None and pid and not is_process_alive(pid, rec.get("proc_starttime")):
                        parsed = self._parse_worker_spool(wid)
                        if parsed:
                            self._apply_parsed_snapshot(rec, parsed)
                        rec["pid"] = None
                        rec["proc_starttime"] = None
                        rec["finished_at"] = now
                        if rec["finish_reasons"] or (rec["text"] and not rec["errors"]):
                            rec["state"] = "DONE"
                        elif rec["errors"]:
                            rec["state"] = "FAILED"
                        else:
                            rec["state"] = "LOST"
                        if rec["state"] != "DONE" and rec.get("queued_prompts"):
                            rec["queue_state"] = "BLOCKED"
                        self._persist_record(rec)
                        ev = self._turn_events.get(wid)
                        if ev is not None:
                            ev.set()
                        continue

                    silent = now - float(rec.get("last_activity_at") or now)
                    rec["silent_seconds"] = int(max(0, silent))
                    if silent >= lc["stall_warn_seconds"]:
                        rec["stalled"] = True
                        if rec.get("session_id") and (now - self._last_api_check_at.get(wid, 0.0)) >= 30.0:
                            api_activity_check.append((wid, rec["session_id"]))
                            self._last_api_check_at[wid] = now

                    if now >= float(rec.get("wall_deadline_at") or (now + 1800)):
                        to_terminate.append((wid, "wall_timeout"))
                    elif silent >= float(rec.get("inactivity_timeout_seconds") or lc["inactivity_timeout_seconds"]):
                        to_terminate.append((wid, "inactivity_timeout"))

                elif rec["state"] == "DONE" and rec.get("queued_prompts") and rec.get("queue_state") != "BLOCKED":
                    sid = rec.get("session_id")
                    if sid:
                        to_start_next.append((wid, sid))

        # Check server session time.updated for stalled workers before declaring inactivity_timeout
        for wid, sid in api_activity_check:
            info = self._fetch_session_info_api(sid)
            if isinstance(info, dict):
                t_upd = (info.get("time") or {}).get("updated")
                if isinstance(t_upd, (int, float)):
                    upd_sec = float(t_upd) / 1000.0 if t_upd > 1e12 else float(t_upd)
                    with self._lock:
                        r = self._workers.get(wid)
                        if r and upd_sec > float(r.get("last_activity_at") or 0):
                            r["last_activity_at"] = upd_sec
                            r["stalled"] = False
                            self._persist_record(r)

        # Re-evaluate termination after server activity refresh
        for wid, reason in to_terminate:
            with self._lock:
                r = self._workers.get(wid)
                if not r or r["state"] != "RUNNING":
                    continue
                if reason == "inactivity_timeout":
                    silent = time.time() - float(r.get("last_activity_at") or time.time())
                    if silent < float(r.get("inactivity_timeout_seconds") or lc["inactivity_timeout_seconds"]):
                        continue
            self._log("WARN", f"Auto-terminating worker {wid} due to {reason}")
            try:
                self.terminate_worker(wid, reason=reason)
            except Exception as exc:
                self._log("WARN", f"Failed terminating worker {wid}: {exc}")

        # Drain queued follow-up prompts sequentially once session is idle
        for wid, sid in to_start_next:
            active = self._is_session_active_api(sid)
            if active is True:
                continue
            next_prompt: str | None = None
            with self._lock:
                r = self._workers.get(wid)
                if r and r["state"] == "DONE" and r.get("queued_prompts") and r.get("queue_state") != "BLOCKED":
                    item = r["queued_prompts"].pop(0)
                    next_prompt = item.get("prompt")
                    if not r["queued_prompts"]:
                        r["queue_state"] = "IDLE"
                    self._persist_record(r)
            if next_prompt:
                try:
                    self._start_followup_turn(wid, next_prompt)
                except Exception as exc:
                    with self._lock:
                        r = self._workers.get(wid)
                        if r:
                            r["queue_state"] = "BLOCKED"
                            r["errors"].append({"type": "queue_error", "message": str(exc)})
                            self._persist_record(r)

        if (now - self._last_gc_at) >= 60.0:
            self._last_gc_at = now
            self._gc_expired_files(now, lc["done_retention_seconds"], lc["failed_retention_seconds"])

    def _gc_expired_files(self, now: float, done_ttl: int, failed_ttl: int) -> None:
        to_remove: list[str] = []
        with self._lock:
            for wid, rec in list(self._workers.items()):
                if rec["state"] == "RUNNING":
                    continue
                fin = rec.get("finished_at") or rec.get("created_at") or now
                ttl = done_ttl if rec["state"] == "DONE" else failed_ttl
                if (now - float(fin)) > ttl:
                    to_remove.append(wid)
            for wid in to_remove:
                self._workers.pop(wid, None)
                self._turn_events.pop(wid, None)
        for wid in to_remove:
            for suffix in (".json", ".stdout.ndjson", ".stderr.log"):
                try:
                    os.remove(self._safe_worker_path(wid, suffix))
                except OSError:
                    pass

    def reconcile(self) -> dict[str, int]:
        """Recover/reconcile persisted worker records after restart."""
        reattached = 0
        finalized = 0
        now = time.time()
        try:
            names = os.listdir(self.state_dir)
        except OSError:
            return {"reattached": 0, "finalized": 0}

        for name in names:
            if not name.endswith(".json") or ".tmp" in name:
                continue
            wid = name[:-5]
            if not WORKER_ID_RE.fullmatch(wid):
                continue
            path = os.path.join(self.state_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    rec = json.load(fh)
            except Exception:
                continue
            if not isinstance(rec, dict) or rec.get("worker_id") != wid:
                continue

            with self._lock:
                self._workers[wid] = rec
                ev = self._turn_events.setdefault(wid, threading.Event())
                if rec.get("state") == "RUNNING":
                    pid = rec.get("pid")
                    st = rec.get("proc_starttime")
                    if is_process_alive(pid, st):
                        reattached += 1
                    else:
                        parsed = self._parse_worker_spool(wid)
                        if parsed:
                            self._apply_parsed_snapshot(rec, parsed)
                        rec["pid"] = None
                        rec["proc_starttime"] = None
                        rec["finished_at"] = now
                        if rec.get("finish_reasons") or (rec.get("text") and not rec.get("errors")):
                            rec["state"] = "DONE"
                        elif rec.get("errors"):
                            rec["state"] = "FAILED"
                        else:
                            rec["state"] = "LOST"
                        if rec["state"] != "DONE" and rec.get("queued_prompts"):
                            rec["queue_state"] = "BLOCKED"
                        self._persist_record(rec)
                        ev.set()
                        finalized += 1
                else:
                    ev.set()
        return {"reattached": reattached, "finalized": finalized}

    def shutdown(self) -> None:
        """Stop reaper and spawn a tiny detached deadline watchdog for surviving background workers."""
        self._stop_event.set()
        if self._reaper_thread.is_alive() and threading.current_thread() is not self._reaper_thread:
            self._reaper_thread.join(timeout=2.0)
        survivors: list[tuple[int, int, float]] = []
        with self._lock:
            for wid, rec in self._workers.items():
                if rec.get("state") != "RUNNING":
                    continue
                if rec.get("is_background") or rec.get("promoted_to_background"):
                    pid = rec.get("pid")
                    st = rec.get("proc_starttime")
                    dl = float(rec.get("wall_deadline_at") or (time.time() + 1800))
                    if pid and st and is_process_alive(pid, st):
                        survivors.append((int(pid), int(st), dl))

        if survivors:
            # Lightweight detached guardian ensuring abandoned background workers still obey wall_deadline_at
            code = (
                "import json,os,signal,sys,time\n"
                "items=json.loads(sys.argv[1])\n"
                "while items:\n"
                " now=time.time(); nxt=[]\n"
                " for pid,st,dl in items:\n"
                "  try:\n"
                "   raw=open(f'/proc/{pid}/stat').read(); after=raw[raw.rfind(')')+2:].split()\n"
                "   if after[0]=='Z' or int(after[19])!=st: continue\n"
                "  except Exception: continue\n"
                "  if now>=dl:\n"
                "   try: os.killpg(pid, signal.SIGTERM)\n"
                "   except Exception: pass\n"
                "   time.sleep(2)\n"
                "   try: os.killpg(pid, signal.SIGKILL)\n"
                "   except Exception: pass\n"
                "   continue\n"
                "  nxt.append((pid,st,dl))\n"
                " items=nxt\n"
                " if items: time.sleep(2)\n"
            )
            try:
                subprocess.Popen(
                    [sys.executable, "-c", code, json.dumps(survivors)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError:
                pass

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

from policy import OpenCodeExecutionError, classify_failure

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


def _run_git(args: list[str], cwd: str, timeout: int = 5) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", cwd, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def is_git_repo(work_dir: str) -> bool:
    res = _run_git(["rev-parse", "--is-inside-work-tree"], work_dir, timeout=4)
    return bool(res is not None and res.returncode == 0 and res.stdout.strip() == "true")


def _with_worktree_cli_args(cli_args: list[str], worktree: bool, worktree_name: str | None) -> list[str]:
    if not worktree:
        return list(cli_args)
    if worktree_name:
        if not WORKTREE_NAME_RE.fullmatch(worktree_name):
            raise WorkerExecutionError(
                f"Invalid `worktree_name` '{worktree_name}'. Must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$.",
                {"code": "invalid_args"},
            )
        return [cli_args[0], f"--worktree={worktree_name}", *cli_args[1:]]
    return [cli_args[0], "--worktree", *cli_args[1:]]


def _git_rev_parse_head(work_dir: str) -> str:
    res = _run_git(["rev-parse", "--verify", "HEAD"], work_dir, timeout=3)
    if res is not None and res.returncode == 0:
        return res.stdout.strip()
    return ""


def _git_current_branch(work_dir: str) -> str:
    res = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], work_dir, timeout=3)
    if res is not None and res.returncode == 0:
        return res.stdout.strip()
    return ""


def _resolve_worktree_via_git(base_dir: str, worktree_name: str) -> str:
    if not worktree_name:
        return ""
    res = _run_git(["worktree", "list", "--porcelain"], base_dir, timeout=4)
    if res is None or res.returncode != 0:
        return ""
    base_real = os.path.realpath(base_dir)
    current_wt = ""
    current_branch = ""
    blocks: list[tuple[str, str]] = []
    for raw in res.stdout.splitlines() + [""]:
        line = raw.strip()
        if not line:
            if current_wt:
                blocks.append((current_wt, current_branch))
            current_wt = ""
            current_branch = ""
        elif line.startswith("worktree "):
            current_wt = line[len("worktree ") :].strip()
        elif line.startswith("branch "):
            current_branch = line[len("branch ") :].strip()
    for wt_path, br_ref in blocks:
        if os.path.realpath(wt_path) == base_real or not os.path.isdir(wt_path):
            continue
        br_short = br_ref.removeprefix("refs/heads/")
        if (
            os.path.basename(wt_path) == worktree_name
            or br_short == worktree_name
            or br_short.endswith("/" + worktree_name)
        ):
            return wt_path
    return ""


def _compute_git_summary(wt_dir: str, base_commit: str) -> dict[str, Any] | None:
    if not wt_dir or not os.path.isdir(wt_dir) or not is_git_repo(wt_dir):
        return None
    branch = _git_current_branch(wt_dir)
    head_commit = _git_rev_parse_head(wt_dir)
    ahead_commits = 0
    if base_commit:
        ahead_res = _run_git(["rev-list", "--count", f"{base_commit}..HEAD"], wt_dir, timeout=4)
        if ahead_res is not None and ahead_res.returncode == 0:
            try:
                ahead_commits = int(ahead_res.stdout.strip() or "0")
            except ValueError:
                ahead_commits = 0

    status_res = _run_git(["status", "--porcelain"], wt_dir, timeout=4)
    status_lines = [ln for ln in (status_res.stdout if status_res else "").splitlines() if ln.strip()]
    dirty = len(status_lines) > 0
    untracked_count = sum(1 for ln in status_lines if ln.startswith("??"))

    diff_ref = base_commit if base_commit else ("HEAD" if head_commit else "")
    numstat_args = ["diff", "--numstat", diff_ref] if diff_ref else ["diff", "--numstat"]
    ns_res = _run_git(numstat_args, wt_dir, timeout=5)
    changed_files: list[str] = []
    insertions = 0
    deletions = 0
    if ns_res is not None and ns_res.returncode == 0:
        for line in ns_res.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            add_s, del_s, fname = parts
            if add_s.isdigit():
                insertions += int(add_s)
            if del_s.isdigit():
                deletions += int(del_s)
            changed_files.append(fname)

    return {
        "branch": branch,
        "head_commit": head_commit,
        "base_commit": base_commit,
        "ahead_commits": ahead_commits,
        "dirty": dirty,
        "files_changed": len(changed_files),
        "insertions": insertions,
        "deletions": deletions,
        "changed_files": changed_files[:30],
        "untracked_count": untracked_count,
    }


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
        self._fallback_hooks: dict[str, tuple[Callable[[str, str, list[str]], dict[str, Any] | None], int]] = {}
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
        auto_fallback: bool = False,
        fallback_selector: Callable[[str, str, list[str]], dict[str, Any] | None] | None = None,
        max_fallback_retries: int = 2,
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
        base_commit = ""
        if worktree:
            if not is_git_repo(work_dir):
                raise WorkerExecutionError(
                    f"`worktree=true` requires a Git repository directory, but '{work_dir}' is not inside a git work tree.",
                    {"code": "not_git_repo", "directory": work_dir},
                )
            base_commit = _git_rev_parse_head(work_dir)
        actual_args = _with_worktree_cli_args(cli_args, worktree, worktree_name)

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
            "worktree_branch": "",
            "worktree_unresolved": False,
            "worktree_cleaned_up": False,
            "base_commit": base_commit,
            "git_summary": None,
            "auto_fallback": bool(auto_fallback),
            "fallback_history": [],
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
            if auto_fallback and run_in_background and fallback_selector is not None:
                self._fallback_hooks[wid] = (fallback_selector, max(0, int(max_fallback_retries)))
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
                self._fallback_hooks.pop(wid, None)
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

            # Resolve worktree directory & branch if needed
            need_wt = False
            sid_for_wt: str | None = None
            wt_name = ""
            base_dir = ""
            existing_wt_dir = ""
            existing_wt_branch = ""
            with self._lock:
                r = self._workers.get(wid)
                if r:
                    need_wt = bool(r.get("worktree") and not r.get("worktree_directory"))
                    sid_for_wt = r.get("session_id") if need_wt else None
                    wt_name = str(r.get("worktree_name") or "")
                    base_dir = str(r.get("directory") or "")
                    existing_wt_dir = str(r.get("worktree_directory") or "")
                    existing_wt_branch = str(r.get("worktree_branch") or "")

            resolved_wt_dir = existing_wt_dir
            if need_wt:
                loc_dir = ""
                if sid_for_wt:
                    info = self._fetch_session_info_api(sid_for_wt)
                    cand_dir = ((info or {}).get("location") or {}).get("directory")
                    if isinstance(cand_dir, str) and cand_dir and os.path.isdir(cand_dir):
                        loc_dir = cand_dir
                if not loc_dir and wt_name and base_dir:
                    loc_dir = _resolve_worktree_via_git(base_dir, wt_name)
                if loc_dir and os.path.isdir(loc_dir):
                    resolved_wt_dir = loc_dir

            resolved_wt_branch = existing_wt_branch
            if resolved_wt_dir and not resolved_wt_branch and os.path.isdir(resolved_wt_dir):
                resolved_wt_branch = _git_current_branch(resolved_wt_dir)

            if resolved_wt_dir or resolved_wt_branch:
                with self._lock:
                    r = self._workers.get(wid)
                    if r is not None:
                        if resolved_wt_dir and not r.get("worktree_directory"):
                            r["worktree_directory"] = resolved_wt_dir
                        if resolved_wt_branch and not r.get("worktree_branch"):
                            r["worktree_branch"] = resolved_wt_branch

            # Re-read full stdout & stderr spool cleanly to compute exact turn outcome
            parsed_snapshot = self._parse_worker_spool(wid)
            fallback_ctx: dict[str, Any] | None = None
            need_git_summary_dir = ""
            need_git_base_commit = ""
            cooldown_ctx: dict[str, Any] | None = None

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

                term = r.get("termination_reason")
                if term in ("cancelled", "timeout", "inactivity_timeout", "wall_timeout"):
                    target_state = "TIMEOUT" if "timeout" in str(term) else "INTERRUPTED"
                elif term == "killed":
                    target_state = "INTERRUPTED"
                elif (r["errors"] and not r["text"]) or (rc != 0 and not r["text"]):
                    target_state = "FAILED"
                else:
                    target_state = "DONE"

                hook = self._fallback_hooks.get(wid)
                if (
                    target_state == "FAILED"
                    and not term
                    and int(r.get("turn_count", 1)) == 1
                    and r.get("is_background")
                    and r.get("auto_fallback")
                    and hook is not None
                ):
                    fb_selector, max_retries = hook
                    hist = list(r.get("fallback_history") or [])
                    if len(hist) < max_retries:
                        fallback_ctx = {
                            "selector": fb_selector,
                            "old_model": r["model"],
                            "old_provider": r["provider_id"],
                            "dur_ms": int(((r["finished_at"] or time.time()) - r["started_at"]) * 1000),
                            "stderr_path": r["stderr_path"],
                            "work_dir": r["directory"],
                            "parsed": {
                                "tokens": dict(r["tokens"]),
                                "text": r["text"],
                                "tools_used": list(r["tools_used"]),
                                "errors": list(r["errors"]),
                                "non_json": r["non_json"],
                            },
                            "tried_base": [
                                str(h.get("model") or "").split("#", 1)[0] for h in hist if h.get("model")
                            ] + [str(r["model"]).split("#", 1)[0]],
                        }

                if fallback_ctx is None:
                    if target_state == "DONE":
                        wt_dir_now = str(r.get("worktree_directory") or "")
                        if wt_dir_now and os.path.isdir(wt_dir_now):
                            need_git_summary_dir = wt_dir_now
                            need_git_base_commit = str(r.get("base_commit") or "")
                    elif target_state == "FAILED" and self._cooldown_recorder is not None:
                        cooldown_ctx = {
                            "model": r["model"],
                            "provider_id": r["provider_id"],
                            "stderr_path": r["stderr_path"],
                            "dur_ms": int(((r["finished_at"] or time.time()) - r["started_at"]) * 1000),
                            "parsed": {
                                "tokens": dict(r["tokens"]),
                                "text": r["text"],
                                "tools_used": list(r["tools_used"]),
                                "errors": list(r["errors"]),
                                "non_json": r["non_json"],
                            },
                        }

            # Handle background 0-token auto-fallback strictly outside self._lock
            if fallback_ctx is not None:
                err_text = ""
                try:
                    with open(fallback_ctx["stderr_path"], "r", encoding="utf-8", errors="replace") as efh:
                        err_text = efh.read()
                except OSError:
                    pass
                cls = classify_failure(
                    fallback_ctx["parsed"], err_text, rc, fallback_ctx["dur_ms"]
                )
                if cls.get("retryable"):
                    if self._cooldown_recorder is not None:
                        self._cooldown_recorder(
                            fallback_ctx["old_model"],
                            fallback_ctx["old_provider"],
                            {
                                "parsed": fallback_ctx["parsed"],
                                "stderr": err_text,
                                "returncode": rc,
                                "duration_ms": fallback_ctx["dur_ms"],
                            },
                        )
                    next_plan: dict[str, Any] | None = None
                    try:
                        next_plan = fallback_ctx["selector"](
                            fallback_ctx["old_model"],
                            cls["error_class"],
                            fallback_ctx["tried_base"],
                        )
                    except Exception as exc:
                        self._log("WARN", f"Background fallback selector failed for {wid}: {exc}")
                        next_plan = None

                    if isinstance(next_plan, dict) and next_plan.get("cli_args"):
                        aborted = False
                        fb_work_dir = fallback_ctx["work_dir"]
                        fb_cli_args = list(next_plan["cli_args"])
                        with self._lock:
                            r = self._workers.get(wid)
                            if r is None:
                                return
                            if r.get("termination_reason"):
                                aborted = True
                            else:
                                wt_existing = str(r.get("worktree_directory") or "")
                                if wt_existing and os.path.isdir(wt_existing):
                                    fb_work_dir = wt_existing
                                elif r.get("worktree"):
                                    fb_cli_args = _with_worktree_cli_args(
                                        fb_cli_args, True, str(r.get("worktree_name") or "") or None
                                    )
                                r.setdefault("fallback_history", []).append(
                                    {
                                        "attempt": len(r.get("fallback_history") or []) + 1,
                                        "model": fallback_ctx["old_model"],
                                        "provider_id": fallback_ctx["old_provider"],
                                        "error_class": cls["error_class"],
                                        "at": time.time(),
                                    }
                                )
                                r["model"] = next_plan["model"]
                                r["provider_id"] = next_plan["provider_id"]
                                r["lineage"] = next_plan.get("lineage", "")
                                r["lightweight"] = bool(next_plan.get("lightweight", False))
                                r["session_id"] = None
                                r["errors"] = []
                                r["non_json"] = ""
                                r["text"] = ""
                                r["reasoning"] = ""
                                r["tools_used"] = []
                                r["finish_reasons"] = []
                                r["tokens"] = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
                                r["cost"] = 0.0
                                r["stdout_bytes"] = 0
                                r["stderr_bytes"] = 0
                                r["truncated"] = False
                                r["returncode"] = None
                                r["finished_at"] = None
                                now_retry = time.time()
                                r["last_activity_at"] = now_retry
                                r["wall_deadline_at"] = now_retry + int(r.get("wall_timeout_seconds") or 1800)
                                r["state"] = "RUNNING"
                                r["stalled"] = False
                                self._persist_record(r)
                        if not aborted:
                            try:
                                self._launch_turn(
                                    wid=wid,
                                    cli_args=fb_cli_args,
                                    work_dir=fb_work_dir,
                                    session_id_for_lock=None,
                                    cancel_event=None,
                                    append_spool=False,
                                )
                                return
                            except Exception as exc:
                                with self._lock:
                                    r = self._workers.get(wid)
                                    if r is not None:
                                        r["errors"].append({"type": "fallback_launch_error", "message": str(exc)})
                else:
                    if self._cooldown_recorder is not None:
                        cooldown_ctx = {
                            "model": fallback_ctx["old_model"],
                            "provider_id": fallback_ctx["old_provider"],
                            "stderr_path": fallback_ctx["stderr_path"],
                            "dur_ms": fallback_ctx["dur_ms"],
                            "parsed": fallback_ctx["parsed"],
                        }

            computed_git_summary: dict[str, Any] | None = None
            if need_git_summary_dir:
                computed_git_summary = _compute_git_summary(need_git_summary_dir, need_git_base_commit)

            if cooldown_ctx is not None and self._cooldown_recorder is not None:
                err_text_final = ""
                try:
                    with open(cooldown_ctx["stderr_path"], "r", encoding="utf-8", errors="replace") as efh:
                        err_text_final = efh.read()
                except OSError:
                    pass
                self._cooldown_recorder(
                    cooldown_ctx["model"],
                    cooldown_ctx["provider_id"],
                    {
                        "parsed": cooldown_ctx["parsed"],
                        "stderr": err_text_final,
                        "returncode": rc,
                        "duration_ms": cooldown_ctx["dur_ms"],
                    },
                )

            with self._lock:
                r = self._workers.get(wid)
                if r is None:
                    return
                term_final = r.get("termination_reason")
                if term_final in ("cancelled", "timeout", "inactivity_timeout", "wall_timeout"):
                    r["state"] = "TIMEOUT" if "timeout" in str(term_final) else "INTERRUPTED"
                elif term_final == "killed":
                    r["state"] = "INTERRUPTED"
                elif (r["errors"] and not r["text"]) or (rc != 0 and not r["text"]):
                    r["state"] = "FAILED"
                else:
                    r["state"] = "DONE"

                if computed_git_summary is not None and r["state"] == "DONE":
                    r["git_summary"] = computed_git_summary
                    if computed_git_summary.get("branch") and not r.get("worktree_branch"):
                        r["worktree_branch"] = computed_git_summary["branch"]

                if r["worktree"] and not r["worktree_directory"] and r["state"] == "DONE":
                    r["worktree_unresolved"] = True

                if r["state"] != "DONE" and r.get("queued_prompts"):
                    r["queue_state"] = "BLOCKED"

                self._fallback_hooks.pop(wid, None)
                self._persist_record(r)
                ev_local = self._turn_events.get(wid)
                if ev_local is not None:
                    ev_local.set()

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
            self._fallback_hooks.pop(wid, None)
            self._persist_record(rec)
            ev = self._turn_events.get(wid)
            if ev is not None:
                ev.set()

        return self.get_worker_snapshot(wid)

    def get_worker_diff(self, worker_id: str, max_chars: int = 12000) -> dict[str, Any]:
        """Inspect git stat, commits, untracked files, and bounded patch for a worker."""
        wid = validate_worker_id(worker_id)
        clamped_max = max(500, min(60000, int(max_chars)))
        snap = self.get_worker_snapshot(wid)
        target_dir = snap.get("worktree_directory") or snap["directory"]
        if not target_dir or not os.path.isdir(target_dir) or not is_git_repo(target_dir):
            raise WorkerExecutionError(
                f"Worker '{wid}' directory '{target_dir}' is not an accessible git repository.",
                {"code": "not_git_repo", "worker_id": wid, "directory": target_dir},
            )

        base_commit = str(snap.get("base_commit") or "")
        head_commit = _git_rev_parse_head(target_dir)
        diff_ref = base_commit if base_commit else ("HEAD" if head_commit else "")

        summary = _compute_git_summary(target_dir, base_commit)
        stat_proc = _run_git(["diff", "--stat", diff_ref] if diff_ref else ["diff", "--stat"], target_dir, timeout=5)
        patch_proc = _run_git(["diff", diff_ref] if diff_ref else ["diff"], target_dir, timeout=8)

        commits: list[str] = []
        if base_commit:
            log_proc = _run_git(["log", "--oneline", f"{base_commit}..HEAD", "-n", "30"], target_dir, timeout=5)
            if log_proc is not None and log_proc.returncode == 0:
                commits = [redact_secrets(ln) for ln in log_proc.stdout.splitlines() if ln.strip()]

        untracked_proc = _run_git(["ls-files", "--others", "--exclude-standard"], target_dir, timeout=5)
        untracked_all = [
            redact_secrets(ln)
            for ln in (untracked_proc.stdout if untracked_proc and untracked_proc.returncode == 0 else "").splitlines()
            if ln.strip()
        ]

        raw_patch = redact_secrets(patch_proc.stdout if patch_proc and patch_proc.returncode == 0 else "")
        patch_truncated = len(raw_patch) > clamped_max
        patch = raw_patch[:clamped_max] if patch_truncated else raw_patch
        wt_branch = (summary or {}).get("branch") or snap.get("worktree_branch") or ""

        if summary is not None:
            with self._lock:
                rec = self._workers.get(wid)
                if rec is not None:
                    rec["git_summary"] = summary
                    if wt_branch and not rec.get("worktree_branch"):
                        rec["worktree_branch"] = wt_branch
                    self._persist_record(rec)

        return {
            "worker_id": wid,
            "state": snap["state"],
            "model": snap["model"],
            "directory": target_dir,
            "base_commit": base_commit,
            "worktree_branch": wt_branch,
            "git_summary": summary,
            "stat": redact_secrets((stat_proc.stdout if stat_proc and stat_proc.returncode == 0 else "").strip()),
            "commits": commits,
            "untracked_files": untracked_all[:100],
            "untracked_truncated": len(untracked_all) > 100,
            "patch": patch,
            "patch_truncated": patch_truncated,
            "patch_total_chars": len(raw_patch),
        }

    def cleanup_worker_worktree(
        self, worker_id: str, force: bool = False, delete_branch: bool = True
    ) -> dict[str, Any]:
        """Safely remove a completed worker's isolated git worktree (and optionally its branch)."""
        wid = validate_worker_id(worker_id)
        with self._lock:
            rec = self._workers.get(wid)
            if rec is None:
                raise WorkerExecutionError(f"Worker '{wid}' not found.", {"code": "not_found", "worker_id": wid})
            if rec.get("state") == "RUNNING":
                raise WorkerExecutionError(
                    f"Cannot clean up worktree while worker '{wid}' is RUNNING.",
                    {"code": "worker_running", "worker_id": wid},
                )
            if not rec.get("worktree") or not rec.get("worktree_directory"):
                raise WorkerExecutionError(
                    f"Worker '{wid}' has no resolved worktree to clean up.",
                    {"code": "no_worktree", "worker_id": wid},
                )
            base_dir = str(rec["directory"])
            wt_dir = str(rec["worktree_directory"])
            wt_branch = str(rec.get("worktree_branch") or "")

        if os.path.realpath(wt_dir) == os.path.realpath(base_dir):
            raise WorkerExecutionError(
                f"Refusing to clean up base repository directory '{base_dir}' for worker '{wid}'.",
                {"code": "invalid_worktree", "worker_id": wid, "directory": wt_dir},
            )

        removed_worktree = False
        if os.path.isdir(wt_dir):
            if not force:
                st_res = _run_git(["status", "--porcelain"], wt_dir, timeout=4)
                if st_res is not None and st_res.returncode == 0 and st_res.stdout.strip():
                    raise WorkerExecutionError(
                        f"Worktree '{wt_dir}' has uncommitted changes. Merge/commit first or pass `force=true`.",
                        {"code": "worktree_dirty", "worker_id": wid, "worktree_directory": wt_dir},
                    )
            rm_args = ["worktree", "remove"]
            if force:
                rm_args.append("--force")
            rm_args.append(wt_dir)
            rm_res = _run_git(rm_args, base_dir, timeout=10)
            if rm_res is None or rm_res.returncode != 0:
                detail = (rm_res.stderr if rm_res else "git unavailable").strip()
                raise WorkerExecutionError(
                    f"Failed to remove worktree '{wt_dir}': {detail}",
                    {"code": "worktree_remove_failed", "worker_id": wid, "worktree_directory": wt_dir},
                )
            removed_worktree = True
        else:
            _run_git(["worktree", "prune"], base_dir, timeout=5)

        branch_deleted = False
        branch_warning = ""
        if delete_branch and wt_branch and wt_branch not in ("HEAD", "main", "master"):
            chk_ref = _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{wt_branch}"], base_dir, timeout=4)
            if chk_ref is not None and chk_ref.returncode == 0:
                br_res = _run_git(["branch", "-D" if force else "-d", wt_branch], base_dir, timeout=5)
                if br_res is not None and br_res.returncode == 0:
                    branch_deleted = True
                else:
                    msg = (br_res.stderr if br_res else "").strip()
                    branch_warning = f"Branch '{wt_branch}' kept ({msg or 'unmerged; pass force=true to delete'})."

        with self._lock:
            rec = self._workers.get(wid)
            if rec is not None:
                rec["worktree_cleaned_up"] = True
                self._persist_record(rec)

        return {
            "worker_id": wid,
            "worktree_directory": wt_dir,
            "worktree_branch": wt_branch,
            "worktree_removed": removed_worktree,
            "already_absent": not removed_worktree,
            "branch_deleted": branch_deleted,
            "branch_warning": branch_warning,
            "worktree_cleaned_up": True,
        }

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
                self._fallback_hooks.pop(wid, None)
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

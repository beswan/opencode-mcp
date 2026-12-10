"""Incremental NDJSON spool parsing, secret redaction, activity tracking, and disk sanitization."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import secrets
import threading
import time
from typing import Any

from policy import OpenCodeExecutionError

MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # 4 MiB per stream

_SECRET_PATTERN = re.compile(
    r"(?:"
    r"(?i:\b(?:Bearer\s+[A-Za-z0-9._\-=]{12,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}))"
    r"|(?i:\b(?:bot)?\d{8,12}:[A-Za-z0-9_-]{30,}\b)"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r")"
)
_KV_SECRET_PATTERN = re.compile(
    r"(?i)"
    r"(\b(?:[A-Za-z_][A-Za-z0-9_.-]*?)?(?:TOKEN(?!S(?:\b|_))|SECRET(?!S(?:\b|_))|API_?KEY|PASSWORD|PASSWD|PRIVATE_?KEY|AUTH_?KEY)[A-Za-z0-9_.-]*[\"']?[ \t]*[:=][ \t]*)"
    r"(?:(\\\")[^\r\n\"]*?\\\"|(\\')[^\r\n']*?\\'|([\"'])(?:\\.|(?!\4)[^\r\n])+?\4|(?:(?!(?:\\[nrt\"']))[^\s\"'&;(){}\[\]<>,])+)"
)
_NON_SECRET_TOKEN_KEY_RE = re.compile(
    r"(?i)(?:^|[._-])tokens?(?:[._-])?(?:count|counts|limit|limits|budget|usage|used|remaining|rate|size|len|length|cost|price|window|ratio|pct|percent|total|input|output|cached?|reasoning|speed|tps|max|min|avg)(?:\b|$)"
)
_STRONG_SECRET_KEY_RE = re.compile(
    r"(?i)(?:secret|password|passwd|api_?key|private_?key|auth_?key)"
)
_HARMLESS_SCALAR_RE = re.compile(r"(?i)^(?:\d{1,7}(?:\.\d+)?|true|false|null|none)$")


class WorkerExecutionError(OpenCodeExecutionError):
    """Structured error raised by worker lifecycle or validation operations."""


def _replace_kv_secret(match: re.Match[str]) -> str:
    prefix = match.group(1)
    key_part = re.sub(r"[\"'\s:=]+$", "", prefix).strip()
    raw_val = match.group(0)[len(prefix) :].strip()
    if (
        raw_val.startswith('\\"') and raw_val.endswith('\\"')
        or raw_val.startswith("\\'") and raw_val.endswith("\\'")
    ) and len(raw_val) >= 4:
        unquoted_val = raw_val[2:-2].strip()
    elif (
        len(raw_val) >= 2
        and raw_val[0] == raw_val[-1]
        and raw_val[0] in ("'", '"')
    ):
        unquoted_val = raw_val[1:-1].strip()
    else:
        unquoted_val = raw_val

    if _NON_SECRET_TOKEN_KEY_RE.search(key_part) and not _STRONG_SECRET_KEY_RE.search(key_part):
        return match.group(0)
    if not _STRONG_SECRET_KEY_RE.search(key_part) and _HARMLESS_SCALAR_RE.fullmatch(unquoted_val):
        return match.group(0)

    if match.group(2):
        return f'{prefix}\\"[REDACTED]\\"'
    if match.group(3):
        return f"{prefix}\\'[REDACTED]\\'"
    quote = match.group(4)
    if quote:
        return f"{prefix}{quote}[REDACTED]{quote}"
    return f"{prefix}[REDACTED]"


def redact_secrets(text: str) -> str:
    """Redact common token formats before storing, logging, or returning text."""
    redacted = _SECRET_PATTERN.sub("[REDACTED]", text)
    return _KV_SECRET_PATTERN.sub(_replace_kv_secret, redacted)


def redact_deep(value: Any) -> Any:
    """Recursively redact secrets across nested JSON-compatible structures."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_deep(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_deep(v) for k, v in value.items()}
    return value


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


def _empty_tokens() -> dict[str, int]:
    return {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}


@dataclass
class SpoolParseState:
    """Incremental byte-offset parse state for a worker's stdout NDJSON spool."""

    stdout_path: str = ""
    byte_offset: int = 0
    remainder_bytes: bytes = b""
    session_id: str | None = None
    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    tools_used: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    non_json_lines: list[str] = field(default_factory=list)
    finish_reasons: list[str] = field(default_factory=list)
    total_cost: float = 0.0
    tokens: dict[str, int] = field(default_factory=_empty_tokens)
    stdout_bytes: int = 0
    stderr_bytes: int = 0
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    last_mtime: float = 0.0
    _cached_core: dict[str, Any] | None = field(default=None, repr=False)
    _dirty: bool = field(default=True, repr=False)

    def reset(self, stdout_path: str = "") -> None:
        """Reset incremental accumulators after path change or file shrink/truncation."""
        self.stdout_path = stdout_path
        self.byte_offset = 0
        self.remainder_bytes = b""
        self.session_id = None
        self.text_parts.clear()
        self.reasoning_parts.clear()
        self.tools_used.clear()
        self.errors.clear()
        self.non_json_lines.clear()
        self.finish_reasons.clear()
        self.total_cost = 0.0
        self.tokens = _empty_tokens()
        self.stdout_bytes = 0
        self.stderr_bytes = 0
        self.stdout_truncated = False
        self.stderr_truncated = False
        self.last_mtime = 0.0
        self._cached_core = None
        self._dirty = True

    def ingest_line(self, raw_line: str) -> None:
        """Ingest one complete NDJSON (or non-JSON) line into incremental accumulators."""
        line = raw_line.strip()
        if not line:
            return
        self._dirty = True
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            self.non_json_lines.append(redact_secrets(line))
            return

        if not isinstance(obj, dict):
            return

        part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
        sid = obj.get("sessionID") or obj.get("session_id") or part.get("sessionID")
        if isinstance(sid, str) and sid:
            self.session_id = sid

        etype = obj.get("type")
        if etype == "text":
            txt = part.get("text")
            if isinstance(txt, str) and txt:
                self.text_parts.append(redact_secrets(txt))
        elif etype == "reasoning":
            rtxt = part.get("text")
            if isinstance(rtxt, str) and rtxt:
                self.reasoning_parts.append(redact_secrets(rtxt))
        elif etype == "tool_use":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            tool_name = redact_secrets(str(part.get("tool") or state.get("title") or "tool"))
            status = redact_secrets(str(state.get("status") or "unknown"))
            summary = _summarize_tool_input(state.get("input"))
            self.tools_used.append({"tool": tool_name, "status": status, "summary": summary})
        elif etype == "step_finish":
            reason = part.get("reason")
            if isinstance(reason, str) and reason:
                self.finish_reasons.append(reason)
            cost = part.get("cost")
            if isinstance(cost, (int, float)):
                self.total_cost += float(cost)
            ptok = part.get("tokens")
            if isinstance(ptok, dict):
                self.tokens["input"] += int(ptok.get("input") or 0)
                self.tokens["output"] += int(ptok.get("output") or 0)
                self.tokens["reasoning"] += int(ptok.get("reasoning") or 0)
                cache = ptok.get("cache") if isinstance(ptok.get("cache"), dict) else {}
                self.tokens["cache_read"] += int(cache.get("read") or 0)
                self.tokens["cache_write"] += int(cache.get("write") or 0)
        elif etype == "error":
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {}
            err_type = redact_secrets(str(err.get("type") or "error"))
            err_msg = redact_secrets(
                str(err.get("message") or obj.get("message") or err or "Unknown error")
            )
            self.errors.append(
                {"type": err_type, "message": err_msg, "raw": redact_secrets(line)[:400]}
            )

    def _ensure_cached_core(self) -> dict[str, Any]:
        if self._dirty or self._cached_core is None:
            self._cached_core = {
                "session_id": self.session_id,
                "text": "\n".join(self.text_parts).strip(),
                "reasoning": "\n\n".join(self.reasoning_parts).strip(),
                "tools_used": list(self.tools_used),
                "errors": list(self.errors),
                "non_json": "\n".join(self.non_json_lines).strip(),
                "finish_reasons": list(self.finish_reasons),
                "cost": self.total_cost,
                "tokens": dict(self.tokens),
            }
            self._dirty = False
        return self._cached_core

    def build_result(self, *, flush_remainder: bool = False) -> dict[str, Any]:
        """Build a snapshot dict, optionally flushing an uncapped trailing partial line transiently."""
        core = self._ensure_cached_core()
        has_unflushed = bool(
            flush_remainder and self.remainder_bytes and not self.stdout_truncated
        )
        if not has_unflushed:
            return {
                "session_id": core["session_id"],
                "text": core["text"],
                "reasoning": core["reasoning"],
                "tools_used": [dict(t) for t in core["tools_used"]],
                "errors": [dict(e) for e in core["errors"]],
                "non_json": core["non_json"],
                "finish_reasons": list(core["finish_reasons"]),
                "cost": core["cost"],
                "tokens": dict(core["tokens"]),
                "stdout_bytes": self.stdout_bytes,
                "stderr_bytes": self.stderr_bytes,
                "truncated": self.stdout_truncated or self.stderr_truncated,
            }

        extra = SpoolParseState()
        extra.ingest_line(self.remainder_bytes.decode("utf-8", errors="replace"))
        extra_text = "\n".join(extra.text_parts).strip()
        extra_reas = "\n\n".join(extra.reasoning_parts).strip()
        extra_nj = "\n".join(extra.non_json_lines).strip()
        merged_tokens = dict(core["tokens"])
        for k, v in extra.tokens.items():
            merged_tokens[k] = merged_tokens.get(k, 0) + v
        return {
            "session_id": extra.session_id or core["session_id"],
            "text": "\n".join(p for p in (core["text"], extra_text) if p).strip(),
            "reasoning": "\n\n".join(p for p in (core["reasoning"], extra_reas) if p).strip(),
            "tools_used": [dict(t) for t in core["tools_used"]] + list(extra.tools_used),
            "errors": [dict(e) for e in core["errors"]] + list(extra.errors),
            "non_json": "\n".join(p for p in (core["non_json"], extra_nj) if p).strip(),
            "finish_reasons": list(core["finish_reasons"]) + list(extra.finish_reasons),
            "cost": core["cost"] + extra.total_cost,
            "tokens": merged_tokens,
            "stdout_bytes": self.stdout_bytes,
            "stderr_bytes": self.stderr_bytes,
            "truncated": self.stdout_truncated or self.stderr_truncated,
        }


def parse_run_events(stdout_text: str) -> dict[str, Any]:
    """Parse NDJSON event stream emitted by `opencode run --format json`."""
    state = SpoolParseState()
    for raw_line in stdout_text.splitlines():
        state.ingest_line(raw_line)
    res = state.build_result(flush_remainder=False)
    return {
        "session_id": res["session_id"],
        "text": res["text"],
        "reasoning": res["reasoning"],
        "tools_used": res["tools_used"],
        "errors": res["errors"],
        "non_json": res["non_json"],
        "finish_reasons": res["finish_reasons"],
        "cost": res["cost"],
        "tokens": res["tokens"],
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


def stat_spools(stdout_path: str, stderr_path: str) -> tuple[int, int, float]:
    out_size = 0
    err_size = 0
    max_mtime = 0.0
    for path, is_out in ((stdout_path, True), (stderr_path, False)):
        if not path:
            continue
        try:
            st = os.stat(path)
            sz = int(st.st_size)
            if is_out:
                out_size = sz
            else:
                err_size = sz
            max_mtime = max(max_mtime, float(st.st_mtime))
        except OSError:
            pass
    return out_size, err_size, max_mtime


def update_spool_state(
    state: SpoolParseState,
    stdout_path: str,
    stderr_path: str,
    *,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
    flush_remainder: bool = False,
) -> dict[str, Any] | None:
    """Incrementally read and parse only newly appended stdout bytes up to max_output_bytes."""
    try:
        st_out = os.stat(stdout_path)
        out_size = int(st_out.st_size)
        out_mtime = float(st_out.st_mtime)
    except OSError:
        return None

    err_size = 0
    err_mtime = 0.0
    if stderr_path:
        try:
            st_err = os.stat(stderr_path)
            err_size = int(st_err.st_size)
            err_mtime = float(st_err.st_mtime)
        except OSError:
            err_size = 0

    if (
        state.stdout_path != stdout_path
        or out_size < state.byte_offset
        or state.byte_offset > max_output_bytes
    ):
        state.reset(stdout_path)

    stdout_truncated = out_size > max_output_bytes
    stderr_truncated = err_size > max_output_bytes
    target_offset = min(out_size, max_output_bytes)

    if state.byte_offset < target_offset:
        to_read = target_offset - state.byte_offset
        try:
            with open(stdout_path, "rb") as fh:
                fh.seek(state.byte_offset, os.SEEK_SET)
                chunk = fh.read(to_read)
                if not stdout_truncated and state.byte_offset + len(chunk) == max_output_bytes:
                    if fh.read(1):
                        stdout_truncated = True
                        out_size = max(out_size, max_output_bytes + 1)
        except OSError:
            return None

        if chunk:
            state.byte_offset += len(chunk)
            buf = state.remainder_bytes + chunk
            last_nl = buf.rfind(b"\n")
            if last_nl >= 0:
                complete = buf[: last_nl + 1]
                state.remainder_bytes = buf[last_nl + 1 :]
                for line in complete.decode("utf-8", errors="replace").splitlines():
                    state.ingest_line(line)
            else:
                state.remainder_bytes = buf

    state.stdout_bytes = out_size
    state.stderr_bytes = err_size
    state.stdout_truncated = stdout_truncated
    state.stderr_truncated = stderr_truncated
    state.last_mtime = max(out_mtime, err_mtime)
    return state.build_result(flush_remainder=flush_remainder)


def extract_session_id_from_spool(
    stdout_path: str, max_output_bytes: int = MAX_OUTPUT_BYTES
) -> str | None:
    if not stdout_path:
        return None
    try:
        with open(stdout_path, "rb") as fh:
            total = 0
            while total < max_output_bytes:
                raw_line = fh.readline(max_output_bytes - total)
                if not raw_line:
                    break
                total += len(raw_line)
                s = raw_line.decode("utf-8", errors="replace").strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                part = obj.get("part") if isinstance(obj.get("part"), dict) else {}
                sid = obj.get("sessionID") or obj.get("session_id") or part.get("sessionID")
                if isinstance(sid, str) and sid:
                    return sid
    except OSError:
        return None
    return None


def read_stderr_tail(
    stderr_path: str, max_chars: int = 2000, read_cap_bytes: int = 65536
) -> str:
    if not stderr_path:
        return ""
    try:
        with open(stderr_path, "rb") as efh:
            efh.seek(0, os.SEEK_END)
            size = efh.tell()
            if size <= 0:
                return ""
            offset = max(0, size - read_cap_bytes)
            efh.seek(offset, os.SEEK_SET)
            raw = efh.read(read_cap_bytes)
    except OSError:
        return ""
    text = redact_secrets(raw.decode("utf-8", errors="replace"))
    if max_chars > 0 and len(text) > max_chars:
        return text[-max_chars:]
    return text


def update_activity_from_stats(
    rec: dict[str, Any],
    out_size: int,
    err_size: int,
    max_mtime: float,
    *,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> bool:
    prev_total = int(rec.get("stdout_bytes") or 0) + int(rec.get("stderr_bytes") or 0)
    curr_total = out_size + err_size
    prev_act = float(rec.get("last_activity_at") or 0.0)
    changed = False
    if curr_total > prev_total or max_mtime > prev_act:
        rec["last_activity_at"] = max(max_mtime, time.time()) if curr_total > prev_total else max_mtime
        rec["stdout_bytes"] = out_size
        rec["stderr_bytes"] = err_size
        rec["stalled"] = False
        if out_size > max_output_bytes or err_size > max_output_bytes:
            rec["truncated"] = True
        changed = True
    return changed


def sanitize_spool_file(
    path: str, *, keep_tail: bool, max_output_bytes: int = MAX_OUTPUT_BYTES
) -> int | None:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    size = int(st.st_size)
    if size == 0:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return 0

    oversized = size > max_output_bytes
    try:
        with open(path, "rb") as fh:
            if oversized and keep_tail:
                fh.seek(size - max_output_bytes, os.SEEK_SET)
            raw = fh.read(max_output_bytes)
    except OSError:
        return None

    if oversized and not keep_tail and not raw.endswith(b"\n"):
        last_nl = raw.rfind(b"\n")
        if last_nl >= 0:
            raw = raw[: last_nl + 1]

    decoded = raw.decode("utf-8", errors="replace")
    redacted = redact_secrets(decoded)
    if not oversized and redacted == decoded:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return size

    encoded = redacted.encode("utf-8")
    if len(encoded) > max_output_bytes:
        encoded = encoded[:max_output_bytes]
    tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    fd = -1
    try:
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            written += os.write(fd, view[written:])
        os.close(fd)
        fd = -1
        os.replace(tmp_path, path)
    except OSError:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None
    return len(encoded)


def sanitize_exited_spools(
    stdout_path: str, stderr_path: str, *, max_output_bytes: int = MAX_OUTPUT_BYTES
) -> tuple[int | None, int | None]:
    out_len = sanitize_spool_file(
        stdout_path, keep_tail=False, max_output_bytes=max_output_bytes
    )
    err_len = sanitize_spool_file(
        stderr_path, keep_tail=True, max_output_bytes=max_output_bytes
    )
    return out_len, err_len

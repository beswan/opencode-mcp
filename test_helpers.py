"""Test isolation helpers for opencode-mcp unit and integration tests."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import os
import sys
import tempfile
from typing import Any, Callable, Iterator, Mapping

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_POLICY_PATH = os.path.join(REPO_ROOT, "routing_policy.example.toml")

_ISOLATED_CLEAR_KEYS = (
    "OPENCODE_MCP_ALLOWED_ROOTS",
    "OPENCODE_MCP_DEFAULT_DIR",
    "OPENCODE_MCP_DEFAULT_MODEL",
    "OPENCODE_MCP_TEST_HANDOVER_SECONDS",
)


def _extract_worker_registry(target: Any) -> Any:
    """Resolve a WorkerRegistry (or object with .shutdown) from WorkerRegistry, ToolHandlers, or MCPServer."""
    if hasattr(target, "shutdown") and callable(target.shutdown):
        return target
    workers = getattr(target, "workers", None)
    if workers is not None and hasattr(workers, "shutdown") and callable(workers.shutdown):
        return workers
    handlers = getattr(target, "handlers", None)
    if handlers is not None:
        h_workers = getattr(handlers, "workers", None)
        if h_workers is not None and hasattr(h_workers, "shutdown") and callable(h_workers.shutdown):
            return h_workers
    raise TypeError(f"Cannot extract WorkerRegistry with shutdown() from {target!r}")


@dataclass
class IsolatedEnv:
    """Isolated temporary directories, environment state, and WorkerRegistry tracking."""

    tmpdir: tempfile.TemporaryDirectory[str]
    root: str
    state_dir: str
    policy_file: str
    aa_cache_file: str
    log_file: str
    _orig_env: dict[str, str | None] = field(default_factory=dict, repr=False)
    _tracked_workers: list[Any] = field(default_factory=list, repr=False)

    def track_workers(self, target: Any) -> Any:
        """Register a WorkerRegistry, ToolHandlers, or MCPServer for shutdown on cleanup."""
        reg = _extract_worker_registry(target)
        if all(existing is not reg for existing in self._tracked_workers):
            self._tracked_workers.append(reg)
        return target

    def shutdown_tracked(self) -> None:
        """Shut down all tracked WorkerRegistry instances cleanly in reverse order."""
        errors: list[Exception] = []
        while self._tracked_workers:
            reg = self._tracked_workers.pop()
            try:
                reg.shutdown()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                errors.append(exc)
        if errors:
            raise errors[0]

    def set_env(self, key: str, value: str | None) -> None:
        """Set or unset an environment variable while recording its original value for restore."""
        if key not in self._orig_env:
            self._orig_env[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
        if key == "OPENCODE_MCP_LOG_FILE":
            srv_mod = sys.modules.get("server")
            if srv_mod is not None and hasattr(srv_mod, "LOGGER"):
                srv_mod.LOGGER._log_path = "" if value is None else value

    def write_policy(self, text: str, path: str | None = None) -> str:
        """Write TOML policy content with 0600 permissions to the isolated policy file."""
        target = path or self.policy_file
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(target, 0o600)
        return target


@contextlib.contextmanager
def isolated_env(
    *,
    copy_example_policy: bool = True,
    policy_text: str | None = None,
    policy_transform: Callable[[str], str] | None = None,
    extra_env: Mapping[str, str | None] | None = None,
    prefix: str = "opencode-mcp-test-",
) -> Iterator[IsolatedEnv]:
    """Isolate OPENCODE_MCP state, log, policy, and AA cache paths into a temporary directory."""
    tmpdir = tempfile.TemporaryDirectory(prefix=prefix)
    root = tmpdir.name
    state_dir = os.path.join(root, "state")
    policy_file = os.path.join(root, "routing_policy.toml")
    aa_cache_file = os.path.join(root, "aa_benchmarks.json")
    log_file = ""

    env_patch: dict[str, str | None] = {
        "OPENCODE_MCP_STATE_DIR": state_dir,
        "OPENCODE_MCP_LOG_FILE": log_file,
        "OPENCODE_MCP_POLICY_FILE": policy_file,
        "OPENCODE_MCP_AA_CACHE_FILE": aa_cache_file,
    }
    for key in _ISOLATED_CLEAR_KEYS:
        env_patch[key] = None
    if extra_env:
        env_patch.update(extra_env)

    orig_env = {key: os.environ.get(key) for key in env_patch}
    srv_mod = sys.modules.get("server")
    has_srv_logger = srv_mod is not None and hasattr(srv_mod, "LOGGER")
    orig_logger_path = srv_mod.LOGGER._log_path if has_srv_logger else None

    iso = IsolatedEnv(
        tmpdir=tmpdir,
        root=root,
        state_dir=state_dir,
        policy_file=policy_file,
        aa_cache_file=aa_cache_file,
        log_file=str(env_patch.get("OPENCODE_MCP_LOG_FILE") or ""),
        _orig_env=orig_env,
    )

    try:
        if policy_text is not None:
            iso.write_policy(policy_text, policy_file)
        elif copy_example_policy and os.path.exists(EXAMPLE_POLICY_PATH):
            with open(EXAMPLE_POLICY_PATH, "r", encoding="utf-8") as src:
                text = src.read()
            if policy_transform is not None:
                text = policy_transform(text)
            iso.write_policy(text, policy_file)

        for key, val in env_patch.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

        if has_srv_logger:
            srv_mod.LOGGER._log_path = iso.log_file

        yield iso
    finally:
        shutdown_err: Exception | None = None
        try:
            iso.shutdown_tracked()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            shutdown_err = exc
        finally:
            if has_srv_logger:
                srv_mod.LOGGER._log_path = orig_logger_path
            for key, prev in iso._orig_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev
            tmpdir.cleanup()
        if shutdown_err is not None:
            raise shutdown_err


class IsolatedEnvMixin:
    """Unittest mixin isolating state, logs, policy, AA cache, and WorkerRegistry shutdown."""

    def isolated_env_options(self) -> dict[str, Any]:
        """Override in subclasses to customize isolated_env() keyword arguments."""
        return {}

    def setUp(self) -> None:
        super().setUp()  # type: ignore[misc]
        self._iso_cm = isolated_env(**self.isolated_env_options())
        self.iso = self._iso_cm.__enter__()
        self.tmpdir = self.iso.tmpdir
        self.state_dir = self.iso.state_dir
        self.policy_path = self.iso.policy_file
        self.aa_cache_path = self.iso.aa_cache_file
        add_cleanup = getattr(self, "addCleanup", None)
        if callable(add_cleanup):
            add_cleanup(self._cleanup_isolated_env)

    def tearDown(self) -> None:
        try:
            self._cleanup_isolated_env()
        finally:
            super().tearDown()  # type: ignore[misc]

    def _cleanup_isolated_env(self) -> None:
        cm = getattr(self, "_iso_cm", None)
        if cm is not None:
            self._iso_cm = None
            cm.__exit__(None, None, None)

    def track_workers(self, target: Any) -> Any:
        """Track a WorkerRegistry, ToolHandlers, or MCPServer for shutdown on tearDown."""
        return self.iso.track_workers(target)

    def set_env(self, key: str, value: str | None) -> None:
        """Set or unset an env var for the duration of the test case."""
        self.iso.set_env(key, value)

    def write_policy(self, text: str, path: str | None = None) -> str:
        """Write TOML policy content with 0600 permissions to the isolated policy file."""
        return self.iso.write_policy(text, path)


__all__ = [
    "EXAMPLE_POLICY_PATH",
    "IsolatedEnv",
    "IsolatedEnvMixin",
    "REPO_ROOT",
    "isolated_env",
]

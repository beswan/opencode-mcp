# Changelog

All notable changes to `opencode-mcp` are documented in this file.

## [v0.7.1] - 2026-12-10

### Fixed
- **Cursor-Paginated Archived Session Merge (`opencode_sessions(action="list")`)**: Follow `cursor.next` across `/api/session` pages (with wall/page/cycle guards) and merge active sessions from `opencode session list` by `session_id` so active sessions beyond page 1 are never dropped when `include_archived=true`.
- **Safe Logger Directory Permissions**: `RotatingLogger` now applies `0o700` to the log parent directory only when creating a new directory or when targeting the default `~/.local/state/opencode-mcp` directory, preventing permission changes on pre-existing shared directories.
- **Strict String Argument Validation**: Reject non-string optional parameters (`provider`, `search`, `role`, `directory`, `group`, `worker_id`, `model`, etc.) cleanly with `code="invalid_args"` instead of raising `Internal error`.
- **Token Metric Redaction False Positives**: Preserve harmless metric keys like `token_count: 5`, `token_count=12345`, and `token_limit: 8192` in `worker_spool.redact_secrets` while keeping secret tokens and assignments redacted.
- **Test Hook & Defensive Hygiene**: Removed `OPENCODE_MCP_TEST_HANDOVER_SECONDS` from `server.py` production path (migrated `test_v2.py` to configure `rpc_handover_seconds` via policy), gated live policy file reads in `test_v70_policy.py` behind `OPENCODE_MCP_RUN_LIVE_TESTS=1`, and guarded CPython `_child_created` cleanup in `workers.py`.

## [v0.7.0] - 2026-12-09

### Added
- **Persistent Disk Caches & Cooldowns**: Added 60s TTL `0o600` atomic disk caches (`catalog_cache.json`, `usage_cache.json`) keyed by resolved binary path + `mtime_ns`/`size` in `server_adapters.py`, and persistent file-locked `RuntimeCooldownStore` (`cooldowns.json`).
- **Softmax Diversity Sampling**: Added `diversity_sampling_mode = "softmax"` (default) with `softmax_temperature = 50.0`, while preserving `"power"` mode (`score_exponent`) for backward compatibility.
- **Archived Session Listing**: Added `include_archived` (default `true`) to `opencode_sessions(action="list")`, querying `api GET /api/session` with directory filtering and newest-first sorting, falling back cleanly to `session list`.
- **Dedicated Wait Executor**: Added `MCPServer._wait_executor` (`MAX_WAIT_WORKERS = 16`) to isolate `opencode_workers(action="wait")` long-polls from `opencode_run` and control calls.
- **Externalized Env Overrides**: Added support for `OPENCODE_MCP_DEFAULT_MODELS`, `OPENCODE_MCP_PROVIDER_PRIORITY`, `OPENCODE_MCP_RESERVED_SESSION_PREFIX`, and `OPENCODE_MCP_AA_SLUGS_FILE`.
- **Repository Standardization**: Added `pyproject.toml`, `LICENSE` (MIT), `CHANGELOG.md`, `.github/workflows/ci.yml`, and modular submodules (`server_schemas.py`, `server_adapters.py`, plus policy/worker submodules).

### Changed
- **Incremental Spool Parsing**: Replaced full-file re-reads with byte-offset incremental spool parsing performed outside the registry lock, and reduced wait-loop wake latency.
- **Safer Worktree Cleanup**: Changed `delete_branch` default from `true` to `false` in schema and worker cleanup, protected `develop` and the base repository's checked-out branch, and blocked `send` after cleanup (`worktree_cleaned_up`).

## [v0.6.2] - 2026-12-09

### Security & Reliability
- **Direct Spool FDs & Cross-Process Survival**: Spawned workers with `0o600` direct stdout/stderr FDs (closed in parent `finally`), capped spool reads at `MAX_OUTPUT_BYTES`, added spool-based activity tracking, and unified `_finalize_exited_worker` across wait/reap/reconcile paths.
- **Protected Path Hardening**: Enforced `MANDATORY_PROTECTED_PATHS` union in policy parsing and fail-closed `realpath` checks on `work_dir`, `files` attachments (including symlinks), and `opencode_sessions`.
- **Redaction & Sanitization**: Expanded `redact_secrets` (Telegram bot tokens, JWT, AWS keys, `sk-`, `gh*`, `github_pat_`, `KEY=value`), wrapped all parsed spool fields, and passed `--sanitize` to `opencode session export`.
- **Input & Error Hardening**: Enforced `SAFE_ID_RE` / `validate_safe_session_id` on `opencode_sessions` (`delete` and `inspect`), strict boolean parsing via `_as_bool_strict`, structured `AASyncError` MCP responses, `0o700`/`0o600` log permissions in `RotatingLogger`, word-boundary HTTP status regexes in `classify_failure`, unknown-key policy warnings across all subsections, atomic `0o600` AA sync with `total_timeout_seconds`, and `inactivity_timeout_seconds` schema max `7200`.
- **Test Isolation**: Added `version.py` and `test_helpers.py` (`IsolatedEnvMixin` / `isolated_env`), guarded live tests behind `OPENCODE_MCP_RUN_LIVE_TESTS=1`, and verified full clean-`HOME` test isolation.

## [v0.6.1] - 2026-12-09

### Changed
- Removed hardcoded local user paths across `server.py`, `README.md`, and tests for public release.

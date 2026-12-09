"""MCP tool schemas and validation value sets for opencode-mcp v0.7.0."""

from __future__ import annotations

import os
import sys
from typing import Any

_APP_DIR = os.path.dirname(os.path.realpath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from policy import VALID_TIERS

VALID_AGENTS = ("build", "plan", "explore", "general")
VALID_ROLES = (
    "coding",
    "terminal",
    "research",
    "review",
    "planning",
    "writing",
    "fast",
    "multimodal",
    "reasoning",
    "creative",
)
VALID_STYLES = ("auto", "structured", "concise", "expressive", "critical", "factual", "creative")
VALID_EFFORTS = ("auto", "none", "low", "medium", "high", "xhigh", "max")

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "opencode_run",
        "title": "Run OpenCode Agent",
        "description": (
            "Delegate a coding, research, code-review, or planning task to the local OpenCode agent. "
            "Manager models can inspect active capabilities via `opencode_models` and pin a specific `model` at their discretion, "
            "or omit/`auto` for quota-neutral top-1 specialist routing (conditional score-proportional sampling engages only when "
            "output diversity is needed via `review`/`creative`, `critical`/`creative` style, brainstorm/debate/comparison prompts, or `diversify=true`). "
            "Supports 160s background handover and immediate `run_in_background=true`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Task description, coding instruction, or follow-up message for OpenCode.",
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Optional explicit model (`provider/model` or bare model name — recommended when the manager chooses from `opencode_models` scorecard), "
                        "`'auto'`, or role alias. When omitted/`'auto'`, selects deterministically by specialist capability unless diversity is needed. "
                        "Explicit PAYG models (`deepseek/*`) require user confirmation (`allow_payg=true`)."
                    ),
                },
                "agent": {
                    "type": "string",
                    "enum": list(VALID_AGENTS),
                    "default": "build",
                    "description": (
                        "`build` = full read/write/shell execution (default when `role` is omitted); "
                        "`plan` = read-only analysis & review; `explore` = fast read-only search; "
                        "`general` = multi-step research."
                    ),
                },
                "directory": {
                    "type": "string",
                    "description": "Working directory path for OpenCode (defaults to OPENCODE_MCP_DEFAULT_DIR or home directory).",
                },
                "session_id": {
                    "type": "string",
                    "description": "Existing OpenCode session ID (`ses_...`) to continue a multi-turn conversation.",
                },
                "fork": {
                    "type": "boolean",
                    "default": False,
                    "description": "Fork `session_id` before continuing (`--fork`). Requires `session_id`.",
                },
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of file paths to attach (`--file`).",
                },
                "title": {
                    "type": "string",
                    "description": "Optional title for a newly created session.",
                },
                "archived": {
                    "type": "boolean",
                    "default": True,
                    "description": "Create new sessions archived so automated runs do not clutter interactive session lists.",
                },
                "thinking": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include model reasoning/thinking blocks in output (`--thinking`).",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 7200,
                    "default": 1800,
                    "description": "Overall wall timeout in seconds (10..7200, default 1800). Long sync calls promote cleanly to background at 160s.",
                },
                "role": {
                    "type": "string",
                    "enum": list(VALID_ROLES),
                    "description": "Optional collaboration role for multi-criteria AA task & personality model routing and default agent selection.",
                },
                "style": {
                    "type": "string",
                    "enum": list(VALID_STYLES),
                    "description": "Optional communication/personality style preset (`structured`, `concise`, `expressive`, `critical`, `factual`, `creative`, or `auto`).",
                },
                "effort": {
                    "type": "string",
                    "enum": list(VALID_EFFORTS),
                    "description": "Reasoning effort normalized against model's supported variants (clamp-down only).",
                },
                "strict_variant": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, reject unsupported explicit `#variant` instead of clamping down.",
                },
                "run_in_background": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, spawn detached worker and return `worker_id` immediately for `opencode_workers`.",
                },
                "group": {
                    "type": "string",
                    "description": "Optional group label for parallel fan-out and batch `opencode_workers(action='wait')`.",
                },
                "worktree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Isolate Turn 1 in a dedicated git worktree (`--worktree`). Requires a git repository.",
                },
                "worktree_name": {
                    "type": "string",
                    "description": "Optional safe branch/worktree name (`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`). Implies `worktree=true`.",
                },
                "exclude_family": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exclude model lineages (e.g. `['qwen']`) to enforce cross-model verification.",
                },
                "exclude_models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional specific model keys or IDs to exclude from selection.",
                },
                "tier": {
                    "type": "string",
                    "enum": list(VALID_TIERS),
                    "default": "auto",
                    "description": "Coordinator weight-class override: `'heavy'` overrides multi-agent lightweight ratio to pick reasoning/heavy models; `'lightweight'` forces lightweight models; `'auto'` uses policy defaults.",
                },
                "provider": {
                    "type": "string",
                    "description": "Optional single subscription provider filter (e.g. `zai-coding-plan`, `alibaba-token-plan`, `opencode-go`).",
                },
                "exclude_providers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional provider IDs to exclude from model selection.",
                },
                "allow_shared_working_tree": {
                    "type": "boolean",
                    "default": False,
                    "description": "Explicitly allow parallel/grouped `build` workers in a Git repo without `worktree=true` (not recommended).",
                },
                "zdr_only": {
                    "type": "boolean",
                    "description": "If true, allow only Zero-Data-Retention models (fail-closed for unlisted models).",
                },
                "allow_payg": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true ONLY after explicit user confirmation to use Pay-As-You-Go models (`deepseek/*`).",
                },
                "auto_fallback": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, retry up to 2 alternative models on immediate 0-token failures (works for both sync and `run_in_background=true` workers).",
                },
                "untrusted_context": {
                    "type": "string",
                    "description": "External untrusted text wrapped with nonce escaping; enforces read-only agent (`plan`/`explore`).",
                },
                "on_rpc_timeout": {
                    "type": "string",
                    "enum": ["promote", "hard"],
                    "default": "promote",
                    "description": "`promote` hands long sync runs to background at 160s; `hard` kills on timeout.",
                },
                "inactivity_timeout_seconds": {
                    "type": "integer",
                    "minimum": 30,
                    "maximum": 7200,
                    "description": "Override true-hang inactivity termination threshold in seconds (30..7200, default 1200s from policy; clamped to policy `max_wall_timeout_seconds`).",
                },
                "inject_context": {
                    "type": "boolean",
                    "description": "Prepend concise `[Worker Context]` metadata header (auto-enabled when `role`/`run_in_background`/`group` is set).",
                },
                "diversify": {
                    "type": "boolean",
                    "description": "Optional override for multi-model output diversity: `true` enables score-proportional random sampling across top candidates; `false` forces top-1 deterministic specialist selection; omit to auto-trigger only on divergent/verification tasks.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "openWorldHint": True,
        },
    },
    {
        "name": "opencode_models",
        "title": "List OpenCode Models",
        "description": (
            "List available OpenCode models from configured subscriptions, optionally filtered by provider, "
            "search keyword, role, or ZDR requirement, with live billing/policy metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": "Optional provider prefix filter (e.g. `zai-coding-plan`, `alibaba-token-plan`, `opencode-go`, `deepseek`).",
                },
                "search": {
                    "type": "string",
                    "description": "Optional substring filter on `provider/model`.",
                },
                "refresh": {
                    "type": "boolean",
                    "default": False,
                    "description": "Bypass the 60s model cache and refresh from OpenCode.",
                },
                "details": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include billing mode, lineage, ZDR, AA task/personality scores, and night-discount details in text output.",
                },
                "role": {
                    "type": "string",
                    "enum": list(VALID_ROLES),
                    "description": "Preview best model selection for a given role.",
                },
                "style": {
                    "type": "string",
                    "enum": list(VALID_STYLES),
                    "description": "Preview best model selection for a given personality style preset.",
                },
                "refresh_benchmarks": {
                    "type": "boolean",
                    "default": False,
                    "description": "Fetch live task & personality benchmarks from artificialanalysis.ai into aa_benchmarks.json before listing.",
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "default": 1,
                    "description": "Preview multi-agent cohort model allocation across `count` parallel/group agents (enforces >=50% lightweight).",
                },
                "zdr_only": {
                    "type": "boolean",
                    "description": "Filter models to ZDR-certified only.",
                },
                "diversify": {
                    "type": "boolean",
                    "description": "Preview multi-agent selection with diversity explicitly enabled (`true`) or disabled (`false`).",
                },
                "include_disabled": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include policy-disabled or denied superseded models in listing (default false keeps only active roster).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "opencode_sessions",
        "title": "Manage OpenCode Sessions",
        "description": (
            "List recent OpenCode sessions in a directory, inspect a session's metadata and recent "
            "messages, or delete a finished temporary session."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "inspect", "delete"],
                    "description": "Operation to perform: `list`, `inspect`, or `delete`.",
                },
                "session_id": {
                    "type": "string",
                    "description": "Target OpenCode session ID (required for `inspect` and `delete`).",
                },
                "directory": {
                    "type": "string",
                    "description": "Working directory context (defaults to OPENCODE_MCP_DEFAULT_DIR or home directory).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 20,
                    "description": "Maximum number of sessions (for `list`) or trailing messages (for `inspect`).",
                },
                "include_archived": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include archived sessions when `action='list'` (queries `api GET /api/session` with fallback to `session list`).",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "opencode_health",
        "title": "Check OpenCode Health",
        "description": (
            "Check local OpenCode CLI version, background service status, authenticated providers, "
            "model counts per provider, policy config status, OpenCode Go quota, and active workers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "opencode_workers",
        "title": "Manage Async OpenCode Workers",
        "description": (
            "Inspect, wait on, send follow-up turns to, inspect git diffs, clean up worktrees, or terminate "
            "background/promoted OpenCode workers (mirrors Antigravity's `manage_subagents` + `send_message`). "
            "`wait_seconds` is capped at 120s so long-running jobs can be polled safely without hitting the 180s MCP RPC timeout."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "wait", "list", "send", "interrupt", "kill", "diff", "cleanup"],
                    "description": "Operation: `status`, `wait`, `list`, `send` (queued FIFO follow-up), `interrupt`, `kill`, `diff` (inspect git stat/patch), or `cleanup` (remove finished worktree/branch).",
                },
                "worker_id": {
                    "type": "string",
                    "description": "Target worker ID (`wrk_...`). Required for `send`, `interrupt`, `kill`, `diff`, `cleanup`, and single-worker `status`/`wait`.",
                },
                "worker_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Multiple worker IDs to wait on together.",
                },
                "group": {
                    "type": "string",
                    "description": "Filter/wait on all workers in a group tag.",
                },
                "wait_mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "default": "all",
                    "description": "Wait for `all` target workers or return as soon as `any` finishes.",
                },
                "wait_seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 120,
                    "default": 90,
                    "description": "Long-poll wait bound in seconds (clamped <= 120 to stay safely below 180s RPC limit).",
                },
                "prompt": {
                    "type": "string",
                    "description": "Follow-up prompt for `action='send'`.",
                },
                "blind": {
                    "type": "boolean",
                    "default": False,
                    "description": "Display-only anonymization: omits model/session IDs from `status`/`wait`/`list` outputs for blind evaluation.",
                },
                "compact": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return concise summaries without full worker output text for `status`/`wait`/`list` (saves coordinator context).",
                },
                "only_completed": {
                    "type": "boolean",
                    "default": False,
                    "description": "For `action='wait'`, return only workers in terminal states alongside total/pending counts.",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 500,
                    "maximum": 60000,
                    "default": 12000,
                    "description": "Maximum patch characters returned by `action='diff'`.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Force removal of dirty worktree or unmerged branch in `action='cleanup'`.",
                },
                "delete_branch": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also delete the worktree branch in `action='cleanup'` (defaults to false; keeps HEAD/main/master/develop/base branch).",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "openWorldHint": True,
        },
    },
]

__all__ = [
    "TOOLS_SCHEMA",
    "VALID_AGENTS",
    "VALID_EFFORTS",
    "VALID_ROLES",
    "VALID_STYLES",
    "VALID_TIERS",
]

"""Git worktree resolution, diff summary, and protected cleanup safeguards."""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any

from worker_spool import WorkerExecutionError, redact_secrets

WORKTREE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
PROTECTED_BRANCHES: frozenset[str] = frozenset({"HEAD", "main", "master", "develop"})


def run_git(args: list[str], cwd: str, timeout: int = 5) -> subprocess.CompletedProcess[str] | None:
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
    res = run_git(["rev-parse", "--is-inside-work-tree"], work_dir, timeout=4)
    return bool(res is not None and res.returncode == 0 and res.stdout.strip() == "true")


def with_worktree_cli_args(
    cli_args: list[str], worktree: bool, worktree_name: str | None
) -> list[str]:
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


def git_rev_parse_head(work_dir: str) -> str:
    res = run_git(["rev-parse", "--verify", "HEAD"], work_dir, timeout=3)
    if res is not None and res.returncode == 0:
        return res.stdout.strip()
    return ""


def git_current_branch(work_dir: str) -> str:
    res = run_git(["rev-parse", "--abbrev-ref", "HEAD"], work_dir, timeout=3)
    if res is not None and res.returncode == 0:
        return res.stdout.strip()
    return ""


def resolve_worktree_via_git(base_dir: str, worktree_name: str) -> str:
    if not worktree_name:
        return ""
    res = run_git(["worktree", "list", "--porcelain"], base_dir, timeout=4)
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


def compute_git_summary(wt_dir: str, base_commit: str) -> dict[str, Any] | None:
    if not wt_dir or not os.path.isdir(wt_dir) or not is_git_repo(wt_dir):
        return None
    branch = git_current_branch(wt_dir)
    head_commit = git_rev_parse_head(wt_dir)
    ahead_commits = 0
    if base_commit:
        ahead_res = run_git(["rev-list", "--count", f"{base_commit}..HEAD"], wt_dir, timeout=4)
        if ahead_res is not None and ahead_res.returncode == 0:
            try:
                ahead_commits = int(ahead_res.stdout.strip() or "0")
            except ValueError:
                ahead_commits = 0

    status_res = run_git(["status", "--porcelain"], wt_dir, timeout=4)
    status_lines = [
        ln for ln in (status_res.stdout if status_res else "").splitlines() if ln.strip()
    ]
    dirty = len(status_lines) > 0
    untracked_count = sum(1 for ln in status_lines if ln.startswith("??"))

    diff_ref = base_commit if base_commit else ("HEAD" if head_commit else "")
    numstat_args = ["diff", "--numstat", diff_ref] if diff_ref else ["diff", "--numstat"]
    ns_res = run_git(numstat_args, wt_dir, timeout=5)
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


def compute_worker_diff(
    wid: str,
    state: str,
    model: str,
    target_dir: str,
    base_commit: str,
    fallback_branch: str,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Compute bounded git stat, commits, untracked files, and patch for a worker."""
    clamped_max = max(500, min(60000, int(max_chars)))
    if not target_dir or not os.path.isdir(target_dir) or not is_git_repo(target_dir):
        raise WorkerExecutionError(
            f"Worker '{wid}' directory '{target_dir}' is not an accessible git repository.",
            {"code": "not_git_repo", "worker_id": wid, "directory": target_dir},
        )

    head_commit = git_rev_parse_head(target_dir)
    diff_ref = base_commit if base_commit else ("HEAD" if head_commit else "")

    summary = compute_git_summary(target_dir, base_commit)
    stat_proc = run_git(
        ["diff", "--stat", diff_ref] if diff_ref else ["diff", "--stat"], target_dir, timeout=5
    )
    patch_proc = run_git(["diff", diff_ref] if diff_ref else ["diff"], target_dir, timeout=8)

    commits: list[str] = []
    if base_commit:
        log_proc = run_git(
            ["log", "--oneline", f"{base_commit}..HEAD", "-n", "30"], target_dir, timeout=5
        )
        if log_proc is not None and log_proc.returncode == 0:
            commits = [redact_secrets(ln) for ln in log_proc.stdout.splitlines() if ln.strip()]

    untracked_proc = run_git(["ls-files", "--others", "--exclude-standard"], target_dir, timeout=5)
    untracked_all = [
        redact_secrets(ln)
        for ln in (
            untracked_proc.stdout if untracked_proc and untracked_proc.returncode == 0 else ""
        ).splitlines()
        if ln.strip()
    ]

    raw_patch = redact_secrets(patch_proc.stdout if patch_proc and patch_proc.returncode == 0 else "")
    patch_truncated = len(raw_patch) > clamped_max
    patch = raw_patch[:clamped_max] if patch_truncated else raw_patch
    wt_branch = (summary or {}).get("branch") or fallback_branch or ""

    return {
        "worker_id": wid,
        "state": state,
        "model": model,
        "directory": target_dir,
        "base_commit": base_commit,
        "worktree_branch": wt_branch,
        "git_summary": summary,
        "stat": redact_secrets(
            (stat_proc.stdout if stat_proc and stat_proc.returncode == 0 else "").strip()
        ),
        "commits": commits,
        "untracked_files": untracked_all[:100],
        "untracked_truncated": len(untracked_all) > 100,
        "patch": patch,
        "patch_truncated": patch_truncated,
        "patch_total_chars": len(raw_patch),
    }


def cleanup_worktree(
    wid: str,
    base_dir: str,
    wt_dir: str,
    wt_branch: str,
    *,
    force: bool = False,
    delete_branch: bool = False,
) -> dict[str, Any]:
    """Remove an isolated git worktree while protecting main/master/develop/base branches."""
    if os.path.realpath(wt_dir) == os.path.realpath(base_dir):
        raise WorkerExecutionError(
            f"Refusing to clean up base repository directory '{base_dir}' for worker '{wid}'.",
            {"code": "invalid_worktree", "worker_id": wid, "directory": wt_dir},
        )

    removed_worktree = False
    if os.path.isdir(wt_dir):
        if not force:
            st_res = run_git(["status", "--porcelain"], wt_dir, timeout=4)
            if st_res is not None and st_res.returncode == 0 and st_res.stdout.strip():
                raise WorkerExecutionError(
                    f"Worktree '{wt_dir}' has uncommitted changes. Merge/commit first or pass `force=true`.",
                    {"code": "worktree_dirty", "worker_id": wid, "worktree_directory": wt_dir},
                )
        rm_args = ["worktree", "remove"]
        if force:
            rm_args.append("--force")
        rm_args.append(wt_dir)
        rm_res = run_git(rm_args, base_dir, timeout=10)
        if rm_res is None or rm_res.returncode != 0:
            detail = (rm_res.stderr if rm_res else "git unavailable").strip()
            raise WorkerExecutionError(
                f"Failed to remove worktree '{wt_dir}': {detail}",
                {"code": "worktree_remove_failed", "worker_id": wid, "worktree_directory": wt_dir},
            )
        removed_worktree = True
    else:
        run_git(["worktree", "prune"], base_dir, timeout=5)

    branch_deleted = False
    branch_warning = ""
    if delete_branch and wt_branch:
        protected = set(PROTECTED_BRANCHES)
        base_branch = git_current_branch(base_dir)
        if base_branch:
            protected.add(base_branch)
        if wt_branch in protected:
            branch_warning = f"Refused to delete protected branch '{wt_branch}'."
        else:
            chk_ref = run_git(
                ["show-ref", "--verify", "--quiet", f"refs/heads/{wt_branch}"],
                base_dir,
                timeout=4,
            )
            if chk_ref is not None and chk_ref.returncode == 0:
                br_res = run_git(["branch", "-D" if force else "-d", wt_branch], base_dir, timeout=5)
                if br_res is not None and br_res.returncode == 0:
                    branch_deleted = True
                else:
                    msg = (br_res.stderr if br_res else "").strip()
                    branch_warning = (
                        f"Branch '{wt_branch}' kept ({msg or 'unmerged; pass force=true to delete'})."
                    )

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

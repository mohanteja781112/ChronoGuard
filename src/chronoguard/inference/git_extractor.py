"""Extract the 14 Kamei process metrics, commit message, and code diff from any real Git repo."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

FIX_KEYWORD_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|bugs|defect|defects|patch|patched|error|errors|issue|crash|npe|hotfix|revert)\b",
    re.IGNORECASE,
)


def _run_git(repo_path: Path, args: Sequence[str], check: bool = True) -> str:
    """Execute a git command inside `repo_path` and return UTF-8 stdout."""
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )
    return proc.stdout


def _subsystem_of(file_path: str) -> str:
    parts = [p for p in file_path.replace("\\", "/").split("/") if p]
    if len(parts) <= 1:
        return "root"
    if parts[0] in ("src", "lib", "app", "packages", "modules") and len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _directory_of(file_path: str) -> str:
    norm = file_path.replace("\\", "/")
    if "/" not in norm:
        return "."
    return norm.rsplit("/", 1)[0]


def _shannon_entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return float(ent)


def _format_unified_diff(raw_diff: str, max_lines: int = 200) -> str:
    """Extract clean '+ added' and '- removed' code lines matching JIT-Fine's diff representation."""
    lines: list[str] = []
    for raw_line in raw_diff.splitlines():
        if raw_line.startswith(("+++", "---", "@@", "diff --git", "index ")):
            continue
        if raw_line.startswith("+"):
            body = raw_line[1:].strip()
            if body:
                lines.append(f"+ {body}")
        elif raw_line.startswith("-"):
            body = raw_line[1:].strip()
            if body:
                lines.append(f"- {body}")
        if len(lines) >= max_lines:
            break
    return "\n".join(lines)


def extract_commit_from_git(
    repo_path: str | Path,
    commit_ref: str = "HEAD",
    project_name: str | None = None,
) -> dict[str, Any]:
    """Extract a single real Git commit with all 14 Kamei metrics, message, and code diff."""
    repo = Path(repo_path).expanduser().resolve()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Not a Git repository (missing .git): {repo}")

    meta_raw = _run_git(
        repo,
        ["show", "-s", "--format=%H%n%P%n%an%n%ae%n%ct%n%B", commit_ref],
    )
    meta_lines = meta_raw.splitlines()
    commit_id = meta_lines[0].strip()
    parents = meta_lines[1].strip().split() if len(meta_lines) > 1 else []
    parent_ref = parents[0] if parents else None
    author_name = meta_lines[2].strip() if len(meta_lines) > 2 else "unknown"
    author_email = meta_lines[3].strip() if len(meta_lines) > 3 else ""
    commit_ts = int(meta_lines[4].strip()) if len(meta_lines) > 4 else 0
    commit_message = "\n".join(meta_lines[5:]).strip() if len(meta_lines) > 5 else ""

    # Per-file additions & deletions
    numstat_raw = _run_git(repo, ["show", "--numstat", "--format=", commit_id])
    file_churns: list[tuple[str, int, int]] = []
    for line in numstat_raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add_s, del_s, fpath = parts[0], parts[1], parts[2]
        # Skip binary files ('-' in numstat)
        if add_s == "-" or del_s == "-":
            continue
        file_churns.append((fpath.strip(), int(add_s), int(del_s)))

    files = [f for f, _, _ in file_churns]
    la = int(sum(a for _, a, _ in file_churns))
    ld = int(sum(d for _, _, d in file_churns))
    nf = int(len(files))
    dirs = {_directory_of(f) for f in files}
    subsystems = {_subsystem_of(f) for f in files}
    nd = int(len(dirs))
    ns = int(len(subsystems))
    entropy = _shannon_entropy([a + d for _, a, d in file_churns])
    fix = 1 if FIX_KEYWORD_RE.search(commit_message) else 0

    # Code diff text
    raw_diff = _run_git(repo, ["show", "--format=", "--unified=0", commit_id])
    code_diff = _format_unified_diff(raw_diff)

    # Prior-history metrics (lt, ndev, age, nuc, exp, rexp, sexp) computed strictly BEFORE commit_id
    lt = 0.0
    ndev = 0
    nuc = 0
    age = 0.0
    exp = 0.0
    rexp = 0.0
    sexp = 0.0

    if parent_ref is not None:
        # lt: total lines of code in modified files right before this commit
        for fpath in files[:40]:
            proc = subprocess.run(
                ["git", "-C", str(repo), "show", f"{parent_ref}:{fpath}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                lt += float(proc.stdout.count("\n") + (0 if proc.stdout.endswith("\n") else 1))

        # ndev, nuc, age on touched files strictly before commit_id
        if files:
            prior_authors: set[str] = set()
            prior_commits: set[str] = set()
            file_ages_days: list[float] = []
            for fpath in files[:40]:
                hist_raw = _run_git(
                    repo,
                    ["log", parent_ref, "--format=%H|%ae|%ct", "-n", "200", "--", fpath],
                    check=False,
                )
                hist_lines = [ln for ln in hist_raw.splitlines() if "|" in ln]
                if hist_lines:
                    first_ts = int(hist_lines[0].split("|")[2])
                    file_ages_days.append(max(0.0, (commit_ts - first_ts) / 86400.0))
                    for ln in hist_lines:
                        h_sha, h_email, _ = ln.split("|", 2)
                        prior_commits.add(h_sha)
                        prior_authors.add(h_email.lower())
            ndev = int(len(prior_authors))
            nuc = int(len(prior_commits))
            age = float(sum(file_ages_days) / len(file_ages_days)) if file_ages_days else 0.0

        # Author experience metrics (exp, rexp, sexp) strictly before commit_id
        author_query = author_email or author_name
        if author_query:
            auth_raw = _run_git(
                repo,
                ["log", parent_ref, f"--author={author_query}", "--format=COMMIT|%ct", "--name-only", "-n", "500"],
                check=False,
            )
            cur_ts: int | None = None
            cur_subsystems: set[str] = set()

            def _flush_author_commit(cts: int | None, csubs: set[str]) -> None:
                nonlocal exp, rexp, sexp
                if cts is None:
                    return
                exp += 1.0
                years_ago = max(0.0, (commit_ts - cts) / (365.25 * 86400.0))
                rexp += 1.0 / (years_ago + 1.0)
                if subsystems and not subsystems.isdisjoint(csubs):
                    sexp += 1.0

            for ln in auth_raw.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                if ln_s.startswith("COMMIT|"):
                    _flush_author_commit(cur_ts, cur_subsystems)
                    cur_ts = int(ln_s.split("|", 1)[1])
                    cur_subsystems = set()
                else:
                    cur_subsystems.add(_subsystem_of(ln_s))
            _flush_author_commit(cur_ts, cur_subsystems)

    effort_loc = float(max(1, la + ld))
    return {
        "commit_id": commit_id,
        "project": project_name or repo.name,
        "author_name": author_name,
        "timestamp": pd.Timestamp(commit_ts, unit="s", tz="UTC"),
        "timestamp_unix": float(commit_ts),
        "commit_message": commit_message,
        "code_diff": code_diff,
        "files_modified": ", ".join(files[:10]),
        "ns": float(ns),
        "nd": float(nd),
        "nf": float(nf),
        "entropy": round(float(entropy), 4),
        "la": float(la),
        "ld": float(ld),
        "lt": float(lt),
        "fix": int(fix),
        "ndev": float(ndev),
        "age": round(float(age), 4),
        "nuc": float(nuc),
        "exp": float(exp),
        "rexp": round(float(rexp), 4),
        "sexp": float(sexp),
        "effort_loc": effort_loc,
    }


def extract_recent_commits(
    repo_path: str | Path,
    n_commits: int = 20,
    ref: str = "HEAD",
    project_name: str | None = None,
    skip_merges: bool = True,
) -> pd.DataFrame:
    """Extract the most recent `n_commits` non-merge commits from a local Git repository."""
    repo = Path(repo_path).expanduser().resolve()
    args = ["rev-list", f"-n{int(n_commits)}"]
    if skip_merges:
        args.append("--no-merges")
    args.append(ref)
    shas = [s.strip() for s in _run_git(repo, args).splitlines() if s.strip()]
    records = [extract_commit_from_git(repo, sha, project_name=project_name) for sha in shas]
    return pd.DataFrame(records)


def build_manual_commit_record(
    commit_message: str,
    code_diff: str,
    commit_id: str = "manual_commit_01",
    project: str = "custom",
    nf: int = 1,
    nd: int = 1,
    ns: int = 1,
    la: int | None = None,
    ld: int | None = None,
    lt: float = 200.0,
    ndev: int = 2,
    age: float = 7.0,
    nuc: int = 5,
    exp: float = 25.0,
    rexp: float = 10.0,
    sexp: float = 8.0,
    entropy: float | None = None,
) -> pd.DataFrame:
    """Create a ready-to-score 1-row DataFrame from a pasted commit message and code diff."""
    diff_lines = [ln.strip() for ln in code_diff.splitlines() if ln.strip()]
    inferred_la = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    inferred_ld = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))

    la_val = float(inferred_la if la is None else la)
    ld_val = float(inferred_ld if ld is None else ld)
    if la_val == 0 and ld_val == 0:
        la_val = float(max(1, len(diff_lines)))

    ent_val = float(math.log2(nf)) * 0.75 if (entropy is None and nf > 1) else float(entropy or 0.0)
    fix_flag = 1 if FIX_KEYWORD_RE.search(commit_message) else 0

    return pd.DataFrame(
        [
            {
                "commit_id": commit_id,
                "project": project,
                "timestamp": pd.Timestamp.now(tz="UTC"),
                "timestamp_unix": float(pd.Timestamp.now(tz="UTC").timestamp()),
                "commit_message": commit_message.strip(),
                "code_diff": code_diff.strip(),
                "ns": float(ns),
                "nd": float(nd),
                "nf": float(nf),
                "entropy": round(ent_val, 4),
                "la": la_val,
                "ld": ld_val,
                "lt": float(lt),
                "fix": int(fix_flag),
                "ndev": float(ndev),
                "age": float(age),
                "nuc": float(nuc),
                "exp": float(exp),
                "rexp": float(rexp),
                "sexp": float(sexp),
                "effort_loc": float(max(1.0, la_val + ld_val)),
            }
        ]
    )

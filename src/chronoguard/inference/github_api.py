"""GitHub REST API Pull Request fetcher and plain-English developer report formatter."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd
import requests

from chronoguard.inference.git_extractor import FIX_KEYWORD_RE, _directory_of, _format_unified_diff, _shannon_entropy, _subsystem_of

GITHUB_API_BASE = "https://api.github.com"


def parse_github_url(url_or_slug: str) -> tuple[str, str, int | None]:
    """Parse a GitHub repo slug, repo URL, or PR URL into `(owner, repo, pr_number_or_None)`.

    Examples:
        - 'apache/commons-lang' -> ('apache', 'commons-lang', None)
        - 'https://github.com/apache/commons-lang' -> ('apache', 'commons-lang', None)
        - 'https://github.com/apache/commons-lang/pull/1886' -> ('apache', 'commons-lang', 1886)
    """
    text = url_or_slug.strip().rstrip("/")
    pr_match = re.search(r"github\.com/([^/\s]+)/([^/\s]+)/pull/(\d+)", text, re.IGNORECASE)
    if pr_match:
        owner, repo, pr_num = pr_match.group(1), pr_match.group(2), int(pr_match.group(3))
        return owner, repo.removesuffix(".git"), pr_num

    repo_match = re.search(r"github\.com/([^/\s]+)/([^/\s]+)", text, re.IGNORECASE)
    if repo_match:
        owner, repo = repo_match.group(1), repo_match.group(2)
        return owner, repo.removesuffix(".git"), None

    slug_match = re.fullmatch(r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", text)
    if slug_match:
        return slug_match.group(1), slug_match.group(2).removesuffix(".git"), None

    raise ValueError(
        f"Could not parse GitHub repository or PR URL: '{url_or_slug}'. "
        "Use 'owner/repo', 'https://github.com/owner/repo', or 'https://github.com/owner/repo/pull/123'."
    )


def _github_headers(token: str | None = None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ChronoGuard-PR-Analyzer",
    }
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _pr_payload_to_record(
    owner: str,
    repo: str,
    pr_data: dict[str, Any],
    files_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert GitHub PR JSON + file patches into a ChronoGuard-compatible commit record."""
    pr_number = int(pr_data["number"])
    title = str(pr_data.get("title") or "").strip()
    body = str(pr_data.get("body") or "").strip()
    message = f"{title}\n\n{body[:400]}".strip() if body else title

    file_names: list[str] = []
    churns: list[int] = []
    patch_chunks: list[str] = []
    la = 0
    ld = 0
    for fentry in files_data:
        fname = str(fentry.get("filename", ""))
        adds = int(fentry.get("additions", 0))
        dels = int(fentry.get("deletions", 0))
        file_names.append(fname)
        churns.append(adds + dels)
        la += adds
        ld += dels
        patch = fentry.get("patch")
        if patch:
            patch_chunks.append(patch)

    nf = max(len(file_names), int(pr_data.get("changed_files", 0)))
    if la == 0 and ld == 0:
        la = int(pr_data.get("additions", 0))
        ld = int(pr_data.get("deletions", 0))

    dirs = {_directory_of(f) for f in file_names} if file_names else {"."}
    subsystems = {_subsystem_of(f) for f in file_names} if file_names else {"root"}
    nd = max(len(dirs), 1)
    ns = max(len(subsystems), 1)
    entropy = _shannon_entropy(churns) if len(churns) > 1 else 0.0
    fix = 1 if FIX_KEYWORD_RE.search(message) else 0
    code_diff = _format_unified_diff("\n".join(patch_chunks), max_lines=200)

    # Estimate baseline author/file history signals from PR metadata when full clone isn't present
    author_assoc = str(pr_data.get("author_association", "NONE")).upper()
    if author_assoc in ("OWNER", "MEMBER", "COLLABORATOR"):
        exp, rexp, sexp = 120.0, 35.0, 40.0
    elif author_assoc == "CONTRIBUTOR":
        exp, rexp, sexp = 20.0, 8.0, 5.0
    else:
        exp, rexp, sexp = 2.0, 1.0, 0.0

    # Approximate pre-change file size from touched file count & churn
    est_lt = float(max(100, nf * 250 + la + ld))
    created_at = pd.to_datetime(pr_data.get("updated_at") or pr_data.get("created_at"), utc=True, errors="coerce")
    if pd.isna(created_at):
        created_at = pd.Timestamp.now(tz="UTC")

    return {
        "commit_id": f"PR#{pr_number}",
        "pr_number": pr_number,
        "pr_url": str(pr_data.get("html_url", f"https://github.com/{owner}/{repo}/pull/{pr_number}")),
        "pr_title": title,
        "project": f"{owner}/{repo}",
        "author_name": str((pr_data.get("user") or {}).get("login", "unknown")),
        "author_association": author_assoc,
        "timestamp": created_at,
        "timestamp_unix": float(created_at.timestamp()),
        "commit_message": message,
        "code_diff": code_diff,
        "files_modified": ", ".join(file_names[:8]),
        "ns": float(ns),
        "nd": float(nd),
        "nf": float(max(nf, 1)),
        "entropy": round(float(entropy), 4),
        "la": float(la),
        "ld": float(ld),
        "lt": est_lt,
        "fix": int(fix),
        "ndev": 4.0,
        "age": 10.0,
        "nuc": 12.0,
        "exp": exp,
        "rexp": rexp,
        "sexp": sexp,
        "effort_loc": float(max(1, la + ld)),
    }


def fetch_single_pull_request(
    owner: str,
    repo: str,
    pr_number: int,
    token: str | None = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch a single GitHub Pull Request and its file diffs via GitHub REST API."""
    headers = _github_headers(token)
    pr_resp = requests.get(f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}", headers=headers, timeout=timeout)
    pr_resp.raise_for_status()
    pr_data = pr_resp.json()

    files_resp = requests.get(
        f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/files",
        headers=headers,
        params={"per_page": 50},
        timeout=timeout,
    )
    files_resp.raise_for_status()
    files_data = files_resp.json()
    return pd.DataFrame([_pr_payload_to_record(owner, repo, pr_data, files_data)])


def fetch_open_pull_requests(
    owner: str,
    repo: str,
    limit: int = 10,
    token: str | None = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch up to `limit` live OPEN Pull Requests from a GitHub repository."""
    headers = _github_headers(token)
    resp = requests.get(
        f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls",
        headers=headers,
        params={"state": "open", "sort": "updated", "direction": "desc", "per_page": min(int(limit), 25)},
        timeout=timeout,
    )
    resp.raise_for_status()
    pr_list = resp.json()
    if not pr_list:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for pr_summary in pr_list[: int(limit)]:
        pr_num = int(pr_summary["number"])
        files_resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/pulls/{pr_num}/files",
            headers=headers,
            params={"per_page": 40},
            timeout=timeout,
        )
        files_data = files_resp.json() if files_resp.ok else []
        records.append(_pr_payload_to_record(owner, repo, pr_summary, files_data))
    return pd.DataFrame(records)


def format_plain_english_card(row: dict[str, Any] | pd.Series) -> str:
    """Render a jargon-free, developer-friendly Markdown review recommendation for a commit or PR."""
    tier = str(row.get("risk_tier", "LOW")).upper()
    p_pct = float(row.get("p_cal", 0.0)) * 100.0
    unc_pct = float(row.get("epistemic_std", 0.0)) * 100.0
    effort = int(row.get("effort_loc", 1))
    rank = int(row.get("review_rank", 1))
    commit_id = str(row.get("commit_id", ""))
    msg = str(row.get("commit_message", "")).splitlines()[0][:100]
    drivers = str(row.get("top_risk_drivers", "baseline profile"))
    conf = str(row.get("confidence", "High Agreement"))

    if tier == "HIGH":
        badge = "🔴 **HIGH RISK — Inspect Immediately**"
        action = "Assign a thorough senior code review and run full regression/edge-case tests before merging."
    elif tier == "MEDIUM":
        badge = "🟡 **MEDIUM RISK — Inspect Carefully**"
        action = "Prioritize for standard peer review and verify unit tests cover the modified paths."
    else:
        badge = "🟢 **LOW RISK — Safe for Quick Review**"
        action = "Fast-track eligible; quick skim is sufficient unless touching security-critical logic."

    return (
        f"### ChronoGuard Automated Review Report (`{commit_id}`)\n\n"
        f"{badge}\n\n"
        f"| Signal | Value |\n"
        f"|---|---|\n"
        f"| **Estimated Bug Risk** | **{p_pct:.1f}%** *(model disagreement: ±{unc_pct:.1f}%)* |\n"
        f"| **AI Confidence** | {conf} |\n"
        f"| **Review Effort** | ~{effort:,} changed lines (LOC) |\n"
        f"| **Review Queue Rank** | #{rank} |\n"
        f"| **Commit / PR** | `{msg}` |\n"
        f"| **Top Risk Drivers** | {drivers} |\n\n"
        f"**Recommended Action:** {action}\n"
    )

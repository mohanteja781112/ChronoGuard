"""Live inference, real-Git & GitHub PR feature extraction, and verification utilities."""

from .git_extractor import (
    build_manual_commit_record,
    extract_commit_from_git,
    extract_recent_commits,
)
from .github_api import (
    fetch_open_pull_requests,
    fetch_single_pull_request,
    format_plain_english_card,
    parse_github_url,
)
from .predictor import (
    ChronoGuardPredictor,
    compute_verification_report,
)

__all__ = [
    "ChronoGuardPredictor",
    "build_manual_commit_record",
    "compute_verification_report",
    "extract_commit_from_git",
    "extract_recent_commits",
    "fetch_open_pull_requests",
    "fetch_single_pull_request",
    "format_plain_english_card",
    "parse_github_url",
]

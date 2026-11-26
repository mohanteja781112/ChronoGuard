"""CI/CD CLI script to score the current PR/commit automatically in GitHub Actions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chronoguard.inference import (
    ChronoGuardPredictor,
    extract_commit_from_git,
    format_plain_english_card,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a Git commit/PR with ChronoGuard for CI/CD.")
    parser.add_argument("--repo", default=".", help="Path to checked-out Git repository.")
    parser.add_argument("--ref", default="HEAD", help="Git commit SHA or ref to analyze.")
    parser.add_argument(
        "--model",
        default="results/models/chronoguard_prod.joblib",
        help="Path to saved ChronoGuardPredictor joblib bundle.",
    )
    parser.add_argument("--high-threshold", type=float, default=0.35, help="High-risk probability threshold.")
    parser.add_argument("--medium-threshold", type=float, default=0.15, help="Medium-risk probability threshold.")
    parser.add_argument("--markdown-out", default="chronoguard_comment.md", help="Output Markdown file for PR comment.")
    parser.add_argument("--json-out", default="chronoguard_result.json", help="Output JSON file for CI gates.")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"ChronoGuard model bundle not found at {model_path}. "
            "Export chronoguard_prod.joblib from Notebook 6 first."
        )

    predictor = ChronoGuardPredictor.load(model_path)
    record = extract_commit_from_git(args.repo, commit_ref=args.ref)
    scored_df = predictor.predict_commits(
        pd.DataFrame([record]),
        high_risk_threshold=args.high_threshold,
        medium_risk_threshold=args.medium_threshold,
    )
    row = scored_df.iloc[0]
    md_report = format_plain_english_card(row)

    Path(args.markdown_out).write_text(md_report, encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(row.to_dict(), indent=2, default=str), encoding="utf-8")
    print(md_report)


if __name__ == "__main__":
    main()

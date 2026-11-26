"""Unit tests for live real-Git feature extraction, production predictor, and verification metrics."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.inference.git_extractor import (
    build_manual_commit_record,
    extract_commit_from_git,
    extract_recent_commits,
)
from chronoguard.inference.github_api import (
    _pr_payload_to_record,
    format_plain_english_card,
    parse_github_url,
)
from chronoguard.inference.predictor import ChronoGuardPredictor, compute_verification_report
from chronoguard.models.chronoguard import ChronoGuardConfig


def _git(repo: Path, args: list[str], env_extra: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env)


def _create_real_temp_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, ["init"])
    _git(repo_dir, ["config", "user.name", "Alice Dev"])
    _git(repo_dir, ["config", "user.email", "alice@example.com"])

    # Commit 1: Initial files in 2 subsystems
    (repo_dir / "src" / "core").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "net").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "core" / "Engine.java").write_text("class Engine {\n  int run() { return 1; }\n}\n", encoding="utf-8")
    (repo_dir / "src" / "net" / "Client.java").write_text("class Client {\n  void send() {}\n}\n", encoding="utf-8")
    _git(repo_dir, ["add", "."])
    _git(
        repo_dir,
        ["commit", "-m", "Initial engine and client modules"],
        env_extra={"GIT_AUTHOR_DATE": "2024-01-01T10:00:00Z", "GIT_COMMITTER_DATE": "2024-01-01T10:00:00Z"},
    )

    # Commit 2: Second author Bob modifies Engine.java
    (repo_dir / "src" / "core" / "Engine.java").write_text(
        "class Engine {\n  int run() {\n    int x = 2;\n    return x;\n  }\n}\n",
        encoding="utf-8",
    )
    _git(repo_dir, ["add", "."])
    _git(
        repo_dir,
        ["commit", "-m", "Add local variable to Engine.run"],
        env_extra={
            "GIT_AUTHOR_NAME": "Bob Reviewer",
            "GIT_AUTHOR_EMAIL": "bob@example.com",
            "GIT_COMMITTER_NAME": "Bob Reviewer",
            "GIT_COMMITTER_EMAIL": "bob@example.com",
            "GIT_AUTHOR_DATE": "2024-01-11T10:00:00Z",
            "GIT_COMMITTER_DATE": "2024-01-11T10:00:00Z",
        },
    )

    # Commit 3: Alice fixes a bug across BOTH subsystems (Engine.java + Client.java)
    (repo_dir / "src" / "core" / "Engine.java").write_text(
        "class Engine {\n  int run() {\n    int x = 42;\n    if (x < 0) throw new RuntimeException();\n    return x;\n  }\n}\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "net" / "Client.java").write_text(
        "class Client {\n  void send() {\n    System.out.println(\"ok\");\n  }\n}\n",
        encoding="utf-8",
    )
    _git(repo_dir, ["add", "."])
    _git(
        repo_dir,
        ["commit", "-m", "Fix null crash in Engine and Client send path"],
        env_extra={"GIT_AUTHOR_DATE": "2024-01-21T10:00:00Z", "GIT_COMMITTER_DATE": "2024-01-21T10:00:00Z"},
    )
    return repo_dir


def test_real_git_kamei_extraction(tmp_path: Path) -> None:
    repo = _create_real_temp_git_repo(tmp_path / "demo_repo")
    rec = extract_commit_from_git(repo, "HEAD", project_name="demo_repo")

    assert rec["nf"] == 2.0
    assert rec["nd"] == 2.0
    assert rec["ns"] == 2.0
    assert rec["fix"] == 1
    assert rec["la"] >= 3.0 and rec["ld"] >= 1.0
    assert rec["lt"] == 9.0  # 6 lines in Engine.java + 3 lines in Client.java prior to HEAD
    assert rec["ndev"] == 2.0  # Both Alice and Bob previously touched these files
    assert rec["nuc"] == 2.0   # 2 prior commits touched these files
    assert rec["exp"] == 1.0   # Alice had 1 prior commit
    assert rec["sexp"] == 1.0  # Alice's prior commit touched the same subsystems
    assert rec["entropy"] > 0.0
    assert "+ if (x < 0)" in rec["code_diff"]

    recent_df = extract_recent_commits(repo, n_commits=3)
    assert len(recent_df) == 3
    assert set(DEFAULT_KAMEI_FEATURES).issubset(recent_df.columns)


def test_production_predictor_save_load_and_verification(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 260
    base_ts = pd.Timestamp("2015-01-01", tz="UTC")
    timestamps = [base_ts + pd.Timedelta(days=int(i * 3)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in timestamps], dtype=np.float64)

    latent = rng.normal(0.0, 1.0, size=n)
    probs = 1.0 / (1.0 + np.exp(-(latent * 1.4 - 1.5)))
    labels = rng.binomial(1, probs).astype(int)

    data: dict[str, object] = {
        "commit_id": [f"prod_{i:04d}" for i in range(n)],
        "project": "demo",
        "timestamp": timestamps,
        "timestamp_unix": ts_unix,
        "label": labels,
        "commit_message": [f"Commit message {i}" for i in range(n)],
        "code_diff": [f"+ line {i}" for i in range(n)],
    }
    for j, feat in enumerate(DEFAULT_KAMEI_FEATURES):
        if feat == "la":
            data[feat] = np.maximum(1.0, np.exp(2.5 + 0.8 * labels + rng.normal(0, 0.5, size=n)))
        elif feat == "ld":
            data[feat] = np.maximum(0.0, np.exp(1.8 + 0.5 * labels + rng.normal(0, 0.5, size=n)))
        elif feat == "fix":
            data[feat] = rng.binomial(1, 0.25, size=n)
        elif j == 0:
            data[feat] = latent + rng.normal(0, 0.6, size=n)
        else:
            data[feat] = rng.normal(0, 1.0, size=n)
    data["effort_loc"] = np.maximum(1.0, np.asarray(data["la"]) + np.asarray(data["ld"]))

    df = pd.DataFrame(data)
    emb = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
    emb[:, 0] += latent.astype(np.float32) * 1.5

    predictor = ChronoGuardPredictor.fit_from_dataset(
        df=df.iloc[:200].reset_index(drop=True),
        embeddings=emb[:200],
        kamei_features=DEFAULT_KAMEI_FEATURES,
        cg_cfg=ChronoGuardConfig(calibration_min_samples=20),
        pca_components=8,
        seed=42,
        use_sklearn_fallback=True,
    )

    model_file = tmp_path / "chronoguard_prod.joblib"
    predictor.save(model_file)
    assert model_file.exists() and model_file.stat().st_size > 0
    loaded = ChronoGuardPredictor.load(model_file)

    test_df = df.iloc[200:].reset_index(drop=True)
    pred_df = loaded.predict_commits(test_df, embeddings=emb[200:])
    assert len(pred_df) == 60
    assert {"review_rank", "risk_tier", "p_cal", "epistemic_std", "priority_score", "top_risk_drivers"}.issubset(
        pred_df.columns
    )

    truth_map = test_df.set_index("commit_id")["label"]
    y_aligned = pred_df["commit_id"].map(truth_map).to_numpy(dtype=int)
    report = compute_verification_report(y_aligned, pred_df)
    assert report["n_commits"] == 60
    assert len(report["threshold_confusion_matrices"]) == 4
    assert "top_10" in report["top_k_hit_rates"]

    # Manual commit scoring with mock encoder
    manual_df = build_manual_commit_record(
        commit_message="Fix race condition in async pool",
        code_diff="+ synchronized (lock) { pool.reset(); }\n- pool.reset();",
        nf=4,
        nd=2,
        ns=2,
    )
    mock_enc = lambda msgs, diffs: np.zeros((len(msgs), 16), dtype=np.float32)
    m_pred = loaded.predict_commits(manual_df, encoder_fn=mock_enc)
    assert len(m_pred) == 1
    assert 0.0 < float(m_pred.iloc[0]["p_cal"]) < 1.0

    # Verify Notebook 6 JSON is valid
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "06_live_commit_verification.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 6


def test_github_url_parser_pr_record_and_ci_yaml() -> None:
    import yaml

    assert parse_github_url("apache/commons-lang") == ("apache", "commons-lang", None)
    assert parse_github_url("https://github.com/apache/commons-lang.git") == ("apache", "commons-lang", None)
    assert parse_github_url("https://github.com/apache/commons-lang/pull/1886") == ("apache", "commons-lang", 1886)

    rec = _pr_payload_to_record(
        "apache",
        "commons-lang",
        {
            "number": 1886,
            "title": "Fix NPE in ClassUtils array prefix",
            "body": "Handles empty array prefix cleanly.",
            "author_association": "CONTRIBUTOR",
            "user": {"login": "alice"},
            "html_url": "https://github.com/apache/commons-lang/pull/1886",
        },
        [
            {"filename": "src/main/java/ClassUtils.java", "additions": 25, "deletions": 10, "patch": "+ if (s == null) return;\n- return s;"},
            {"filename": "src/test/java/ClassUtilsTest.java", "additions": 15, "deletions": 2, "patch": "+ assertNull(x);"},
        ],
    )
    assert rec["commit_id"] == "PR#1886"
    assert rec["nf"] == 2.0 and rec["la"] == 40.0 and rec["ld"] == 12.0 and rec["fix"] == 1
    assert "+ if (s == null) return;" in rec["code_diff"]

    card = format_plain_english_card(
        {
            "risk_tier": "HIGH",
            "p_cal": 0.68,
            "epistemic_std": 0.04,
            "effort_loc": 52,
            "review_rank": 1,
            "commit_id": "PR#1886",
            "commit_message": "Fix NPE in ClassUtils",
            "top_risk_drivers": "cross-subsystem change (ns=2)",
            "confidence": "High Agreement",
        }
    )
    assert "HIGH RISK" in card and "68.0%" in card

    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "chronoguard.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert "jobs" in wf and "chronoguard-triage" in wf["jobs"]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_real_git_kamei_extraction(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        test_production_predictor_save_load_and_verification(Path(tmp))
    test_github_url_parser_pr_record_and_ci_yaml()
    print("All Step 6 live inference, GitHub PR & CI tests passed!")

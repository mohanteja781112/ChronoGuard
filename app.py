"""ChronoGuard Interactive Web Dashboard (Streamlit).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chronoguard.inference import (
    ChronoGuardPredictor,
    build_manual_commit_record,
    extract_recent_commits,
    fetch_open_pull_requests,
    fetch_single_pull_request,
    parse_github_url,
)
from chronoguard.models import (
    DEFAULT_ALLOCATION_CONFIGS,
    score_commits_with_allocation,
)

st.set_page_config(
    page_title="ChronoGuard — AI Code Review Triage",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = ROOT / "results" / "models" / "chronoguard_prod.joblib"


@st.cache_resource(show_spinner="Loading ChronoGuard production model bundle...")
def load_predictor(path_str: str) -> ChronoGuardPredictor | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return ChronoGuardPredictor.load(p)


def _render_risk_card(row: pd.Series, pr_url: str | None = None) -> None:
    tier = str(row["risk_tier"]).upper()
    p_pct = float(row["p_cal"]) * 100.0
    unc_pct = float(row["epistemic_std"]) * 100.0
    effort = int(row["effort_loc"])
    rank = int(row["review_rank"])
    cid = str(row["commit_id"])
    msg = str(row["commit_message"]).splitlines()[0]
    drivers = str(row["top_risk_drivers"])
    conf = str(row["confidence"])

    if tier == "HIGH":
        badge, action = "🔴 HIGH RISK — Inspect Immediately", "Assign senior review + thorough regression tests."
    elif tier == "MEDIUM":
        badge, action = "🟡 MEDIUM RISK — Inspect Carefully", "Prioritize for peer review and edge-case tests."
    else:
        badge, action = "🟢 LOW RISK — Safe for Quick Review", "Fast-track eligible; quick skim is sufficient."

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([3.2, 1.1, 1.1, 1.2])
        title_line = f"**#{rank} · [{cid}]({pr_url})** — {msg}" if pr_url else f"**#{rank} · `{cid}`** — {msg}"
        c1.markdown(title_line)
        c1.caption(f"Why flagged: {drivers}")
        c2.metric("Bug Risk", f"{p_pct:.1f}%", f"±{unc_pct:.1f}% unc.", delta_color="off")
        c3.metric("Review Size", f"{effort:,} LOC")
        c4.markdown(f"**{badge}**")
        c4.caption(f"{conf}")
        st.caption(f"Recommended action: {action}")


# --- Sidebar ---
st.sidebar.title("🛡️ ChronoGuard")
st.sidebar.caption("Delayed-Feedback-Aware & Uncertainty-Guided PR/Commit Risk Triage")

predictor = load_predictor(str(MODEL_PATH))
if predictor is not None:
    meta = predictor.train_metadata
    st.sidebar.success(
        f"Model Ready ({meta.get('n_train_commits', '?'):,} commits, "
        f"{meta.get('train_start', '')}–{meta.get('train_end', '')})"
    )
else:
    st.sidebar.warning(
        "Model file not found at `results/models/chronoguard_prod.joblib`.\n\n"
        "Download it from Google Drive (`MyDrive ChronoGuard/results/models/chronoguard_prod.joblib`) "
        "into your local `results/models/` folder to enable live scoring in Tabs 1–3. "
        "**Tab 4 (Research Dashboard) works immediately!**"
    )

def _get_default_github_token() -> str:
    """Read optional GITHUB_TOKEN from Streamlit Secrets or environment variables (never hardcoded)."""
    try:
        if "GITHUB_TOKEN" in st.secrets:
            return str(st.secrets["GITHUB_TOKEN"]).strip()
    except Exception:
        pass
    return os.environ.get("GITHUB_TOKEN", "").strip()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch_prs(owner: str, repo: str, pr_num: int | None, limit: int, token: str) -> pd.DataFrame:
    tok = token or None
    if pr_num is not None:
        return fetch_single_pull_request(owner, repo, pr_num, token=tok)
    return fetch_open_pull_requests(owner, repo, limit=limit, token=tok)


default_gh_token = _get_default_github_token()
github_token_input = st.sidebar.text_input(
    "GitHub Token (optional)",
    type="password",
    help="Already configured via server secrets if deployed. Paste a personal token to override (5,000 req/hr).",
)
github_token = github_token_input.strip() or default_gh_token
if default_gh_token and not github_token_input.strip():
    st.sidebar.caption("🔑 GitHub API token active via server secrets (5,000 req/hr).")
high_thr = st.sidebar.slider("High Risk Threshold (%)", 20, 60, 35, 5) / 100.0
med_thr = st.sidebar.slider("Medium Risk Threshold (%)", 5, 30, 15, 5) / 100.0

st.sidebar.divider()
st.sidebar.markdown("### ⚖️ Adaptive Budget Allocation (Phase 2)")
ALLOC_BY_LABEL = {cfg.display_name: cfg for cfg in DEFAULT_ALLOCATION_CONFIGS}
alloc_options = [
    "ChronoGuard Adaptive (Effort Fallback)",
    "ChronoGuard Adaptive (Uncertainty Audit)",
    "Fixed Allocation (r_k = 1)",
    "Effort-Naive Risk (p)",
    "Pure Effort Density (p/LOC)",
]
selected_alloc_label = st.sidebar.selectbox(
    "Ranking Strategy",
    options=alloc_options,
    index=0,
    help="Controls how ChronoGuard prioritizes PRs/commits per unit of review effort.",
)
active_alloc_cfg = ALLOC_BY_LABEL[selected_alloc_label]
reliability_r_k = st.sidebar.slider(
    "Online Reliability Score (r_k)",
    min_value=0.25,
    max_value=1.00,
    value=0.81,
    step=0.05,
    help="Verified historical mean is 0.81. Drag lower (< 0.70) to simulate drift & trigger conservative fallback live!",
)
if active_alloc_cfg.mode.startswith("adaptive_"):
    if reliability_r_k < 0.75:
        st.sidebar.warning(
            f"⚠️ Low reliability (r_k = {reliability_r_k:.2f}): conservative fallback weight "
            f"(1 − r_k = {1.0 - reliability_r_k:.2f}) actively shifting review budget!"
        )
    else:
        st.sidebar.caption(
            f"Active: `Score = (risk × {reliability_r_k:.2f} − λ·σ + fallback) / (LOC + 15)`"
        )


def _apply_phase2_allocation(
    scored_df: pd.DataFrame,
    high_threshold: float,
    med_threshold: float,
) -> pd.DataFrame:
    """Re-rank scored commits/PRs live using Phase 2 Reliability-Weighted Adaptive Allocation."""
    out = scored_df.copy()
    p_cal = out["p_cal"].to_numpy(dtype=np.float64)
    unc = out["epistemic_std"].to_numpy(dtype=np.float64)
    eff = np.maximum(out["effort_loc"].to_numpy(dtype=np.float64), 1.0)

    prio = score_commits_with_allocation(
        probs=p_cal,
        epistemic_std=unc,
        effort=eff,
        config=active_alloc_cfg,
        reliability_r=reliability_r_k,
        matured_prior=0.085,
    )
    out["priority_score"] = np.round(prio, 6)
    out["risk_tier"] = [
        "HIGH" if p >= high_threshold else ("MEDIUM" if p >= med_threshold else "LOW")
        for p in p_cal
    ]
    order = np.lexsort((eff, -prio))
    ranks = np.empty(len(out), dtype=int)
    ranks[order] = np.arange(1, len(out) + 1)
    out["review_rank"] = ranks
    return out.sort_values("review_rank").reset_index(drop=True)

st.title("🛡️ ChronoGuard — Smart Pull Request & Commit Risk Triage")
st.markdown(
    "Predicts **which Pull Requests and commits are most likely to introduce hidden bugs** using "
    "both **CodeBERT code semantics** and **Git process history**, ranking your team's review queue "
    "to catch **~67–81% of bugs using just 20% of review effort**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔀 Live GitHub Open PRs",
        "📦 Live Git Repo Commits",
        "✍️ Test Custom Commit / Diff",
        "📊 Evaluator Research Dashboard",
    ]
)

# ==============================================================================
# TAB 1: Live GitHub Open PRs (Direct REST API — No Manual Paste Needed!)
# ==============================================================================
with tab1:
    st.subheader("Automatically Triage Live Open Pull Requests from GitHub")
    st.caption(
        "Enter any GitHub repo (e.g. `apache/commons-lang`) to pull all currently **open PRs** automatically, "
        "OR paste a direct PR link (e.g. `https://github.com/apache/commons-lang/pull/1886`)."
    )
    col_in, col_n = st.columns([3, 1])
    gh_input = col_in.text_input("GitHub Repository or Pull Request URL", value="apache/commons-lang")
    max_prs = col_n.slider("Max Open PRs", 3, 15, 8)

    if st.button("🚀 Fetch & Prioritize Live GitHub PRs", type="primary"):
        if predictor is None:
            st.error("Please place `chronoguard_prod.joblib` in `results/models/` first.")
        else:
            try:
                owner, repo, pr_num = parse_github_url(gh_input)
                with st.spinner(f"Fetching live PR data from github.com/{owner}/{repo}..."):
                    prs_df = _cached_fetch_prs(owner, repo, pr_num, max_prs, github_token)

                if prs_df.empty:
                    st.info(f"No open Pull Requests found in `{owner}/{repo}`.")
                    st.session_state.pop("tab1_scored", None)
                else:
                    with st.spinner(f"Scoring {len(prs_df)} PR(s) with CodeBERT + ChronoGuard ensemble..."):
                        scored_base = predictor.predict_commits(
                            prs_df,
                            high_risk_threshold=high_thr,
                            medium_risk_threshold=med_thr,
                        )
                    st.session_state["tab1_scored"] = scored_base
                    st.session_state["tab1_urls"] = prs_df.set_index("commit_id")["pr_url"].to_dict()
            except Exception as exc:
                err_msg = str(exc)
                if "403" in err_msg and "rate limit" in err_msg.lower():
                    st.error(
                        "GitHub API rate limit reached on this shared cloud IP (60 unauthenticated req/hr). "
                        "Fix: add a free read-only `GITHUB_TOKEN` in **Streamlit App Settings → Secrets** "
                        "(or paste one in the left sidebar) for **5,000 req/hr**, or use **Tab 2 (Live Git Repo Commits)** "
                        "which clones via `git` without API limits!"
                    )
                else:
                    st.error(f"GitHub fetch failed: {exc}")

    if "tab1_scored" in st.session_state:
        scored = _apply_phase2_allocation(st.session_state["tab1_scored"], high_thr, med_thr)
        url_map = st.session_state.get("tab1_urls", {})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PRs Analyzed", len(scored))
        k2.metric("🔴 High Risk", int((scored["risk_tier"] == "HIGH").sum()))
        k3.metric("🟡 Medium Risk", int((scored["risk_tier"] == "MEDIUM").sum()))
        k4.metric("🟢 Safe to Skim", int((scored["risk_tier"] == "LOW").sum()))

        st.markdown(
            f"#### Prioritized Code-Review Queue — `{selected_alloc_label}` (`r_k = {reliability_r_k:.2f}`)"
        )
        for _, row in scored.iterrows():
            _render_risk_card(row, pr_url=url_map.get(row["commit_id"]))

        with st.expander("View Full Technical Table (Model Breakdown)"):
            st.dataframe(scored, use_container_width=True)

# ==============================================================================
# TAB 2: Live Git Repository Commits (Full 14 Historical Kamei Metrics)
# ==============================================================================
with tab2:
    st.subheader("Scan Recent Commits from Any Git Repository (Full Git History Metrics)")
    st.caption(
        "Clones the repo shallowly (or reads a local Git folder) to compute all **14 exact historical Kamei metrics** "
        "(file age, past developers, churn entropy, author subsystem experience) + CodeBERT semantics."
    )
    c_repo, c_cnt = st.columns([3, 1])
    repo_source = c_repo.text_input(
        "GitHub Clone URL or Local Git Folder Path",
        value="https://github.com/apache/commons-lang.git",
    )
    n_commits = c_cnt.slider("Recent Commits", 5, 25, 10)

    if st.button("🔍 Scan Git Repository Commits", type="primary"):
        if predictor is None:
            st.error("Please place `chronoguard_prod.joblib` in `results/models/` first.")
        else:
            tmp_dir = None
            try:
                src_path = Path(repo_source)
                if src_path.exists() and (src_path / ".git").exists():
                    target_repo = src_path
                    proj_name = src_path.name
                else:
                    tmp_dir = Path(tempfile.mkdtemp(prefix="chronoguard_repo_"))
                    with st.spinner(f"Shallow-cloning {repo_source} (depth=100)..."):
                        subprocess.run(
                            ["git", "clone", "--depth", "100", repo_source, str(tmp_dir)],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                    target_repo = tmp_dir
                    proj_name = repo_source.rstrip("/").split("/")[-1].removesuffix(".git")

                with st.spinner(f"Extracting 14 Kamei metrics & diffs for latest {n_commits} commits..."):
                    commits_df = extract_recent_commits(target_repo, n_commits=n_commits, project_name=proj_name)
                with st.spinner("Running CodeBERT + ChronoGuard 3-family ensemble..."):
                    scored_base = predictor.predict_commits(
                        commits_df,
                        high_risk_threshold=high_thr,
                        medium_risk_threshold=med_thr,
                    )
                st.session_state["tab2_scored"] = scored_base
            except Exception as exc:
                st.error(f"Repository scan failed: {exc}")
            finally:
                if tmp_dir and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)

    if "tab2_scored" in st.session_state:
        scored = _apply_phase2_allocation(st.session_state["tab2_scored"], high_thr, med_thr)
        st.markdown(
            f"#### Prioritized Commit Queue — `{selected_alloc_label}` (`r_k = {reliability_r_k:.2f}`)"
        )
        for _, row in scored.iterrows():
            _render_risk_card(row)

        with st.expander("View Full Technical Table"):
            st.dataframe(scored, use_container_width=True)

# ==============================================================================
# TAB 3: Custom Commit / PR Diff Sandbox
# ==============================================================================
with tab3:
    st.subheader("Interactive Commit / Diff Risk Checker")
    preset = st.radio(
        "Load Preset Example:",
        ["Custom / Blank", "🟢 Safe 2-Line Javadoc Fix", "🔴 Risky Multi-File Concurrency Rewrite"],
        horizontal=True,
    )

    if preset == "🟢 Safe 2-Line Javadoc Fix":
        def_msg = "Fix typo in Javadoc comment for StringUtils.isEmpty"
        def_diff = '- * Checks if a CharSequence is emtpy ("") or null.\n+ * Checks if a CharSequence is empty ("") or null.'
        def_nf, def_ns, def_exp, def_sexp, def_la, def_ld = 1, 1, 180, 90, 1, 1
    elif preset == "🔴 Risky Multi-File Concurrency Rewrite":
        def_msg = "Refactor lock-free cache eviction and async retry queue across worker threads"
        def_diff = (
            "- synchronized (cacheLock) {\n-     if (entries.containsKey(key)) return entries.get(key);\n- }\n"
            "+ Node prev = table.get(key);\n+ if (prev != null && prev.expiry > System.nanoTime()) {\n"
            "+     evictionQueue.remove(prev);\n+     return prev.value;\n+ }\n"
            "+ if (pendingRetries.incrementAndGet() > maxRetries) {\n+     table.clear();\n"
            "+     workerPool.submit(() -> rebuildIndex(table, key, null));\n+ }"
        )
        def_nf, def_ns, def_exp, def_sexp, def_la, def_ld = 9, 3, 4, 0, 185, 92
    else:
        def_msg = "Fix edge case in request retry parser"
        def_diff = "+ if (timeoutMs <= 0) throw new IllegalArgumentException(\"timeout must be > 0\");"
        def_nf, def_ns, def_exp, def_sexp, def_la, def_ld = 2, 1, 25, 8, 12, 4

    c_msg = st.text_input("Commit / PR Message", value=def_msg)
    c_diff = st.text_area("Unified Code Diff (+ added / - removed lines)", value=def_diff, height=160)

    s1, s2, s3, s4, s5 = st.columns(5)
    nf_in = s1.number_input("Files Modified (nf)", 1, 100, def_nf)
    ns_in = s2.number_input("Subsystems (ns)", 1, 20, def_ns)
    la_in = s3.number_input("Lines Added (la)", 0, 5000, def_la)
    ld_in = s4.number_input("Lines Deleted (ld)", 0, 5000, def_ld)
    exp_in = s5.number_input("Author Prior Commits (exp)", 0, 1000, def_exp)

    if st.button("⚡ Analyze This Commit", type="primary"):
        if predictor is None:
            st.error("Please place `chronoguard_prod.joblib` in `results/models/` first.")
        else:
            rec = build_manual_commit_record(
                commit_id="custom_check",
                commit_message=c_msg,
                code_diff=c_diff,
                nf=int(nf_in),
                nd=max(1, min(int(nf_in), int(ns_in) + 1)),
                ns=int(ns_in),
                la=int(la_in),
                ld=int(ld_in),
                exp=float(exp_in),
                rexp=float(exp_in) * 0.35,
                sexp=float(def_sexp if preset != "Custom / Blank" else exp_in * 0.25),
            )
            with st.spinner("Analyzing with CodeBERT + LightGBM + CatBoost + MLP..."):
                res_raw = predictor.predict_commits(rec, high_risk_threshold=high_thr, medium_risk_threshold=med_thr)
            res = _apply_phase2_allocation(res_raw, high_thr, med_thr)
            _render_risk_card(res.iloc[0])
            st.dataframe(res, use_container_width=True)

# ==============================================================================
# TAB 4: Evaluator Research Dashboard (Works Immediately from Saved Results!)
# ==============================================================================
with tab4:
    st.subheader("Verified Research Results (27,319 Commits · 21 Projects · 48 Chronological Windows)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Delay Regimes Won", "6 / 6", "ROC-AUC, PR-AUC, P_opt, IFA, ECE")
    m2.metric("False-Alarm Reduction (IFA)", "-66% to -70%", "17.7–20.0 → ~6.0 (p < 1e-5)")
    m3.metric("Calibration Improvement (ECE)", "-33% to -37%", "0.061 → 0.039 (Large δ)")
    m4.metric("Unseen 2017 R@20% LOC", "80.95%", "34/42 bugs caught · IFA = 2.0")

    comp_csv = ROOT / "results" / "metrics" / "step4_chronoguard_comparison.csv"
    if comp_csv.exists():
        st.markdown("#### ChronoGuard vs. Strongest Baselines Across Label Verification Delays")
        comp_df = pd.read_csv(comp_csv)
        sc_sel = st.selectbox("Select Delay Scenario", comp_df["scenario"].unique().tolist(), index=3)
        st.dataframe(comp_df[comp_df["scenario"] == sc_sel], use_container_width=True, hide_index=True)

    pareto_csv = ROOT / "results" / "metrics" / "step5_pareto_delay90d_lam050.csv"
    if pareto_csv.exists():
        st.markdown("#### Interactive Pareto Operating Point Explorer (`delay_90d`, λ = 0.50)")
        p_df = pd.read_csv(pareto_csv)
        c0_pick = st.select_slider(
            "Review Context-Switch Overhead (c₀ in LOC-equivalent):",
            options=p_df["overhead_c0"].tolist(),
            value=15.0,
        )
        sel_row = p_df[p_df["overhead_c0"] == c0_pick].iloc[0]
        pc1, pc2, pc3, pc4 = st.columns(4)
        pc1.metric("Recall@10% LOC", f"{sel_row['recall_at_10pct']*100:.2f}%")
        pc2.metric("Recall@20% LOC", f"{sel_row['recall_at_20pct']*100:.2f}%")
        pc3.metric("Effort-Aware P_opt", f"{sel_row['p_opt']:.4f}")
        pc4.metric("Initial False Alarms (IFA ↓)", f"{sel_row['ifa']:.2f}")
        st.line_chart(p_df.set_index("overhead_c0")[["recall_at_20pct", "p_opt"]])

    abl_csv = ROOT / "results" / "metrics" / "step5_ablation_results.csv"
    if abl_csv.exists():
        st.markdown("#### Complete 8-Variant Pillar Ablation Study (`delay_90d`)")
        st.dataframe(pd.read_csv(abl_csv), use_container_width=True, hide_index=True)

    v2017_json = ROOT / "results" / "metrics" / "step6_live_verification_2017.json"
    if v2017_json.exists():
        v2017 = json.loads(v2017_json.read_text(encoding="utf-8"))
        st.markdown("#### Unseen Real 2017 Holdout Accuracy & Confusion Matrices (1,288 Commits, 42 Buggy)")
        thr_df = pd.DataFrame(v2017["threshold_confusion_matrices"])
        thr_df["accuracy_pct"] = (thr_df["accuracy"] * 100.0).round(2).astype(str) + "%"
        st.dataframe(
            thr_df[["threshold", "accuracy_pct", "precision", "recall", "f1", "tp", "fp", "tn", "fn", "flagged_commits"]],
            use_container_width=True,
            hide_index=True,
        )

    p1_json = ROOT / "results" / "metrics" / "phase1_delay_aware_calibration.json"
    if p1_json.exists():
        p1_data = json.loads(p1_json.read_text(encoding="utf-8"))
        st.markdown("#### Contribution 1: Delay-Aware Calibration Signal (Censoring-Bias Correction)")
        p1_sc = st.selectbox("Calibration Scenario", list(p1_data.keys()), key="p1_sc_sel")
        p1_tbl = pd.DataFrame(p1_data[p1_sc]["strategies"]).T.reset_index().rename(columns={"index": "strategy"})
        st.dataframe(p1_tbl, use_container_width=True, hide_index=True)

    p23_json = ROOT / "results" / "metrics" / "phase2_3_contributions_summary.json"
    if p23_json.exists():
        p23_data = json.loads(p23_json.read_text(encoding="utf-8"))
        st.markdown("#### Contributions 2 & 3: Reliability-Weighted Allocation & ChronoReplay (12 Years, 1,897 Bugs)")
        p2_sc = st.selectbox("Allocation & ChronoReplay Scenario", list(p23_data["phase2_allocation"].keys()), key="p2_sc_sel")
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption("Low-Reliability Drift Windows (Bottom 25% Online Reliability r_k)")
            low_df = pd.DataFrame(p23_data["phase2_allocation"][p2_sc]["low_reliability_regime"]).T.reset_index().rename(columns={"index": "strategy"})
            st.dataframe(low_df, use_container_width=True, hide_index=True)
        with c_right:
            st.caption("ChronoReplay: Cumulative Real Bugs Caught Within 20% LOC Budget (2006–2017)")
            cr_df = pd.DataFrame(p23_data["phase3_chronoreplay_20pct"][p2_sc]).T.reset_index().rename(columns={"index": "strategy"})
            st.dataframe(cr_df, use_container_width=True, hide_index=True)

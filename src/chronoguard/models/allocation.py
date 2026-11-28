"""Contribution 2: Reliability-Weighted Adaptive Budget Allocation.

Implements the online reliability-weighted review allocation formula:

    Score_k(x_i) = [ max(risk_i * r_k - lambda * sigma_i, eps) + (1 - r_k) * beta_cons(x_i) ]
                   / (effort_i + c_0)^alpha

where:
  - `risk_i` is the delay-aware calibrated defect probability (Contribution 1),
  - `r_k in [r_min, 1.0]` is the strictly causal online reliability score measured from recently
    matured out-of-time windows prior to window k (combining rolling ECE and Brier Skill Score),
  - `sigma_i` is epistemic ensemble disagreement across heterogeneous architectures, and
  - `(1 - r_k) * beta_cons(x_i)` smoothly shifts budget toward a conservative fallback strategy
    whenever recent reliability drops (Mode A: compact effort-rule fallback; Mode B: defensive
    high-uncertainty audit fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from chronoguard.evaluation.metrics import compute_brier_score, compute_ece, evaluate_predictions
from chronoguard.simulation.delayed_stream import (
    DelayScenario,
    SECONDS_PER_DAY,
    assign_label_reveal_timestamps,
    extract_unix_timestamps,
)


@dataclass(frozen=True)
class AllocationConfig:
    """Configuration for Reliability-Weighted Adaptive Budget Allocation."""

    name: str
    display_name: str
    mode: Literal[
        "naive_risk_only",
        "pure_effort_density",
        "fixed_uncertainty_overhead",
        "adaptive_effort_fallback",
        "adaptive_uncertainty_audit",
    ]
    lambda_uncertainty: float = 0.50
    overhead_c0: float = 15.0
    effort_alpha: float = 1.0
    # Online reliability tracker hyperparameters
    reliability_window_size: int = 800
    min_reliability_samples: int = 120
    ece_decay_kappa: float = 6.0
    min_reliability: float = 0.25
    # Conservative fallback scaling when (1 - r_k) > 0
    effort_fallback_weight: float = 0.60
    uncertainty_audit_weight: float = 1.60


DEFAULT_ALLOCATION_CONFIGS: tuple[AllocationConfig, ...] = (
    AllocationConfig(
        name="naive_risk_only",
        display_name="Effort-Naive Risk (p)",
        mode="naive_risk_only",
    ),
    AllocationConfig(
        name="pure_effort_density",
        display_name="Pure Effort Density (p/LOC)",
        mode="pure_effort_density",
    ),
    AllocationConfig(
        name="fixed_uncertainty_overhead",
        display_name="Fixed Allocation (r_k = 1)",
        mode="fixed_uncertainty_overhead",
        lambda_uncertainty=0.50,
        overhead_c0=15.0,
    ),
    AllocationConfig(
        name="adaptive_effort_fallback",
        display_name="ChronoGuard Adaptive (Effort Fallback)",
        mode="adaptive_effort_fallback",
        lambda_uncertainty=0.50,
        overhead_c0=15.0,
        effort_fallback_weight=0.60,
    ),
    AllocationConfig(
        name="adaptive_uncertainty_audit",
        display_name="ChronoGuard Adaptive (Uncertainty Audit)",
        mode="adaptive_uncertainty_audit",
        lambda_uncertainty=0.50,
        overhead_c0=15.0,
        uncertainty_audit_weight=1.60,
    ),
)


def compute_online_reliability(
    matured_probs: np.ndarray,
    matured_labels: np.ndarray,
    window_size: int = 800,
    min_samples: int = 120,
    ece_decay_kappa: float = 6.0,
    min_reliability: float = 0.25,
) -> tuple[float, dict[str, float]]:
    """Compute strictly causal online reliability r_k in [min_reliability, 1.0] from matured history.

    Combines:
      - Calibration reliability: exp(-kappa * ECE_recent)
      - Brier skill reliability: clip(0.80 + 0.80 * BSS_recent, 0.40, 1.0)
        (so positive-skill models near BSS=0.25 achieve r_skill=1.0, while drifting models
        with negative BSS drop sharply).
    """
    p = np.asarray(matured_probs, dtype=np.float64).ravel()
    y = np.asarray(matured_labels, dtype=int).ravel()
    if len(p) > window_size:
        p = p[-window_size:]
        y = y[-window_size:]

    if len(p) < min_samples or int(y.sum()) < 5 or int((1 - y).sum()) < 5:
        return 0.85, {"recent_ece": float("nan"), "recent_bss": float("nan"), "recent_prior": float("nan")}

    ece_rec = float(compute_ece(y, p))
    brier_rec = float(compute_brier_score(y, p))
    prior = float(np.mean(y))
    brier_base = max(prior * (1.0 - prior), 1e-6)
    bss = 1.0 - (brier_rec / brier_base)

    r_cal = float(np.exp(-float(ece_decay_kappa) * ece_rec))
    r_skill = float(np.clip(0.80 + 0.80 * bss, 0.40, 1.0))
    r_k = float(np.clip(r_cal * r_skill, float(min_reliability), 1.0))
    return r_k, {
        "recent_ece": round(ece_rec, 5),
        "recent_bss": round(bss, 5),
        "recent_prior": round(prior, 5),
    }


def score_commits_with_allocation(
    probs: np.ndarray,
    epistemic_std: np.ndarray,
    effort: np.ndarray,
    config: AllocationConfig,
    reliability_r: float = 1.0,
    matured_prior: float = 0.085,
) -> np.ndarray:
    """Compute per-commit review priority score under the specified allocation strategy."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    sigma = np.maximum(np.asarray(epistemic_std, dtype=np.float64), 0.0)
    eff = np.maximum(np.asarray(effort, dtype=np.float64), 1.0)
    r_k = float(np.clip(reliability_r, 0.0, 1.0))

    if config.mode == "naive_risk_only":
        return p

    if config.mode == "pure_effort_density":
        return p / eff

    denom = np.power(eff + max(float(config.overhead_c0), 0.0), float(config.effort_alpha))

    if config.mode == "fixed_uncertainty_overhead":
        num = np.maximum(p - float(config.lambda_uncertainty) * sigma, 1e-6)
        return num / denom

    # Core Contribution 2 base numerator: risk * reliability - uncertainty penalty
    core_num = np.maximum(p * r_k - float(config.lambda_uncertainty) * sigma, 1e-6)

    if config.mode == "adaptive_effort_fallback":
        # When reliability drops (1 - r_k rises), add prior-scaled effort-rule weight:
        # favors compact, easy-to-verify commits rather than trusting drifting probability spikes.
        prior_safe = float(np.clip(matured_prior if np.isfinite(matured_prior) else 0.085, 0.01, 0.50))
        fallback = (1.0 - r_k) * float(config.effort_fallback_weight) * prior_safe
        return (core_num + fallback) / denom

    if config.mode == "adaptive_uncertainty_audit":
        # When reliability drops (1 - r_k rises), shift budget toward reviewing high-uncertainty
        # commits where the heterogeneous ensemble disagrees under concept drift.
        fallback = (1.0 - r_k) * float(config.uncertainty_audit_weight) * sigma
        return (core_num + fallback) / denom

    raise ValueError(f"Unsupported allocation mode: {config.mode}")


def run_phase2_allocation_benchmark(
    df_full: pd.DataFrame,
    calibrated_preds_df: pd.DataFrame,
    scenario: DelayScenario,
    prob_col: str = "p_delay_aware_cal",
    configs: Sequence[AllocationConfig] = DEFAULT_ALLOCATION_CONFIGS,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    maturity_days: float = 120.0,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate all Phase 2 allocation strategies strictly causally across chronological windows.

    Returns:
        summary: Overall + low-reliability-regime metrics and paired Wilcoxon tests.
        window_metrics_df: Long-format per-(strategy, window) metrics + online reliability r_k.
        enriched_preds_df: Commit-level predictions with priority scores for every strategy
            (feeds directly into Phase 3 ChronoReplay cumulative bug-capture evaluation!).
    """
    ts_all = extract_unix_timestamps(df_full)
    ts_map = pd.Series(ts_all, index=df_full["commit_id"].astype(str).to_numpy())

    df_p = calibrated_preds_df.copy().reset_index(drop=True)
    if "timestamp_unix" not in df_p.columns:
        df_p["timestamp_unix"] = df_p["commit_id"].astype(str).map(ts_map).to_numpy(dtype=np.float64)
    if "reveal_ts" not in df_p.columns:
        rev_p, _ = assign_label_reveal_timestamps(
            df_p["timestamp_unix"].to_numpy(dtype=np.float64),
            df_p["y_true"].to_numpy(dtype=int),
            scenario=scenario,
            seed=seed,
        )
        df_p["reveal_ts"] = rev_p

    active_prob_col = prob_col if prob_col in df_p.columns else "p_cal"
    n_total = len(df_p)
    prio_arrays: dict[str, np.ndarray] = {c.name: np.empty(n_total, dtype=np.float64) for c in configs}
    r_k_per_commit = np.empty(n_total, dtype=np.float64)

    hist_p: list[np.ndarray] = []
    hist_ts: list[np.ndarray] = []
    hist_rev: list[np.ndarray] = []
    hist_y: list[np.ndarray] = []

    win_rows: list[dict[str, Any]] = []
    ref_cfg = next((c for c in configs if c.mode.startswith("adaptive_")), configs[0])

    for win_id, grp in df_p.groupby("window_id", sort=True):
        idx = grp.index.to_numpy()
        w_start_ts = float(grp["timestamp_unix"].min())
        win_iso = pd.Timestamp(w_start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")

        p_w = grp[active_prob_col].to_numpy(dtype=np.float64)
        unc_w = grp["epistemic_std"].to_numpy(dtype=np.float64)
        eff_w = np.maximum(grp["effort_loc"].to_numpy(dtype=np.float64), 1.0)
        y_w = grp["y_true"].to_numpy(dtype=int)
        ts_w = grp["timestamp_unix"].to_numpy(dtype=np.float64)
        rev_w = grp["reveal_ts"].to_numpy(dtype=np.float64)

        # Compute strictly causal online reliability r_k from matured past windows
        if hist_p:
            hp = np.concatenate(hist_p)
            hts = np.concatenate(hist_ts)
            hrev = np.concatenate(hist_rev)
            hy = np.concatenate(hist_y)

            age_days = (w_start_ts - hts) / SECONDS_PER_DAY
            y_obs_now = ((hy == 1) & (hrev <= w_start_ts)).astype(int)
            mat_mask = (hrev <= w_start_ts) if scenario.kind == "fixed" else (age_days >= maturity_days)
            r_k, rel_diag = compute_online_reliability(
                matured_probs=hp[mat_mask],
                matured_labels=y_obs_now[mat_mask],
                window_size=ref_cfg.reliability_window_size,
                min_samples=ref_cfg.min_reliability_samples,
                ece_decay_kappa=ref_cfg.ece_decay_kappa,
                min_reliability=ref_cfg.min_reliability,
            )
        else:
            r_k, rel_diag = 0.85, {"recent_ece": float("nan"), "recent_bss": float("nan"), "recent_prior": 0.085}

        r_k_per_commit[idx] = r_k
        matured_prior = rel_diag["recent_prior"] if np.isfinite(rel_diag["recent_prior"]) else 0.085

        for cfg in configs:
            prio = score_commits_with_allocation(
                probs=p_w,
                epistemic_std=unc_w,
                effort=eff_w,
                config=cfg,
                reliability_r=r_k,
                matured_prior=matured_prior,
            )
            prio_arrays[cfg.name][idx] = prio
            m = evaluate_predictions(y_true=y_w, y_prob=p_w, effort=eff_w, priority_score=prio, budgets=budgets)
            win_rows.append(
                {
                    "scenario": scenario.name,
                    "strategy": cfg.name,
                    "display_name": cfg.display_name,
                    "window_id": int(win_id),
                    "window_start": win_iso,
                    "reliability_r_k": round(r_k, 4),
                    **rel_diag,
                    **m,
                }
            )

        hist_p.append(p_w)
        hist_ts.append(ts_w)
        hist_rev.append(rev_w)
        hist_y.append(y_w)

    df_p["reliability_r_k"] = r_k_per_commit
    for name, arr in prio_arrays.items():
        df_p[f"prio_{name}"] = arr

    win_df = pd.DataFrame(win_rows)

    # Identify low-reliability regime (bottom 25% of r_k across windows) to inspect adaptive defense
    r_series = win_df[win_df["strategy"] == configs[0].name][["window_id", "reliability_r_k"]].drop_duplicates()
    r_q25 = float(r_series["reliability_r_k"].quantile(0.25))
    low_rel_wins = set(r_series[r_series["reliability_r_k"] <= r_q25]["window_id"].tolist())

    def _summarize_subset(sub_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for cfg in configs:
            s = sub_df[sub_df["strategy"] == cfg.name]
            out[cfg.name] = {
                "display_name": cfg.display_name,
                "recall_at_10pct": round(float(s["recall_at_10pct"].dropna().mean()), 4),
                "recall_at_20pct": round(float(s["recall_at_20pct"].dropna().mean()), 4),
                "p_opt": round(float(s["p_opt"].dropna().mean()), 4),
                "ifa": round(float(s["ifa"].dropna().mean()), 4),
                "p10_recall_at_20pct": round(float(s["recall_at_20pct"].dropna().quantile(0.10)), 4),
                "p90_ifa": round(float(s["ifa"].dropna().quantile(0.90)), 2),
            }
        return out

    # Paired Wilcoxon tests comparing adaptive strategies vs fixed_uncertainty_overhead and pure_effort_density
    wilcoxon_results: dict[str, Any] = {}
    for adap_name in ("adaptive_effort_fallback", "adaptive_uncertainty_audit"):
        if adap_name not in set(win_df["strategy"]):
            continue
        a_df = win_df[win_df["strategy"] == adap_name].set_index("window_id")
        wilcoxon_results[adap_name] = {}
        for ref_name in ("fixed_uncertainty_overhead", "pure_effort_density"):
            if ref_name not in set(win_df["strategy"]):
                continue
            r_df = win_df[win_df["strategy"] == ref_name].set_index("window_id")
            common = sorted(a_df.index.intersection(r_df.index))
            wilcoxon_results[adap_name][ref_name] = {}
            for metric, higher_better in (("recall_at_20pct", True), ("p_opt", True), ("ifa", False)):
                av = a_df.loc[common, metric].to_numpy(dtype=np.float64)
                rv = r_df.loc[common, metric].to_numpy(dtype=np.float64)
                valid = np.isfinite(av) & np.isfinite(rv)
                diff = (av[valid] - rv[valid]) if higher_better else (rv[valid] - av[valid])
                if len(diff) < 5 or np.allclose(diff, 0.0):
                    pval = 1.0
                else:
                    try:
                        _, pval = wilcoxon(av[valid], rv[valid], zero_method="wilcox", alternative="two-sided")
                        pval = float(pval)
                    except ValueError:
                        pval = 1.0
                wilcoxon_results[adap_name][ref_name][metric] = {
                    "mean_gain": round(float(np.mean(diff)), 5),
                    "win_rate": round(float(np.mean(diff > 1e-12)), 4),
                    "p_value": pval,
                }

    summary = {
        "scenario": scenario.name,
        "prob_col": active_prob_col,
        "reliability_stats": {
            "mean_r_k": round(float(r_series["reliability_r_k"].mean()), 4),
            "min_r_k": round(float(r_series["reliability_r_k"].min()), 4),
            "max_r_k": round(float(r_series["reliability_r_k"].max()), 4),
            "q25_threshold": round(r_q25, 4),
            "n_low_reliability_windows": int(len(low_rel_wins)),
        },
        "overall": _summarize_subset(win_df),
        "low_reliability_regime": _summarize_subset(win_df[win_df["window_id"].isin(low_rel_wins)]),
        "wilcoxon_adaptive_vs": wilcoxon_results,
    }
    return summary, win_df, df_p


def save_phase2_allocation_plot(
    summary: dict[str, Any],
    win_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot (left) Online Reliability r_k Trajectory Over Time and (right) Allocation Strategy Comparison."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Left: Online Reliability r_k & Rolling Matured ECE over 12 years
    first_strat = win_df["strategy"].iloc[0]
    ts_df = win_df[win_df["strategy"] == first_strat].sort_values("window_id")
    dates = pd.to_datetime(ts_df["window_start"])
    q25 = summary["reliability_stats"]["q25_threshold"]

    ax1.plot(dates, ts_df["reliability_r_k"], color="#2b6cb0", linewidth=2.2, label="Online Reliability $r_k$")
    ax1.axhline(q25, color="#c53030", linestyle="--", linewidth=1.4, label=f"Low-Reliability Q25 ({q25:.2f})")
    ax1.fill_between(
        dates,
        0,
        1,
        where=ts_df["reliability_r_k"] <= q25,
        color="#feb2b2",
        alpha=0.35,
        label="Conservative Fallback Active",
    )
    ax1.set_ylim(0.2, 1.02)
    ax1.set_ylabel("Reliability Score $r_k$")
    ax1.set_xlabel("Chronological Window")
    ax1.set_title(f"Online Reliability Trajectory ({summary['scenario']})", fontweight="bold")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(alpha=0.25)

    # Right: Recall@20% vs IFA scatter across allocation strategies
    overall = summary["overall"]
    palette = ["#3182ce", "#2f855a", "#805ad5", "#1a202c", "#dd6b20"]
    markers = ["v", "o", "s", "*", "D"]
    for idx, (s_name, s_info) in enumerate(overall.items()):
        ax2.scatter(
            [s_info["ifa"]],
            [s_info["recall_at_20pct"]],
            s=140 if s_name.startswith("adaptive_") else 95,
            color=palette[idx % len(palette)],
            marker=markers[idx % len(markers)],
            edgecolor="black",
            zorder=8 if s_name.startswith("adaptive_") else 5,
            label=s_info["display_name"],
        )
    ax2.set_xlabel("Mean Initial False Alarms — IFA (Lower is Better ↓)")
    ax2.set_ylabel("Mean Recall@20% Effort (Higher is Better ↑)")
    ax2.set_title(f"Budget Allocation Efficiency ({summary['scenario']})", fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

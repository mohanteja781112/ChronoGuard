"""Contribution 3: ChronoReplay — Chronological Replay Evaluation Protocol Under Label Delay.

Goes beyond static pooled AUC/F1 by measuring real operational code-review value over time:
  1. Cumulative Defects Caught Within Review Budget Over Time (t = 2006 -> 2017):
     Tracks exact cumulative real defects caught under fixed LOC review budgets (10%, 20%),
     plus time-integrated cumulative defect-capture efficiency.
  2. Tail-Risk Stability Across Chronological Windows:
     Worst-decile Recall@20% (10th percentile) and worst-decile IFA (90th percentile).
  3. Drift-Era Stratified Breakdown:
     Evaluates robustness across real historical drift regimes:
       - Era 1 (Surge): 2006-2009 (high defect rates 10.6%-17.4%)
       - Era 2 (Mature): 2010-2014 (7.1%-9.4%)
       - Era 3 (Late): 2015-2017 (3.3%-7.3%)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronoguard.evaluation.metrics import compute_ifa, compute_p_opt, compute_recall_at_effort


def assign_drift_era(window_start_iso: str) -> str:
    """Assign a chronological window to its empirical JIT-Defects4J historical drift era."""
    year = int(str(window_start_iso)[:4])
    if year <= 2009:
        return "2006-2009 (Surge)"
    if year <= 2014:
        return "2010-2014 (Mature)"
    return "2015-2017 (Late)"


def evaluate_chronoreplay_protocol(
    enriched_preds_df: pd.DataFrame,
    strategy_prio_cols: dict[str, str],
    budget_pct: float = 0.20,
    scenario_name: str = "delay_90d",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run the formalized ChronoReplay longitudinal budget-capture protocol.

    Args:
        enriched_preds_df: Per-commit chronological stream DataFrame containing `window_id`,
            `timestamp_unix`, `y_true`, `effort_loc`, and one priority column per strategy.
        strategy_prio_cols: Mapping `{strategy_label: priority_column_name}`.
        budget_pct: Review effort budget fraction (e.g., 0.20 = 20% of LOC per window).

    Returns:
        protocol_summary: Cumulative bugs caught, cumulative capture rate, tail-risk (p10/p90),
            and era-stratified breakdown.
        cumulative_df: Per-(strategy, window) cumulative bugs caught over time.
        era_df: Per-(strategy, drift_era) stratified metrics table.
    """
    cum_rows: list[dict[str, Any]] = []

    for strat_label, prio_col in strategy_prio_cols.items():
        if prio_col not in enriched_preds_df.columns:
            continue
        cum_caught = 0
        cum_total = 0
        cum_ifa = 0.0

        for win_id, grp in enriched_preds_df.groupby("window_id", sort=True):
            y = grp["y_true"].to_numpy(dtype=int)
            eff = np.maximum(grp["effort_loc"].to_numpy(dtype=np.float64), 1.0)
            prio = grp[prio_col].to_numpy(dtype=np.float64)
            w_start_ts = float(grp["timestamp_unix"].min())
            w_iso = pd.Timestamp(w_start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")

            n_bugs_win = int(y.sum())
            res_b = compute_recall_at_effort(y, eff, prio, budget_pct=budget_pct)
            bugs_caught_win = int(round(res_b["recall"] * n_bugs_win)) if n_bugs_win > 0 else 0
            p_opt_win = compute_p_opt(y, eff, prio)
            ifa_win = compute_ifa(y, prio, eff)

            cum_caught += bugs_caught_win
            cum_total += n_bugs_win
            if np.isfinite(ifa_win):
                cum_ifa += float(ifa_win)

            cum_rows.append(
                {
                    "scenario": scenario_name,
                    "strategy": strat_label,
                    "window_id": int(win_id),
                    "window_start": w_iso,
                    "drift_era": assign_drift_era(w_iso),
                    "window_bugs": n_bugs_win,
                    "window_bugs_caught": bugs_caught_win,
                    "window_recall_at_budget": res_b["recall"],
                    "window_p_opt": p_opt_win,
                    "window_ifa": ifa_win,
                    "cum_total_bugs": cum_total,
                    "cum_bugs_caught": cum_caught,
                    "cum_capture_rate": float(cum_caught / cum_total) if cum_total > 0 else float("nan"),
                    "cum_initial_false_alarms": round(cum_ifa, 2),
                }
            )

    cumulative_df = pd.DataFrame(cum_rows)
    if len(cumulative_df) == 0:
        raise ValueError("No valid strategy columns found in enriched_preds_df.")

    # Era-stratified summary
    era_rows: list[dict[str, Any]] = []
    for (strat_label, era), grp in cumulative_df.groupby(["strategy", "drift_era"], sort=False):
        era_rows.append(
            {
                "strategy": strat_label,
                "drift_era": era,
                "n_windows": int(len(grp)),
                "era_total_bugs": int(grp["window_bugs"].sum()),
                "era_bugs_caught": int(grp["window_bugs_caught"].sum()),
                "era_recall_at_budget": round(float(grp["window_recall_at_budget"].dropna().mean()), 4),
                "era_p_opt": round(float(grp["window_p_opt"].dropna().mean()), 4),
                "era_ifa": round(float(grp["window_ifa"].dropna().mean()), 2),
            }
        )
    era_df = pd.DataFrame(era_rows)

    # Headline ChronoReplay protocol summary per strategy
    strat_summary: dict[str, Any] = {}
    for strat_label, grp in cumulative_df.groupby("strategy", sort=False):
        last = grp.iloc[-1]
        rec_vals = grp["window_recall_at_budget"].dropna()
        ifa_vals = grp["window_ifa"].dropna()
        popt_vals = grp["window_p_opt"].dropna()
        strat_summary[strat_label] = {
            "total_stream_bugs": int(last["cum_total_bugs"]),
            "total_bugs_caught_at_budget": int(last["cum_bugs_caught"]),
            "overall_cumulative_capture_rate": round(float(last["cum_capture_rate"]), 4),
            "mean_window_recall": round(float(rec_vals.mean()), 4),
            "p10_worst_window_recall": round(float(rec_vals.quantile(0.10)), 4),
            "mean_p_opt": round(float(popt_vals.mean()), 4),
            "mean_ifa": round(float(ifa_vals.mean()), 2),
            "p90_worst_window_ifa": round(float(ifa_vals.quantile(0.90)), 2),
            "total_cumulative_ifa_across_stream": round(float(last["cum_initial_false_alarms"]), 1),
        }

    protocol_summary = {
        "scenario": scenario_name,
        "budget_pct": budget_pct,
        "strategies": strat_summary,
    }
    return protocol_summary, cumulative_df, era_df


def save_chronoreplay_protocol_plot(
    cumulative_df: pd.DataFrame,
    era_df: pd.DataFrame,
    out_path: str | Path,
    budget_pct: float = 0.20,
) -> Path:
    """Plot ChronoReplay hero figure: Cumulative Defects Caught Over Time + Drift-Era Stability."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    pct_lbl = int(round(budget_pct * 100))

    strategies = list(cumulative_df["strategy"].unique())
    palette = ["#3182ce", "#2f855a", "#805ad5", "#1a202c", "#dd6b20"]
    styles = [":", "--", "-.", "-", "-"]

    # Plot Oracle ceiling (100% of bugs) on left panel
    ref_grp = cumulative_df[cumulative_df["strategy"] == strategies[0]].sort_values("window_id")
    dates = pd.to_datetime(ref_grp["window_start"])
    ax1.plot(dates, ref_grp["cum_total_bugs"], color="#a0aec0", linestyle=":", linewidth=1.6, label="All Bugs (Oracle 100%)")

    for idx, strat in enumerate(strategies):
        g = cumulative_df[cumulative_df["strategy"] == strat].sort_values("window_id")
        lw = 2.6 if "Adaptive" in strat else 1.8
        ax1.plot(
            pd.to_datetime(g["window_start"]),
            g["cum_bugs_caught"],
            color=palette[idx % len(palette)],
            linestyle=styles[idx % len(styles)],
            linewidth=lw,
            label=f"{strat} ({int(g.iloc[-1]['cum_bugs_caught'])} bugs)",
        )

    ax1.set_title(f"ChronoReplay: Cumulative Defects Caught Within {pct_lbl}% LOC Budget", fontweight="bold")
    ax1.set_xlabel("Chronological Timeline (2006–2017)")
    ax1.set_ylabel("Cumulative Real Defects Caught")
    ax1.legend(fontsize=7.8, loc="upper left")
    ax1.grid(alpha=0.25)

    # Right panel: Drift-Era stratified mean IFA (lower is better!)
    eras = [e for e in ("2006-2009 (Surge)", "2010-2014 (Mature)", "2015-2017 (Late)") if e in set(era_df["drift_era"])]
    xs = np.arange(len(eras))
    width = 0.8 / max(len(strategies), 1)
    for idx, strat in enumerate(strategies):
        sub = era_df[era_df["strategy"] == strat].set_index("drift_era")
        vals = [float(sub.loc[e, "era_ifa"]) if e in sub.index else 0.0 for e in eras]
        offset = (idx - (len(strategies) - 1) / 2.0) * width
        ax2.bar(xs + offset, vals, width=width, color=palette[idx % len(palette)], alpha=0.9, label=strat)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(eras, fontsize=9)
    ax2.set_ylabel("Mean Initial False Alarms — IFA (↓)")
    ax2.set_title("Drift-Era Robustness Across Historical Regimes", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

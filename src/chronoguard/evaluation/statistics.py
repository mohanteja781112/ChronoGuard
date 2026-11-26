"""Non-parametric statistical significance testing (Wilcoxon + Holm + Cliff's delta) and LaTeX tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HIGHER_IS_BETTER: dict[str, bool] = {
    "roc_auc": True,
    "pr_auc": True,
    "f1_at_05": True,
    "recall_at_5pct": True,
    "recall_at_10pct": True,
    "recall_at_20pct": True,
    "recall_at_30pct": True,
    "p_opt": True,
    "ifa": False,
    "brier": False,
    "ece": False,
    "log_loss": False,
}


def compute_cliffs_delta(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> tuple[float, str]:
    """Compute Cliff's delta non-parametric effect size P(X > Y) - P(X < Y) and Romano (2006) magnitude."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan"), "undefined"

    diff = a[:, None] - b[None, :]
    n_gt = float(np.sum(diff > 0))
    n_lt = float(np.sum(diff < 0))
    delta = (n_gt - n_lt) / float(len(a) * len(b))

    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return float(delta), mag


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (1.0 if not np.isfinite(kv[1]) else kv[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if not np.isfinite(p):
            adjusted[orig_idx] = float("nan")
            continue
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def significance_stars(p_val: float) -> str:
    """Return standard publication significance stars."""
    if not np.isfinite(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def run_paired_significance_suite(
    cg_windows_df: pd.DataFrame,
    baseline_windows_df: pd.DataFrame,
    compare_baselines: Sequence[str] = (
        "periodic_multimodal_lgbm_effort_rank",
        "naive_unverified_multimodal_lgbm",
        "periodic_kamei_lgbm",
    ),
    metrics: Sequence[str] = ("roc_auc", "pr_auc", "recall_at_20pct", "p_opt", "ifa", "brier", "ece"),
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank + Cliff's delta across matched chronological windows."""
    scenarios = sorted(
        set(cg_windows_df["scenario"].unique()).intersection(set(baseline_windows_df["scenario"].unique()))
    )
    rows: list[dict[str, Any]] = []

    for sc in scenarios:
        cg_sc = cg_windows_df[cg_windows_df["scenario"] == sc].set_index("window_id")
        for b_name in compare_baselines:
            b_sc = baseline_windows_df[
                (baseline_windows_df["scenario"] == sc) & (baseline_windows_df["baseline"] == b_name)
            ].set_index("window_id")
            common_wins = sorted(cg_sc.index.intersection(b_sc.index))
            if len(common_wins) < 5:
                continue

            for metric in metrics:
                if metric not in cg_sc.columns or metric not in b_sc.columns:
                    continue
                x = pd.to_numeric(cg_sc.loc[common_wins, metric], errors="coerce").to_numpy(dtype=np.float64)
                y = pd.to_numeric(b_sc.loc[common_wins, metric], errors="coerce").to_numpy(dtype=np.float64)
                valid = np.isfinite(x) & np.isfinite(y)
                xv, yv = x[valid], y[valid]
                if len(xv) < 5:
                    continue

                higher_better = HIGHER_IS_BETTER.get(metric, True)
                # Orientation: positive `improvement` always means ChronoGuard is better
                improvement = (xv - yv) if higher_better else (yv - xv)

                if np.allclose(improvement, 0.0):
                    p_raw = 1.0
                else:
                    try:
                        _, p_raw = wilcoxon(xv, yv, zero_method="wilcox", alternative="two-sided")
                        p_raw = float(p_raw)
                    except ValueError:
                        p_raw = 1.0

                delta_signed, mag = compute_cliffs_delta(xv if higher_better else -xv, yv if higher_better else -yv)
                wins = int(np.sum(improvement > 1e-12))
                losses = int(np.sum(improvement < -1e-12))
                ties = int(len(improvement) - wins - losses)

                rows.append(
                    {
                        "scenario": sc,
                        "baseline": b_name,
                        "metric": metric,
                        "n_windows": int(len(xv)),
                        "cg_mean": round(float(np.mean(xv)), 4),
                        "baseline_mean": round(float(np.mean(yv)), 4),
                        "mean_gain": round(float(np.mean(improvement)), 4),
                        "p_value_raw": p_raw,
                        "cliffs_delta": round(float(delta_signed), 4),
                        "effect_magnitude": mag,
                        "cg_wins": wins,
                        "ties": ties,
                        "cg_losses": losses,
                        "win_rate": round(float(wins / max(len(xv), 1)), 4),
                    }
                )

    res_df = pd.DataFrame(rows)
    if len(res_df) == 0:
        return res_df

    # Holm-Bonferroni correction per (scenario, baseline) family across tested metrics
    res_df["p_value_holm"] = np.nan
    for (sc, b_name), grp in res_df.groupby(["scenario", "baseline"]):
        adj = holm_bonferroni_adjust(grp["p_value_raw"].tolist())
        res_df.loc[grp.index, "p_value_holm"] = adj
    res_df["sig"] = res_df["p_value_holm"].map(significance_stars)
    return res_df


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def export_main_comparison_latex(
    cg_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    sig_df: pd.DataFrame | None,
    out_path: str | Path,
) -> Path:
    """Export Table 1 (Main ChronoGuard vs. Baselines across all delay regimes) as publication LaTeX."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sc_order = [s for s in cg_summary["scenarios"] if s in baseline_summary["scenarios"]]
    models_order = [
        ("static_multimodal_lgbm", "Static Multimodal (LGBM)"),
        ("periodic_kamei_lgbm", "Periodic Kamei (LGBM)"),
        ("periodic_multimodal_lgbm_naive_rank", "Periodic MM (Naive Rank)"),
        ("naive_unverified_multimodal_lgbm", "Naive-Unverified MM (LGBM)"),
        ("periodic_multimodal_lgbm_effort_rank", "Periodic MM (Effort Rank)"),
        ("CHRONOGUARD", r"\textbf{ChronoGuard (Ours)}"),
    ]
    cols = [
        ("roc_auc", "ROC-AUC", True),
        ("pr_auc", "PR-AUC", True),
        ("recall_at_20pct", r"R@20\%", True),
        ("p_opt", r"$P_{\text{opt}}$", True),
        ("ifa", r"IFA $\downarrow$", False),
        ("brier", r"Brier $\downarrow$", False),
        ("ece", r"ECE $\downarrow$", False),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Chronological JIT Defect Prediction Performance Across Verification-Latency Regimes (Mean over 48 Quarterly Windows, 2006--2017). Best per scenario in \textbf{bold}. Stars denote Holm-corrected Wilcoxon significance of ChronoGuard vs.\ Periodic MM (Effort Rank): $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
        r"\label{tab:main_comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Delay & Method & ROC-AUC & PR-AUC & R@20\% & $P_{\text{opt}}$ & IFA $\downarrow$ & Brier $\downarrow$ & ECE $\downarrow$ \\",
        r"\midrule",
    ]

    for sc_idx, sc in enumerate(sc_order):
        sc_label = "Empirical" if sc == "delay_empirical" else f"{int(cg_summary['scenarios'][sc]['delay_days'])}d"

        # Collect values per model to find column-wise best
        sc_vals: dict[str, dict[str, float]] = {}
        for m_key, _ in models_order:
            if m_key == "CHRONOGUARD":
                m_dict = cg_summary["scenarios"][sc]["window_mean_std"]
            else:
                m_dict = baseline_summary["scenarios"][sc]["baselines"][m_key]["window_mean_std"]
            sc_vals[m_key] = {ck: float(m_dict[ck]["mean"]) for ck, _, _ in cols}

        best_per_col: dict[str, float] = {}
        for ck, _, hi in cols:
            vals = [sc_vals[m_key][ck] for m_key, _ in models_order]
            best_per_col[ck] = max(vals) if hi else min(vals)

        for r_idx, (m_key, m_label) in enumerate(models_order):
            prefix = sc_label if r_idx == 0 else ""
            formatted_cells = []
            for ck, _, _ in cols:
                v = sc_vals[m_key][ck]
                fmt = f"{v:.2f}" if ck == "ifa" else f"{v:.4f}"
                if abs(v - best_per_col[ck]) < 1e-6:
                    fmt = rf"\textbf{{{fmt}}}"
                if m_key == "CHRONOGUARD" and sig_df is not None and len(sig_df) > 0:
                    sub = sig_df[
                        (sig_df["scenario"] == sc)
                        & (sig_df["baseline"] == "periodic_multimodal_lgbm_effort_rank")
                        & (sig_df["metric"] == ck)
                    ]
                    if len(sub) == 1:
                        st = str(sub.iloc[0]["sig"])
                        if st in ("*", "**", "***"):
                            fmt = f"{fmt}$^{{{st}}}$"
                formatted_cells.append(fmt)
            lines.append(f"{prefix} & {m_label} & " + " & ".join(formatted_cells) + r" \\")

        if sc_idx < len(sc_order) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_statistical_tests_latex(sig_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Export Table 2 (Wilcoxon Holm-corrected p-values and Cliff's delta) as publication LaTeX."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    target_metrics = ("pr_auc", "p_opt", "ifa", "ece")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Paired Wilcoxon Signed-Rank Tests (Holm-Corrected $p$-values) and Cliff's $\delta$ Effect Sizes Across 48 Chronological Windows (ChronoGuard vs.\ Top Baselines). Positive $\delta$ favors ChronoGuard.}",
        r"\label{tab:stat_tests}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Delay & Baseline & \multicolumn{2}{c}{PR-AUC} & \multicolumn{2}{c}{$P_{\text{opt}}$} & \multicolumn{2}{c}{IFA $\downarrow$} & \multicolumn{2}{c}{ECE $\downarrow$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r" & & $p_{\text{Holm}}$ & $\delta$ & $p_{\text{Holm}}$ & $\delta$ & $p_{\text{Holm}}$ & $\delta$ & $p_{\text{Holm}}$ & $\delta$ \\",
        r"\midrule",
    ]

    for (sc, b_name), grp in sig_df.groupby(["scenario", "baseline"], sort=False):
        sc_lbl = "Empirical" if sc == "delay_empirical" else _latex_escape(sc.replace("delay_", ""))
        b_lbl = _latex_escape(b_name)
        cells = []
        for m in target_metrics:
            sub = grp[grp["metric"] == m]
            if len(sub) == 0:
                cells.extend(["--", "--"])
            else:
                row = sub.iloc[0]
                p = float(row["p_value_holm"])
                p_str = r"$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"
                d_str = f"{float(row['cliffs_delta']):+.2f} ({row['effect_magnitude'][0].upper()})"
                cells.extend([p_str, d_str])
        lines.append(f"{sc_lbl} & {b_lbl} & " + " & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_ablation_latex(ablation_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Export Table 3 (ChronoGuard Pillar Ablation Study) as publication LaTeX."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Ablation Study of ChronoGuard Pillars (Mean Across 48 Chronological Windows). Each row removes one architectural component from the full ChronoGuard framework.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Scenario & Variant & ROC-AUC & PR-AUC & R@20\% & $P_{\text{opt}}$ & IFA $\downarrow$ & Brier $\downarrow$ & ECE $\downarrow$ \\",
        r"\midrule",
    ]

    for _, row in ablation_df.iterrows():
        sc_lbl = "Empirical" if row["scenario"] == "delay_empirical" else _latex_escape(str(row["scenario"]).replace("delay_", ""))
        v_lbl = _latex_escape(str(row["display_name"]))
        if row["variant"] == "chronoguard_full":
            v_lbl = rf"\textbf{{{v_lbl}}}"
        lines.append(
            f"{sc_lbl} & {v_lbl} & {row['roc_auc']:.4f} & {row['pr_auc']:.4f} & "
            f"{row['recall_at_20pct']:.4f} & {row['p_opt']:.4f} & {row['ifa']:.2f} & "
            f"{row['brier']:.4f} & {row['ece']:.4f} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

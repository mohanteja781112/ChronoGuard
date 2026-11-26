"""Step 5: Pillar ablation runner, instant Pareto sensitivity sweep, and longitudinal plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronoguard.evaluation.metrics import evaluate_predictions
from chronoguard.models.chronoguard import (
    ChronoGuardConfig,
    compute_uncertainty_guided_utility,
    run_chronoguard_scenario,
)
from chronoguard.simulation.delayed_stream import DelayScenario, SimulationConfig


def evaluate_posthoc_ranking_variant(
    commit_preds_df: pd.DataFrame,
    scenario_name: str,
    variant_name: str,
    display_name: str,
    use_calibrated_prob: bool = True,
    lambda_uncertainty: float = 0.50,
    overhead_c0: float = 15.0,
    effort_alpha: float = 1.0,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
) -> dict[str, Any]:
    """Evaluate a calibration/ranking ablation instantaneously on saved per-commit predictions."""
    prob_col = "p_cal" if use_calibrated_prob else "p_raw"
    win_rows: list[dict[str, float]] = []

    for _, grp in commit_preds_df.groupby("window_id", sort=True):
        y = grp["y_true"].to_numpy(dtype=int)
        p = grp[prob_col].to_numpy(dtype=np.float64)
        eff = grp["effort_loc"].to_numpy(dtype=np.float64)
        unc = grp["epistemic_std"].to_numpy(dtype=np.float64)

        prio = compute_uncertainty_guided_utility(
            calibrated_probs=p,
            epistemic_std=unc,
            effort=eff,
            lambda_uncertainty=lambda_uncertainty,
            overhead_c0=overhead_c0,
            effort_alpha=effort_alpha,
        )
        win_rows.append(
            evaluate_predictions(y_true=y, y_prob=p, effort=eff, priority_score=prio, budgets=budgets)
        )

    wdf = pd.DataFrame(win_rows)
    out: dict[str, Any] = {
        "scenario": scenario_name,
        "variant": variant_name,
        "display_name": display_name,
        "use_calibrated_prob": use_calibrated_prob,
        "lambda_uncertainty": lambda_uncertainty,
        "overhead_c0": overhead_c0,
        "effort_alpha": effort_alpha,
    }
    for col in (
        "roc_auc",
        "pr_auc",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_20pct",
        "recall_at_30pct",
        "p_opt",
        "ifa",
        "brier",
        "ece",
    ):
        if col in wdf.columns:
            vals = pd.to_numeric(wdf[col], errors="coerce").dropna()
            out[col] = round(float(vals.mean()), 4) if len(vals) > 0 else float("nan")
    return out


def run_pareto_sensitivity_sweep(
    commit_preds_df: pd.DataFrame,
    scenario_name: str = "delay_90d",
    c0_values: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0),
    lambda_values: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    budgets: Sequence[float] = (0.10, 0.20),
) -> pd.DataFrame:
    """Instant 2D sweep of overhead c_0 and uncertainty aversion lambda over saved commit predictions."""
    rows: list[dict[str, Any]] = []
    for lam in lambda_values:
        for c0 in c0_values:
            res = evaluate_posthoc_ranking_variant(
                commit_preds_df=commit_preds_df,
                scenario_name=scenario_name,
                variant_name=f"c0_{int(c0)}_lam_{lam:.2f}",
                display_name=f"c0={c0:g}, λ={lam:.2f}",
                use_calibrated_prob=True,
                lambda_uncertainty=lam,
                overhead_c0=c0,
                effort_alpha=1.0,
                budgets=budgets,
            )
            rows.append(res)
    return pd.DataFrame(rows)


def build_training_ablation_configs() -> list[ChronoGuardConfig]:
    """Define the 3 training-time pillar ablations (re-fit required)."""
    return [
        ChronoGuardConfig(
            name="ablation_no_ensemble_lgbm_only",
            display_name="w/o Heterogeneous Ensemble (LGBM only)",
            ensemble_members=("lightgbm",),
            member_weights=(1.0,),
            lambda_uncertainty=0.0,  # Single model has sigma=0
        ),
        ChronoGuardConfig(
            name="ablation_no_recency",
            display_name="w/o Recency Decay Weighting",
            use_recency_weighting=False,
        ),
        ChronoGuardConfig(
            name="ablation_no_survival_pending",
            display_name="w/o Survival Pending Weighting",
            use_survival_pending_weighting=False,
        ),
    ]


def run_step5_ablation_suite(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    kamei_features: Sequence[str],
    scenarios: Sequence[DelayScenario],
    full_commit_preds: dict[str, pd.DataFrame],
    sim_config: SimulationConfig,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    seed: int = 42,
    checkpoint_dir: str | Path | None = None,
    force_rerun: bool = False,
    use_sklearn_fallback: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run both instant post-hoc ablations (calibration/ranking) and checkpointed training ablations."""
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    training_variants = build_training_ablation_configs()
    rows: list[dict[str, Any]] = []

    for sc in scenarios:
        if sc.name in full_commit_preds:
            c_df = full_commit_preds[sc.name]
            # 1. Full ChronoGuard + 4 instant post-hoc pillar ablations (zero retraining!)
            posthoc_specs = [
                ("chronoguard_full", "ChronoGuard (Full)", True, 0.50, 15.0),
                ("ablation_no_calibration", "w/o Rolling Calibration (Raw Ensemble)", False, 0.50, 15.0),
                ("ablation_no_uncertainty", "w/o Uncertainty Penalty (λ=0)", True, 0.0, 15.0),
                ("ablation_no_overhead_c0", "w/o Review Overhead c0 (c0=0)", True, 0.50, 0.0),
                ("ablation_pure_effort_rank", "w/o Uncertainty & Overhead (p/LOC)", True, 0.0, 0.0),
            ]
            for v_name, d_name, use_cal, lam, c0 in posthoc_specs:
                res = evaluate_posthoc_ranking_variant(
                    commit_preds_df=c_df,
                    scenario_name=sc.name,
                    variant_name=v_name,
                    display_name=d_name,
                    use_calibrated_prob=use_cal,
                    lambda_uncertainty=lam,
                    overhead_c0=c0,
                    budgets=budgets,
                )
                rows.append(res)
                if verbose:
                    print(
                        f"  [{sc.name:15s}] {d_name:40s} | "
                        f"PR={res['pr_auc']:.4f}, R@20%={res['recall_at_20pct']:.4f}, "
                        f"P_opt={res['p_opt']:.4f}, IFA={res['ifa']:.2f}, ECE={res['ece']:.4f}"
                    )

        # 2. Training-time pillar ablations (auto-checkpointed per variant & scenario)
        for v_cfg in training_variants:
            ckpt_file = ckpt_root / f"{v_cfg.name}_{sc.name}_seed{seed}.json" if ckpt_root else None
            if ckpt_file is not None and ckpt_file.exists() and not force_rerun:
                row = json.loads(ckpt_file.read_text(encoding="utf-8"))
                tag = "(cached)"
            else:
                sc_report, _, _ = run_chronoguard_scenario(
                    df=df,
                    embeddings=embeddings,
                    kamei_features=kamei_features,
                    scenario=sc,
                    cg_cfg=v_cfg,
                    sim_config=sim_config,
                    budgets=budgets,
                    seed=seed,
                    use_sklearn_fallback=use_sklearn_fallback,
                    return_commit_predictions=False,
                )
                m = sc_report["window_mean_std"]
                row = {
                    "scenario": sc.name,
                    "variant": v_cfg.name,
                    "display_name": v_cfg.display_name,
                    "roc_auc": m["roc_auc"]["mean"],
                    "pr_auc": m["pr_auc"]["mean"],
                    "recall_at_5pct": m["recall_at_5pct"]["mean"] if "recall_at_5pct" in m else np.nan,
                    "recall_at_10pct": m["recall_at_10pct"]["mean"] if "recall_at_10pct" in m else np.nan,
                    "recall_at_20pct": m["recall_at_20pct"]["mean"],
                    "recall_at_30pct": m["recall_at_30pct"]["mean"] if "recall_at_30pct" in m else np.nan,
                    "p_opt": m["p_opt"]["mean"],
                    "ifa": m["ifa"]["mean"],
                    "brier": m["brier"]["mean"],
                    "ece": m["ece"]["mean"],
                }
                if ckpt_file is not None:
                    ckpt_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
                tag = f"({sc_report['elapsed_seconds']:.1f}s)"

            rows.append(row)
            if verbose:
                print(
                    f"  [{sc.name:15s}] {v_cfg.display_name:40s} {tag} | "
                    f"PR={row['pr_auc']:.4f}, R@20%={row['recall_at_20pct']:.4f}, "
                    f"P_opt={row['p_opt']:.4f}, IFA={row['ifa']:.2f}, ECE={row['ece']:.4f}"
                )

    return pd.DataFrame(rows)


def save_pareto_frontier_plot(
    pareto_df: pd.DataFrame,
    out_path: str | Path,
    baseline_points: dict[str, tuple[float, float, float]] | None = None,
    scenario_label: str = "delay_90d",
) -> Path:
    """Plot the IFA vs. Recall@20% and IFA vs. P_opt Pareto frontiers across (c_0, lambda)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    lambdas = sorted(pareto_df["lambda_uncertainty"].unique())
    cmap = plt.get_cmap("viridis")

    for idx, lam in enumerate(lambdas):
        sub = pareto_df[pareto_df["lambda_uncertainty"] == lam].sort_values("overhead_c0")
        color = cmap(idx / max(len(lambdas) - 1, 1))
        ax1.plot(sub["ifa"], sub["recall_at_20pct"], marker="o", linewidth=2.0, color=color, label=f"λ = {lam:.2f}")
        ax2.plot(sub["ifa"], sub["p_opt"], marker="o", linewidth=2.0, color=color, label=f"λ = {lam:.2f}")

        if abs(lam - 0.50) < 1e-6:
            for _, r in sub.iterrows():
                if r["overhead_c0"] in (0.0, 5.0, 15.0, 40.0):
                    ax1.annotate(
                        f"c0={int(r['overhead_c0'])}",
                        (r["ifa"], r["recall_at_20pct"]),
                        textcoords="offset points",
                        xytext=(4, 5),
                        fontsize=8,
                    )

    if baseline_points:
        b_colors = {"Periodic MM (Effort)": "#2f855a", "Naive-Unverified MM": "#c53030", "Periodic MM (Naive)": "#3182ce"}
        for b_label, (b_ifa, b_r20, b_popt) in baseline_points.items():
            col = b_colors.get(b_label, "#4a5568")
            ax1.scatter([b_ifa], [b_r20], marker="X", s=110, color=col, edgecolor="black", zorder=10, label=b_label)
            ax2.scatter([b_ifa], [b_popt], marker="X", s=110, color=col, edgecolor="black", zorder=10, label=b_label)

    ax1.set_xlabel("Initial False Alarms — IFA (Lower is Better ↓)")
    ax1.set_ylabel("Mean Recall@20% Effort (Higher ↑)")
    ax1.set_title(f"Pareto Frontier: IFA vs. Recall@20% ({scenario_label})")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="lower right")

    ax2.set_xlabel("Initial False Alarms — IFA (Lower is Better ↓)")
    ax2.set_ylabel("Mean Effort-Aware P_opt (Higher ↑)")
    ax2.set_title(f"Pareto Frontier: IFA vs. P_opt ({scenario_label})")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_ablation_bar_plot(
    ablation_df: pd.DataFrame,
    out_path: str | Path,
    scenario_name: str = "delay_90d",
) -> Path:
    """Plot a 4-panel horizontal comparison of ChronoGuard vs. all ablated variants."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sub = ablation_df[ablation_df["scenario"] == scenario_name].copy()
    if len(sub) == 0:
        sub = ablation_df.copy()

    labels = sub["display_name"].tolist()
    y_pos = np.arange(len(labels))
    colors = ["#1a202c" if v == "chronoguard_full" else "#4299e1" for v in sub["variant"]]

    panels = [
        ("pr_auc", "PR-AUC (↑)"),
        ("p_opt", "P_opt (↑)"),
        ("ifa", "IFA (↓)"),
        ("ece", "ECE (↓)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), sharey=True)
    for ax, (col, title) in zip(axes, panels):
        vals = sub[col].to_numpy(dtype=float)
        ax.barh(y_pos, vals, color=colors, alpha=0.9)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}" if col != "ifa" else f" {v:.1f}", va="center", fontsize=8)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"ChronoGuard Pillar Ablation Study ({scenario_name})", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_longitudinal_drift_plot(
    cg_windows_df: pd.DataFrame,
    baseline_windows_df: pd.DataFrame,
    out_path: str | Path,
    scenario_name: str = "delay_90d",
) -> Path:
    """Plot rolling 4-window (1-year) smoothed PR-AUC and ECE from 2006 to 2017."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cg_sc = cg_windows_df[cg_windows_df["scenario"] == scenario_name].sort_values("window_id")
    b_eff = baseline_windows_df[
        (baseline_windows_df["scenario"] == scenario_name)
        & (baseline_windows_df["baseline"] == "periodic_multimodal_lgbm_effort_rank")
    ].sort_values("window_id")
    b_nv = baseline_windows_df[
        (baseline_windows_df["scenario"] == scenario_name)
        & (baseline_windows_df["baseline"] == "naive_unverified_multimodal_lgbm")
    ].sort_values("window_id")

    x_dates = pd.to_datetime(cg_sc["window_start"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.6), sharex=True)

    for df_sub, lbl, col, ls, lw in (
        (b_nv, "Naive-Unverified MM (LGBM)", "#c53030", ":", 1.8),
        (b_eff, "Periodic MM (Effort Rank)", "#2f855a", "--", 2.0),
        (cg_sc, "ChronoGuard (Full)", "#1a202c", "-", 2.6),
    ):
        if len(df_sub) == 0:
            continue
        xd = pd.to_datetime(df_sub["window_start"])
        ax1.plot(xd, df_sub["pr_auc"].rolling(4, min_periods=1).mean(), label=lbl, color=col, linestyle=ls, linewidth=lw)
        ax2.plot(xd, df_sub["ece"].rolling(4, min_periods=1).mean(), label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax1.set_ylabel("4-Quarter Rolling PR-AUC (↑)")
    ax1.set_title(f"Longitudinal Performance Over 12 Years of Project Evolution ({scenario_name})")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.set_ylabel("4-Quarter Rolling ECE (↓)")
    ax2.set_xlabel("Chronological Evaluation Window Start")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

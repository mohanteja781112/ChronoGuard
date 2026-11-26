"""Step 3 chronological delayed-feedback baseline suite, runner, and diagnostic plots."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chronoguard.evaluation.metrics import evaluate_predictions
from chronoguard.features.semantic import fit_chronological_pca
from chronoguard.simulation.delayed_stream import (
    ChronologicalWindow,
    DelayScenario,
    SimulationConfig,
    assign_label_reveal_timestamps,
    build_chronological_windows,
    build_standard_delay_scenarios,
    extract_unix_timestamps,
    get_observed_training_data,
)


@dataclass(frozen=True)
class BaselineSpec:
    """Declarative specification for a Step 3 baseline model."""

    name: str
    display_name: str
    feature_set: Literal["kamei", "multimodal"]
    learner: Literal["lr", "lgbm"]
    update_mode: Literal["warmup_only", "matured_only", "naive_unverified"]
    ranking_mode: Literal["probability", "effort_density"]


DEFAULT_BASELINES: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        name="static_kamei_lr",
        display_name="Static Kamei (LR)",
        feature_set="kamei",
        learner="lr",
        update_mode="warmup_only",
        ranking_mode="probability",
    ),
    BaselineSpec(
        name="static_multimodal_lgbm",
        display_name="Static Multimodal (LGBM)",
        feature_set="multimodal",
        learner="lgbm",
        update_mode="warmup_only",
        ranking_mode="effort_density",
    ),
    BaselineSpec(
        name="periodic_kamei_lgbm",
        display_name="Periodic Kamei (LGBM, Effort)",
        feature_set="kamei",
        learner="lgbm",
        update_mode="matured_only",
        ranking_mode="effort_density",
    ),
    BaselineSpec(
        name="periodic_multimodal_lgbm_naive_rank",
        display_name="Periodic Multimodal (LGBM, Naive Rank)",
        feature_set="multimodal",
        learner="lgbm",
        update_mode="matured_only",
        ranking_mode="probability",
    ),
    BaselineSpec(
        name="periodic_multimodal_lgbm_effort_rank",
        display_name="Periodic Multimodal (LGBM, Effort)",
        feature_set="multimodal",
        learner="lgbm",
        update_mode="matured_only",
        ranking_mode="effort_density",
    ),
    BaselineSpec(
        name="naive_unverified_multimodal_lgbm",
        display_name="Naive-Unverified Multimodal (LGBM)",
        feature_set="multimodal",
        learner="lgbm",
        update_mode="naive_unverified",
        ranking_mode="effort_density",
    ),
)


def _fit_and_predict_proba(
    learner: Literal["lr", "lgbm"],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    seed: int = 42,
    use_sklearn_fallback: bool = False,
) -> np.ndarray:
    """Fit a binary classifier strictly on `(x_train, y_train)` and predict probabilities on `x_eval`."""
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    if n_pos == 0:
        return np.full(len(x_eval), 1e-4, dtype=np.float64)
    if n_neg == 0:
        return np.full(len(x_eval), 1.0 - 1e-4, dtype=np.float64)

    if learner == "lr":
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_train)
        x_ev = scaler.transform(x_eval)
        clf = LogisticRegression(
            max_iter=1000,
            C=0.5,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_tr, y_train)
        return clf.predict_proba(x_ev)[:, 1].astype(np.float64)

    if learner == "lgbm":
        if not use_sklearn_fallback:
            try:
                import lightgbm as lgb

                # Mild class reweighting (sqrt imbalance) prevents severe calibration explosion
                # while still improving rare-class recall; exact calibration is addressed in Step 4.
                scale_pos = float(np.sqrt(max(n_neg / max(n_pos, 1), 1.0)))
                clf = lgb.LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_samples=20,
                    scale_pos_weight=scale_pos,
                    random_state=seed,
                    n_jobs=-1,
                    verbosity=-1,
                )
                clf.fit(x_train, y_train)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="X does not have valid feature names",
                        category=UserWarning,
                    )
                    return clf.predict_proba(x_eval)[:, 1].astype(np.float64)
            except ImportError:
                pass

        clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        return clf.predict_proba(x_eval)[:, 1].astype(np.float64)

    raise ValueError(f"Unsupported learner: {learner}")


def _priority_from_prob(
    y_prob: np.ndarray,
    effort: np.ndarray,
    ranking_mode: Literal["probability", "effort_density"],
) -> np.ndarray:
    """Convert defect probability into review prioritization score."""
    if ranking_mode == "probability":
        return y_prob
    if ranking_mode == "effort_density":
        return y_prob / np.maximum(effort, 1.0)
    raise ValueError(f"Unsupported ranking_mode: {ranking_mode}")


def _aggregate_window_metrics(
    window_df: pd.DataFrame,
    metric_cols: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute mean and std across chronological windows (ignoring NaN single-class windows)."""
    agg: dict[str, dict[str, float]] = {}
    for col in metric_cols:
        vals = pd.to_numeric(window_df[col], errors="coerce").dropna()
        if len(vals) == 0:
            agg[col] = {"mean": float("nan"), "std": float("nan")}
        else:
            agg[col] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
            }
    return agg


def run_step3_baseline_benchmark(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    kamei_features: Sequence[str],
    sim_config: SimulationConfig | None = None,
    delay_scenarios: Sequence[DelayScenario] | None = None,
    baselines: Sequence[BaselineSpec] = DEFAULT_BASELINES,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    seed: int = 42,
    use_sklearn_fallback: bool = False,
    verbose: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run all Step 3 baselines across chronological windows and verification-latency scenarios.

    Strict anti-leakage guarantee:
        - Warmup PCA is fit ONLY on `warmup_indices`; periodic PCA refits ONLY on strictly
          past matured indices (`train_idx`) prior to `window.start_ts`.
        - Every model trains ONLY on labels visible at `window.start_ts` under `scenario`.
        - Models with identical `(feature_set, learner, update_mode)` share probability predictions
          within a `(scenario, window)` so naive vs. effort ranking are compared on identical probabilities.

    Returns:
        summary: Nested JSON-serializable benchmark report.
        window_metrics_df: Long-format DataFrame with one row per `(scenario, baseline, window)`.
    """
    cfg = sim_config or SimulationConfig()
    scenarios = list(delay_scenarios) if delay_scenarios is not None else build_standard_delay_scenarios()

    timestamps = extract_unix_timestamps(df)
    labels = df["label"].to_numpy(dtype=int)
    effort = np.maximum(df["effort_loc"].to_numpy(dtype=np.float64), 1.0)
    present_kamei = [f for f in kamei_features if f in df.columns]
    x_kamei_all = df[present_kamei].fillna(0.0).to_numpy(dtype=np.float32)

    if len(embeddings) != len(df):
        raise ValueError(f"Embeddings length ({len(embeddings)}) != DataFrame length ({len(df)}).")

    warmup_indices, windows = build_chronological_windows(df, config=cfg)
    if verbose:
        print(
            f"[Step 3] Warmup: {len(warmup_indices):,} commits | "
            f"Stream: {len(windows)} chronological windows ({windows[0].start_iso} -> {windows[-1].end_iso})"
        )

    # Fit warmup-only PCA once strictly on warmup commits (used for static warmup models and initial windows)
    warmup_mask = np.zeros(len(df), dtype=bool)
    warmup_mask[warmup_indices] = True
    warmup_pca_all, _, _ = fit_chronological_pca(
        embeddings=embeddings,
        fit_mask=warmup_mask,
        n_components=cfg.pca_components,
        random_state=seed,
    )
    x_multi_warmup_all = np.hstack([x_kamei_all, warmup_pca_all])

    # Precompute static warmup predictions once across all windows (independent of label delay!)
    static_prob_cache: dict[tuple[str, str, int], np.ndarray] = {}
    unique_static_keys = {
        (b.feature_set, b.learner) for b in baselines if b.update_mode == "warmup_only"
    }
    all_eval_indices = np.concatenate([w.eval_indices for w in windows])
    for feat_set, learner in sorted(unique_static_keys):
        x_full = x_kamei_all if feat_set == "kamei" else x_multi_warmup_all
        preds_all = _fit_and_predict_proba(
            learner=learner,
            x_train=x_full[warmup_indices],
            y_train=labels[warmup_indices],
            x_eval=x_full[all_eval_indices],
            seed=seed,
            use_sklearn_fallback=use_sklearn_fallback,
        )
        offset = 0
        for w in windows:
            wlen = len(w.eval_indices)
            static_prob_cache[(feat_set, learner, w.window_id)] = preds_all[offset : offset + wlen]
            offset += wlen

    t_start = time.perf_counter()
    window_rows: list[dict[str, Any]] = []
    scenario_summaries: dict[str, Any] = {}

    metric_keys = [
        "roc_auc",
        "pr_auc",
        "f1_at_05",
        "brier",
        "ece",
        "log_loss",
        "p_opt",
        "ifa",
    ] + [f"recall_at_{int(round(b * 100))}pct" for b in budgets] + [
        f"precision_at_{int(round(b * 100))}pct" for b in budgets
    ]

    for scenario in scenarios:
        sc_t0 = time.perf_counter()
        reveal_ts, _ = assign_label_reveal_timestamps(timestamps, labels, scenario=scenario, seed=seed)

        # Accumulate pooled stream predictions per baseline
        pooled_probs: dict[str, list[np.ndarray]] = {b.name: [] for b in baselines}
        pooled_prios: dict[str, list[np.ndarray]] = {b.name: [] for b in baselines}
        pooled_y: list[np.ndarray] = []
        pooled_eff: list[np.ndarray] = []

        # Leakage-free periodic PCA state for this scenario (refit strictly on matured past commits)
        current_pca_all = warmup_pca_all
        pending_counts: list[int] = []
        hidden_bug_counts: list[int] = []

        for w in windows:
            ev_idx = w.eval_indices
            y_ev = labels[ev_idx]
            eff_ev = effort[ev_idx]
            pooled_y.append(y_ev)
            pooled_eff.append(eff_ev)

            # Determine strictly past matured & naive-unverified training slices for this window
            matured_idx, y_matured, matured_stats = get_observed_training_data(
                timestamps=timestamps,
                true_labels=labels,
                reveal_ts=reveal_ts,
                current_time_ts=w.start_ts,
                warmup_indices=warmup_indices,
                mode="matured_only",
            )
            naive_idx, y_naive, naive_stats = get_observed_training_data(
                timestamps=timestamps,
                true_labels=labels,
                reveal_ts=reveal_ts,
                current_time_ts=w.start_ts,
                warmup_indices=warmup_indices,
                mode="naive_unverified",
            )
            pending_counts.append(matured_stats["n_pending"])
            hidden_bug_counts.append(matured_stats["n_hidden_bugs"])

            # Periodically refresh PCA strictly on matured past commits (zero future leakage)
            if w.window_id > 0 and (w.window_id % max(cfg.pca_refit_every_windows, 1) == 0):
                fit_mask = np.zeros(len(df), dtype=bool)
                fit_mask[matured_idx] = True
                current_pca_all, _, _ = fit_chronological_pca(
                    embeddings=embeddings,
                    fit_mask=fit_mask,
                    n_components=cfg.pca_components,
                    random_state=seed,
                )

            x_multi_cur = np.hstack([x_kamei_all, current_pca_all])

            # Cache probabilities within this window per unique (feature_set, learner, update_mode)
            win_prob_cache: dict[tuple[str, str, str], np.ndarray] = {}

            for b in baselines:
                model_key = (b.feature_set, b.learner, b.update_mode)
                if b.update_mode == "warmup_only":
                    y_prob = static_prob_cache[(b.feature_set, b.learner, w.window_id)]
                    tr_stats = {"n_train": len(warmup_indices), "n_pending": 0, "n_hidden_bugs": 0}
                else:
                    if model_key not in win_prob_cache:
                        if b.update_mode == "matured_only":
                            tr_idx, y_tr = matured_idx, y_matured
                        else:
                            tr_idx, y_tr = naive_idx, y_naive
                        x_mat = x_kamei_all if b.feature_set == "kamei" else x_multi_cur
                        win_prob_cache[model_key] = _fit_and_predict_proba(
                            learner=b.learner,
                            x_train=x_mat[tr_idx],
                            y_train=y_tr,
                            x_eval=x_mat[ev_idx],
                            seed=seed,
                            use_sklearn_fallback=use_sklearn_fallback,
                        )
                    y_prob = win_prob_cache[model_key]
                    tr_stats = matured_stats if b.update_mode == "matured_only" else naive_stats

                prio = _priority_from_prob(y_prob, eff_ev, b.ranking_mode)
                pooled_probs[b.name].append(y_prob)
                pooled_prios[b.name].append(prio)

                win_metrics = evaluate_predictions(
                    y_true=y_ev,
                    y_prob=y_prob,
                    effort=eff_ev,
                    priority_score=prio,
                    budgets=budgets,
                )
                row: dict[str, Any] = {
                    "scenario": scenario.name,
                    "delay_days": scenario.delay_days,
                    "baseline": b.name,
                    "display_name": b.display_name,
                    "window_id": w.window_id,
                    "window_start": w.start_iso,
                    "window_end": w.end_iso,
                    "n_train": tr_stats["n_train"],
                    "n_pending": tr_stats["n_pending"],
                    "n_hidden_bugs": tr_stats["n_hidden_bugs"],
                }
                row.update(win_metrics)
                window_rows.append(row)

        # Build scenario summary (window mean±std + pooled stream metrics)
        y_all_ev = np.concatenate(pooled_y)
        eff_all_ev = np.concatenate(pooled_eff)
        sc_win_df = pd.DataFrame([r for r in window_rows if r["scenario"] == scenario.name])

        baseline_reports: dict[str, Any] = {}
        for b in baselines:
            b_win_df = sc_win_df[sc_win_df["baseline"] == b.name]
            pooled_eval = evaluate_predictions(
                y_true=y_all_ev,
                y_prob=np.concatenate(pooled_probs[b.name]),
                effort=eff_all_ev,
                priority_score=np.concatenate(pooled_prios[b.name]),
                budgets=budgets,
            )
            baseline_reports[b.name] = {
                "display_name": b.display_name,
                "window_mean_std": _aggregate_window_metrics(b_win_df, metric_keys),
                "pooled": {k: round(float(v), 4) if np.isfinite(v) else None for k, v in pooled_eval.items()},
            }

        sc_elapsed = round(time.perf_counter() - sc_t0, 2)
        scenario_summaries[scenario.name] = {
            "kind": scenario.kind,
            "delay_days": scenario.delay_days,
            "avg_pending_commits_per_window": round(float(np.mean(pending_counts)), 1),
            "avg_hidden_bugs_per_window": round(float(np.mean(hidden_bug_counts)), 1),
            "elapsed_seconds": sc_elapsed,
            "baselines": baseline_reports,
        }
        if verbose:
            p_eff = baseline_reports["periodic_multimodal_lgbm_effort_rank"]["window_mean_std"]
            n_unv = baseline_reports["naive_unverified_multimodal_lgbm"]["window_mean_std"]
            print(
                f"  [{scenario.name:15s}] ({sc_elapsed:5.1f}s) | "
                f"Periodic-MM-Effort: R@20%={p_eff['recall_at_20pct']['mean']:.3f}, "
                f"P_opt={p_eff['p_opt']['mean']:.3f}, PR-AUC={p_eff['pr_auc']['mean']:.3f} | "
                f"Naive-Unverified: R@20%={n_unv['recall_at_20pct']['mean']:.3f}, "
                f"ECE={n_unv['ece']['mean']:.3f}"
            )

    window_metrics_df = pd.DataFrame(window_rows)
    summary: dict[str, Any] = {
        "simulation": {
            "warmup_commits": int(len(warmup_indices)),
            "num_windows": int(len(windows)),
            "total_eval_commits": int(sum(len(w.eval_indices) for w in windows)),
            "eval_start": windows[0].start_iso,
            "eval_end": windows[-1].end_iso,
            "window_days": cfg.window_days,
            "eval_end_date_cutoff": cfg.eval_end_date,
            "pca_components": cfg.pca_components,
            "seed": seed,
            "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        },
        "scenarios": scenario_summaries,
    }
    return summary, window_metrics_df


def save_delay_degradation_plot(
    summary: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 2x2 degradation curves (Recall@20%, P_opt, PR-AUC, ECE) across label delay scenarios."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    scenarios_dict = summary["scenarios"]
    scenario_order = list(scenarios_dict.keys())
    x_labels = [
        "Emp." if s == "delay_empirical" else f"{int(scenarios_dict[s]['delay_days'])}d"
        for s in scenario_order
    ]
    xs = np.arange(len(scenario_order))

    first_sc = scenarios_dict[scenario_order[0]]["baselines"]
    baseline_names = list(first_sc.keys())

    panels = [
        ("recall_at_20pct", "Recall@20% Effort (Higher ↑)"),
        ("p_opt", "Effort-Aware P_opt (Higher ↑)"),
        ("pr_auc", "PR-AUC (Higher ↑)"),
        ("ece", "Calibration ECE (Lower ↓)"),
    ]
    palette = ["#718096", "#805ad5", "#dd6b20", "#3182ce", "#2f855a", "#c53030"]
    markers = ["s", "^", "D", "v", "o", "X"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    for ax, (metric_key, title) in zip(axes.ravel(), panels):
        for idx, b_name in enumerate(baseline_names):
            ys = [
                scenarios_dict[sc]["baselines"][b_name]["window_mean_std"][metric_key]["mean"]
                for sc in scenario_order
            ]
            label = first_sc[b_name]["display_name"]
            ax.plot(
                xs,
                ys,
                marker=markers[idx % len(markers)],
                linewidth=2.0,
                color=palette[idx % len(palette)],
                label=label,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.grid(alpha=0.25)

    axes[1, 0].set_xlabel("Label Verification Delay")
    axes[1, 1].set_xlabel("Label Verification Delay")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Step 3 Baselines: Performance Degradation Under Label Verification Delay", y=1.07, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_effort_budget_plot(
    summary: dict[str, Any],
    out_path: str | Path,
    scenario_name: str = "delay_90d",
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
) -> Path:
    """Plot Recall@B%Effort across review budgets for a target delay scenario."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    scenarios_dict = summary["scenarios"]
    active_sc = scenario_name if scenario_name in scenarios_dict else list(scenarios_dict.keys())[0]
    b_dict = scenarios_dict[active_sc]["baselines"]

    pcts = [int(round(b * 100)) for b in budgets]
    palette = ["#718096", "#805ad5", "#dd6b20", "#3182ce", "#2f855a", "#c53030"]
    markers = ["s", "^", "D", "v", "o", "X"]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for idx, (b_name, b_info) in enumerate(b_dict.items()):
        ys = [b_info["window_mean_std"][f"recall_at_{p}pct"]["mean"] for p in pcts]
        ax.plot(
            pcts,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=2.2,
            color=palette[idx % len(palette)],
            label=b_info["display_name"],
        )

    ax.set_xlabel("Review Effort Budget (% of Total LOC)")
    ax.set_ylabel("Mean Window Recall@B%Effort")
    ax.set_title(f"Step 3 Baselines: Defect Recall Across Review Budgets ({active_sc})")
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%" for p in pcts])
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

"""ChronoGuard: Delayed-Feedback-Aware & Uncertainty-Guided JIT Defect Prediction Framework.

Four ablatable architectural pillars:
  1. Delayed-Feedback Recency & Survival Sample Weighting:
     - Exponential temporal decay on matured commits (adapts to concept drift without forgetting history).
     - Survival-confidence weighting of aged pending commits (avoids both throwing away recent data
       and naive clean-assumption label poisoning).
  2. Heterogeneous Multimodal Ensemble (`LightGBM + CatBoost + MLP`):
     - Combines leaf-wise GBDT, oblivious decision trees, and a smooth regularized neural MLP over
       Kamei process metrics + commit-local effort ratios + leakage-free chronological CodeBERT PCA.
  3. Online Rolling-Window Out-of-Time Calibration:
     - Maintains a strictly causal buffer of matured out-of-time stream predictions and calibrates
       probabilities via rolling Platt/Temperature scaling to track temporal defect-rate shift.
  4. Epistemic Uncertainty-Guided, Overhead-Aware Effort Ranking:
     - Computes cross-family disagreement sigma_i = std(p_LGBM, p_CatBoost, p_MLP) and ranks reviews by:
           U(x_i) = max(p_cal_i - lambda * sigma_i, eps) / (effort_i + c_0)^alpha
       which accounts for fixed per-commit review context-switching overhead (c_0) and epistemic risk
       aversion (lambda), slashing Initial False Alarms (IFA) while preserving/improving Recall@B% and P_opt.
"""

from __future__ import annotations

import inspect
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from chronoguard.calibration.rolling import RollingCalibrator
from chronoguard.evaluation.metrics import evaluate_predictions
from chronoguard.features.semantic import fit_chronological_pca
from chronoguard.simulation.delayed_stream import (
    DelayScenario,
    SECONDS_PER_DAY,
    SimulationConfig,
    assign_label_reveal_timestamps,
    build_chronological_windows,
    build_standard_delay_scenarios,
    extract_unix_timestamps,
)


@dataclass(frozen=True)
class ChronoGuardConfig:
    """Hyperparameters & ablation toggles for the ChronoGuard framework."""

    name: str = "chronoguard"
    display_name: str = "ChronoGuard (Full)"

    # Pillar 1: Delayed-feedback recency & survival weighting
    use_recency_weighting: bool = True
    recency_half_life_days: float = 730.0  # 2-year temporal decay half-life
    recency_min_weight: float = 0.25
    use_survival_pending_weighting: bool = True
    pending_max_weight: float = 0.25  # Max soft-negative weight for aged unverified commits
    pending_maturity_horizon_days: float = 90.0

    # Pillar 2: Heterogeneous 3-family ensemble
    ensemble_members: tuple[str, ...] = ("lightgbm", "catboost", "mlp")
    member_weights: tuple[float, ...] = (0.40, 0.40, 0.20)
    use_domain_ratios: bool = True

    # Pillar 3: Rolling out-of-time calibration
    calibration_method: Literal["platt", "temperature", "isotonic", "none"] = "platt"
    calibration_window_size: int = 1200
    calibration_min_samples: int = 150

    # Pillar 4: Uncertainty-guided, overhead-aware effort ranking
    lambda_uncertainty: float = 0.50  # Epistemic risk aversion coefficient
    overhead_c0: float = 15.0         # Fixed per-commit review setup cost (LOC-equivalent)
    effort_alpha: float = 1.0         # Effort exponent (1.0 = exact fractional knapsack with setup cost)


def build_commit_local_features(
    df: pd.DataFrame,
    kamei_features: Sequence[str],
    use_domain_ratios: bool = True,
) -> np.ndarray:
    """Build strictly commit-local tabular features (14 Kamei metrics + optional 4 domain ratios)."""
    present = [f for f in kamei_features if f in df.columns]
    base = df[present].fillna(0.0).to_numpy(dtype=np.float32)
    if not use_domain_ratios:
        return base

    la = df["la"].fillna(0.0).to_numpy(dtype=np.float32) if "la" in df.columns else np.zeros(len(df), dtype=np.float32)
    ld = df["ld"].fillna(0.0).to_numpy(dtype=np.float32) if "ld" in df.columns else np.zeros(len(df), dtype=np.float32)
    nf = df["nf"].fillna(0.0).to_numpy(dtype=np.float32) if "nf" in df.columns else np.ones(len(df), dtype=np.float32)
    exp = df["exp"].fillna(0.0).to_numpy(dtype=np.float32) if "exp" in df.columns else np.zeros(len(df), dtype=np.float32)
    rexp = df["rexp"].fillna(0.0).to_numpy(dtype=np.float32) if "rexp" in df.columns else np.zeros(len(df), dtype=np.float32)

    effort = np.maximum(la + ld, 1.0)
    ratios = np.column_stack(
        [
            np.log1p(effort),
            la / (la + ld + 1.0),
            np.log1p(effort / (np.maximum(nf, 0.0) + 1.0)),
            rexp / (np.maximum(exp, 0.0) + 1.0),
        ]
    ).astype(np.float32)
    return np.hstack([base, ratios])


def compute_delayed_feedback_training_set(
    timestamps: np.ndarray,
    true_labels: np.ndarray,
    reveal_ts: np.ndarray,
    current_time_ts: float,
    warmup_indices: np.ndarray,
    cg_cfg: ChronoGuardConfig,
    scenario_delay_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Construct zero-leakage training indices, labels, and delayed-feedback sample weights.

    - All matured commits (`reveal_ts <= current_time_ts` or in warmup) carry true labels `y_i`
      and exponential temporal recency weights `w_i in [recency_min_weight, 1.0]`.
    - When `use_survival_pending_weighting=True`, pending commits (`timestamps < current_time_ts`
      and `reveal_ts > current_time_ts`) are included as softly weighted negatives with confidence
      proportional to `(age_days / horizon)^2 * pending_max_weight` so brand-new commits get ~0
      weight while aged unverified survivors contribute low-variance recent covariate signal.
    """
    n = len(timestamps)
    warmup_mask = np.zeros(n, dtype=bool)
    warmup_mask[warmup_indices] = True

    past_mask = timestamps < current_time_ts
    matured_mask = (past_mask & (reveal_ts <= current_time_ts)) | warmup_mask
    pending_mask = past_mask & (~matured_mask)

    matured_idx = np.flatnonzero(matured_mask)
    pending_idx = np.flatnonzero(pending_mask)

    # Exponential recency weights for matured commits
    age_matured_days = np.maximum(0.0, (current_time_ts - timestamps[matured_idx]) / SECONDS_PER_DAY)
    if cg_cfg.use_recency_weighting and cg_cfg.recency_half_life_days > 0:
        decay = np.exp(-np.log(2.0) * age_matured_days / float(cg_cfg.recency_half_life_days))
        w_matured = np.clip(decay, float(cg_cfg.recency_min_weight), 1.0)
    else:
        w_matured = np.ones(len(matured_idx), dtype=np.float64)

    y_matured = true_labels[matured_idx].astype(int)

    # Optional survival-weighted inclusion of aged pending commits
    if cg_cfg.use_survival_pending_weighting and len(pending_idx) > 0 and cg_cfg.pending_max_weight > 0:
        horizon = max(float(scenario_delay_days), float(cg_cfg.pending_maturity_horizon_days), 1.0)
        age_pending_days = np.maximum(0.0, (current_time_ts - timestamps[pending_idx]) / SECONDS_PER_DAY)
        maturity_frac = np.clip(age_pending_days / horizon, 0.0, 1.0)
        # Quadratic survival ramp: very recent commits (age/horizon < 0.2) get <4% of max weight
        w_pending = (maturity_frac**2) * float(cg_cfg.pending_max_weight)
        keep_pending = w_pending >= 0.01
        pending_keep_idx = pending_idx[keep_pending]
        w_pending_keep = w_pending[keep_pending]
    else:
        pending_keep_idx = np.empty(0, dtype=np.int64)
        w_pending_keep = np.empty(0, dtype=np.float64)

    if len(pending_keep_idx) > 0:
        train_idx = np.concatenate([matured_idx, pending_keep_idx])
        y_train = np.concatenate([y_matured, np.zeros(len(pending_keep_idx), dtype=int)])
        sample_weight = np.concatenate([w_matured, w_pending_keep])
    else:
        train_idx = matured_idx
        y_train = y_matured
        sample_weight = w_matured

    stats = {
        "n_train": int(len(train_idx)),
        "n_matured": int(len(matured_idx)),
        "n_pending_total": int(len(pending_idx)),
        "n_pending_weighted": int(len(pending_keep_idx)),
        "n_hidden_bugs": int(true_labels[pending_idx].sum()) if len(pending_idx) > 0 else 0,
    }
    return train_idx, y_train, sample_weight, stats


def compute_uncertainty_guided_utility(
    calibrated_probs: np.ndarray,
    epistemic_std: np.ndarray,
    effort: np.ndarray,
    lambda_uncertainty: float = 0.50,
    overhead_c0: float = 15.0,
    effort_alpha: float = 1.0,
) -> np.ndarray:
    """ChronoGuard uncertainty-guided, overhead-aware review priority score.

    U(x_i) = max(p_cal_i - lambda * sigma_i, 1e-6) / (effort_i + c_0)^alpha
    """
    p = np.clip(np.asarray(calibrated_probs, dtype=np.float64), 1e-6, 1.0)
    sigma = np.maximum(np.asarray(epistemic_std, dtype=np.float64), 0.0)
    eff = np.maximum(np.asarray(effort, dtype=np.float64), 1.0)

    risk_adjusted_prob = np.maximum(p - float(lambda_uncertainty) * sigma, 1e-6)
    effective_cost = np.power(eff + max(float(overhead_c0), 0.0), float(effort_alpha))
    return risk_adjusted_prob / effective_cost


def _fit_predict_member(
    member_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    x_eval: np.ndarray,
    seed: int = 42,
    use_sklearn_fallback: bool = False,
) -> np.ndarray:
    """Fit a single heterogeneous ensemble member and return positive-class probabilities."""
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    if n_pos == 0:
        return np.full(len(x_eval), 1e-4, dtype=np.float64)
    if n_neg == 0:
        return np.full(len(x_eval), 1.0 - 1e-4, dtype=np.float64)

    if member_name == "lightgbm":
        if not use_sklearn_fallback:
            try:
                import lightgbm as lgb

                clf = lgb.LGBMClassifier(
                    n_estimators=180,
                    learning_rate=0.05,
                    num_leaves=31,
                    max_bin=127,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    min_child_samples=25,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    random_state=seed,
                    n_jobs=-1,
                    verbosity=-1,
                )
                clf.fit(x_train, y_train, sample_weight=sample_weight)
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
            random_state=seed,
        )
        clf.fit(x_train, y_train, sample_weight=sample_weight)
        return clf.predict_proba(x_eval)[:, 1].astype(np.float64)

    if member_name == "catboost":
        if not use_sklearn_fallback:
            try:
                from catboost import CatBoostClassifier

                clf = CatBoostClassifier(
                    iterations=220,
                    learning_rate=0.06,
                    depth=6,
                    l2_leaf_reg=5.0,
                    border_count=128,
                    random_seed=seed,
                    thread_count=-1,
                    verbose=0,
                    allow_writing_files=False,
                )
                clf.fit(x_train, y_train, sample_weight=sample_weight)
                return clf.predict_proba(x_eval)[:, 1].astype(np.float64)
            except ImportError:
                pass

        clf = ExtraTreesClassifier(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(x_train, y_train, sample_weight=sample_weight)
        return clf.predict_proba(x_eval)[:, 1].astype(np.float64)

    if member_name == "mlp":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train)
        x_ev_s = scaler.transform(x_eval)
        use_es = len(y_train) >= 120 and n_pos >= 10
        clf = MLPClassifier(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            alpha=1e-2,
            batch_size=min(256, max(32, len(y_train) // 10)),
            learning_rate_init=1e-3,
            max_iter=30,
            early_stopping=use_es,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            fit_params = inspect.signature(clf.fit).parameters
            if "sample_weight" in fit_params:
                clf.fit(x_tr_s, y_train, sample_weight=sample_weight)
            else:
                clf.fit(x_tr_s, y_train)
        return clf.predict_proba(x_ev_s)[:, 1].astype(np.float64)

    raise ValueError(f"Unsupported ChronoGuard ensemble member: {member_name}")


def _fit_predict_ensemble(
    cg_cfg: ChronoGuardConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    x_eval: np.ndarray,
    seed: int = 42,
    use_sklearn_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Train all configured heterogeneous members and return `(mean_prob, epistemic_std, per_member_probs)`."""
    members = cg_cfg.ensemble_members
    raw_weights = np.asarray(cg_cfg.member_weights[: len(members)], dtype=np.float64)
    if len(raw_weights) != len(members) or raw_weights.sum() <= 0:
        weights = np.full(len(members), 1.0 / len(members), dtype=np.float64)
    else:
        weights = raw_weights / raw_weights.sum()

    member_preds: dict[str, np.ndarray] = {}
    pred_stack: list[np.ndarray] = []
    for idx, m_name in enumerate(members):
        p_m = _fit_predict_member(
            member_name=m_name,
            x_train=x_train,
            y_train=y_train,
            sample_weight=sample_weight,
            x_eval=x_eval,
            seed=seed + idx * 17,
            use_sklearn_fallback=use_sklearn_fallback,
        )
        p_m = np.clip(p_m, 1e-6, 1.0 - 1e-6)
        member_preds[m_name] = p_m
        pred_stack.append(p_m)

    mat = np.vstack(pred_stack)  # [M, N_eval]
    mean_prob = np.average(mat, axis=0, weights=weights)
    epistemic_std = np.std(mat, axis=0) if len(members) > 1 else np.zeros_like(mean_prob)
    return mean_prob, epistemic_std, member_preds


def _aggregate_window_metrics(
    window_df: pd.DataFrame,
    metric_cols: Sequence[str],
) -> dict[str, dict[str, float]]:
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


def run_chronoguard_scenario(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    kamei_features: Sequence[str],
    scenario: DelayScenario,
    cg_cfg: ChronoGuardConfig | None = None,
    sim_config: SimulationConfig | None = None,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    seed: int = 42,
    use_sklearn_fallback: bool = False,
    return_commit_predictions: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame | None]:
    """Run ChronoGuard strictly chronologically on a single delay scenario.

    Zero-leakage online rolling calibration:
        - Bootstraps the initial calibrator using a strictly chronological 80/20 split of warmup.
        - Thereafter, stores every window's out-of-time raw ensemble predictions and, at window k,
          fits the rolling calibrator strictly on past stream commits whose labels have matured
          (`reveal_ts <= window_k.start_ts`).
    """
    cfg = sim_config or SimulationConfig()
    cg = cg_cfg or ChronoGuardConfig()
    t0 = time.perf_counter()

    timestamps = extract_unix_timestamps(df)
    labels = df["label"].to_numpy(dtype=int)
    effort = np.maximum(df["effort_loc"].to_numpy(dtype=np.float64), 1.0)
    x_tab_all = build_commit_local_features(df, kamei_features, use_domain_ratios=cg.use_domain_ratios)

    warmup_indices, windows = build_chronological_windows(df, config=cfg)
    reveal_ts, _ = assign_label_reveal_timestamps(timestamps, labels, scenario=scenario, seed=seed)

    # Initial warmup-only PCA (zero future leakage)
    warmup_mask = np.zeros(len(df), dtype=bool)
    warmup_mask[warmup_indices] = True
    current_pca_all, _, _ = fit_chronological_pca(
        embeddings=embeddings,
        fit_mask=warmup_mask,
        n_components=cfg.pca_components,
        random_state=seed,
    )

    # Bootstrap rolling calibrator on a strictly chronological 80/20 warmup holdout
    calibrator = RollingCalibrator(
        method=cg.calibration_method,
        rolling_window_size=cg.calibration_window_size,
        min_labeled_samples=cg.calibration_min_samples,
    )
    boot_probs = np.empty(0, dtype=np.float64)
    boot_y = np.empty(0, dtype=int)
    if cg.calibration_method != "none" and len(warmup_indices) >= 100:
        split_pt = int(len(warmup_indices) * 0.80)
        w_tr_idx = warmup_indices[:split_pt]
        w_cal_idx = warmup_indices[split_pt:]
        x_warm_full = np.hstack([x_tab_all, current_pca_all])
        boot_p, _, _ = _fit_predict_ensemble(
            cg_cfg=cg,
            x_train=x_warm_full[w_tr_idx],
            y_train=labels[w_tr_idx],
            sample_weight=np.ones(len(w_tr_idx), dtype=np.float64),
            x_eval=x_warm_full[w_cal_idx],
            seed=seed,
            use_sklearn_fallback=use_sklearn_fallback,
        )
        boot_probs = boot_p
        boot_y = labels[w_cal_idx]
        calibrator.fit(boot_probs, boot_y)

    # Strictly causal stream buffer of out-of-time predictions (for rolling calibration)
    hist_indices: list[np.ndarray] = []
    hist_raw_probs: list[np.ndarray] = []

    window_rows: list[dict[str, Any]] = []
    commit_pred_frames: list[pd.DataFrame] = []
    pooled_y: list[np.ndarray] = []
    pooled_eff: list[np.ndarray] = []
    pooled_p_cal: list[np.ndarray] = []
    pooled_p_raw: list[np.ndarray] = []
    pooled_prio: list[np.ndarray] = []

    for w in windows:
        ev_idx = w.eval_indices
        y_ev = labels[ev_idx]
        eff_ev = effort[ev_idx]

        # Build strictly past training set + delayed-feedback weights
        tr_idx, y_tr, sw_tr, tr_stats = compute_delayed_feedback_training_set(
            timestamps=timestamps,
            true_labels=labels,
            reveal_ts=reveal_ts,
            current_time_ts=w.start_ts,
            warmup_indices=warmup_indices,
            cg_cfg=cg,
            scenario_delay_days=scenario.delay_days,
        )

        # Periodically refit PCA strictly on matured past commits (zero future leakage)
        if w.window_id > 0 and (w.window_id % max(cfg.pca_refit_every_windows, 1) == 0):
            matured_only_mask = np.zeros(len(df), dtype=bool)
            matured_only_mask[tr_idx[: tr_stats["n_matured"]]] = True
            current_pca_all, _, _ = fit_chronological_pca(
                embeddings=embeddings,
                fit_mask=matured_only_mask,
                n_components=cfg.pca_components,
                random_state=seed,
            )

        x_full = np.hstack([x_tab_all, current_pca_all])

        # Refit rolling calibrator strictly on matured past out-of-time stream predictions
        if cg.calibration_method != "none" and hist_indices:
            all_h_idx = np.concatenate(hist_indices)
            all_h_p = np.concatenate(hist_raw_probs)
            matured_h_mask = reveal_ts[all_h_idx] <= w.start_ts
            matured_h_p = all_h_p[matured_h_mask]
            matured_h_y = labels[all_h_idx[matured_h_mask]]
            if len(matured_h_p) >= cg.calibration_min_samples:
                calibrator.fit(matured_h_p, matured_h_y)
            elif len(boot_probs) + len(matured_h_p) >= cg.calibration_min_samples:
                calibrator.fit(
                    np.concatenate([boot_probs, matured_h_p]),
                    np.concatenate([boot_y, matured_h_y]),
                )

        # Predict raw ensemble probability & epistemic uncertainty on current window
        p_raw, epistemic_std, _ = _fit_predict_ensemble(
            cg_cfg=cg,
            x_train=x_full[tr_idx],
            y_train=y_tr,
            sample_weight=sw_tr,
            x_eval=x_full[ev_idx],
            seed=seed,
            use_sklearn_fallback=use_sklearn_fallback,
        )
        p_cal = calibrator.transform(p_raw)

        # Uncertainty-guided, overhead-aware review priority score
        priority = compute_uncertainty_guided_utility(
            calibrated_probs=p_cal,
            epistemic_std=epistemic_std,
            effort=eff_ev,
            lambda_uncertainty=cg.lambda_uncertainty,
            overhead_c0=cg.overhead_c0,
            effort_alpha=cg.effort_alpha,
        )

        # Record out-of-time raw predictions for future matured rolling calibration
        hist_indices.append(ev_idx)
        hist_raw_probs.append(p_raw)

        pooled_y.append(y_ev)
        pooled_eff.append(eff_ev)
        pooled_p_cal.append(p_cal)
        pooled_p_raw.append(p_raw)
        pooled_prio.append(priority)

        win_metrics = evaluate_predictions(
            y_true=y_ev,
            y_prob=p_cal,
            effort=eff_ev,
            priority_score=priority,
            budgets=budgets,
        )
        row: dict[str, Any] = {
            "scenario": scenario.name,
            "delay_days": scenario.delay_days,
            "model": cg.name,
            "display_name": cg.display_name,
            "window_id": w.window_id,
            "window_start": w.start_iso,
            "window_end": w.end_iso,
            "mean_epistemic_std": float(np.mean(epistemic_std)),
            "calibrator_active": bool(calibrator._is_fitted),
            **tr_stats,
            **win_metrics,
        }
        window_rows.append(row)

        if return_commit_predictions:
            commit_pred_frames.append(
                pd.DataFrame(
                    {
                        "commit_id": df["commit_id"].iloc[ev_idx].astype(str).to_numpy(),
                        "window_id": w.window_id,
                        "y_true": y_ev,
                        "effort_loc": eff_ev,
                        "p_raw": p_raw,
                        "p_cal": p_cal,
                        "epistemic_std": epistemic_std,
                        "priority_score": priority,
                    }
                )
            )

    win_df = pd.DataFrame(window_rows)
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

    pooled_eval = evaluate_predictions(
        y_true=np.concatenate(pooled_y),
        y_prob=np.concatenate(pooled_p_cal),
        effort=np.concatenate(pooled_eff),
        priority_score=np.concatenate(pooled_prio),
        budgets=budgets,
    )
    pooled_raw_ece = evaluate_predictions(
        y_true=np.concatenate(pooled_y),
        y_prob=np.concatenate(pooled_p_raw),
        effort=np.concatenate(pooled_eff),
        priority_score=np.concatenate(pooled_prio),
        budgets=budgets,
    )["ece"]

    elapsed = round(time.perf_counter() - t0, 2)
    scenario_report: dict[str, Any] = {
        "scenario": scenario.name,
        "kind": scenario.kind,
        "delay_days": scenario.delay_days,
        "model": cg.name,
        "display_name": cg.display_name,
        "config": asdict(cg),
        "elapsed_seconds": elapsed,
        "window_mean_std": _aggregate_window_metrics(win_df, metric_keys),
        "pooled": {k: round(float(v), 4) if np.isfinite(v) else None for k, v in pooled_eval.items()},
        "pooled_raw_ece_before_calibration": round(float(pooled_raw_ece), 4),
    }

    commit_df = pd.concat(commit_pred_frames, ignore_index=True) if commit_pred_frames else None
    return scenario_report, win_df, commit_df


def run_chronoguard_benchmark(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    kamei_features: Sequence[str],
    cg_cfg: ChronoGuardConfig | None = None,
    sim_config: SimulationConfig | None = None,
    delay_scenarios: Sequence[DelayScenario] | None = None,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    seed: int = 42,
    checkpoint_dir: str | Path | None = None,
    force_rerun: bool = False,
    save_preds_for: Sequence[str] = ("delay_90d", "delay_empirical"),
    use_sklearn_fallback: bool = False,
    verbose: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run ChronoGuard across all delay scenarios with automatic per-scenario checkpointing."""
    cfg = sim_config or SimulationConfig()
    cg = cg_cfg or ChronoGuardConfig()
    scenarios = list(delay_scenarios) if delay_scenarios is not None else build_standard_delay_scenarios()

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    warmup_indices, windows = build_chronological_windows(df, config=cfg)
    if verbose:
        print(
            f"[Step 4: {cg.display_name}] Warmup: {len(warmup_indices):,} commits | "
            f"Stream: {len(windows)} windows ({windows[0].start_iso} -> {windows[-1].end_iso})"
        )

    t_all = time.perf_counter()
    scenario_reports: dict[str, Any] = {}
    all_win_frames: list[pd.DataFrame] = []
    saved_commit_preds: dict[str, pd.DataFrame] = {}

    for scenario in scenarios:
        ckpt_json = ckpt_root / f"{cg.name}_{scenario.name}_seed{seed}.json" if ckpt_root else None
        ckpt_csv = ckpt_root / f"{cg.name}_{scenario.name}_seed{seed}_windows.csv" if ckpt_root else None
        ckpt_pred = ckpt_root / f"{cg.name}_{scenario.name}_seed{seed}_preds.parquet" if ckpt_root else None
        want_preds = scenario.name in save_preds_for

        if (
            ckpt_json is not None
            and ckpt_csv is not None
            and ckpt_json.exists()
            and ckpt_csv.exists()
            and (not want_preds or (ckpt_pred is not None and ckpt_pred.exists()))
            and not force_rerun
        ):
            sc_report = json.loads(ckpt_json.read_text(encoding="utf-8"))
            win_df = pd.read_csv(ckpt_csv)
            if want_preds and ckpt_pred is not None and ckpt_pred.exists():
                saved_commit_preds[scenario.name] = pd.read_parquet(ckpt_pred)
            if verbose:
                m = sc_report["window_mean_std"]
                print(
                    f"  [{scenario.name:15s}] (cached) | "
                    f"ROC={m['roc_auc']['mean']:.4f}, PR={m['pr_auc']['mean']:.4f}, "
                    f"R@20%={m['recall_at_20pct']['mean']:.4f}, P_opt={m['p_opt']['mean']:.4f}, "
                    f"IFA={m['ifa']['mean']:.2f}, ECE={m['ece']['mean']:.4f}"
                )
        else:
            sc_report, win_df, commit_df = run_chronoguard_scenario(
                df=df,
                embeddings=embeddings,
                kamei_features=kamei_features,
                scenario=scenario,
                cg_cfg=cg,
                sim_config=cfg,
                budgets=budgets,
                seed=seed,
                use_sklearn_fallback=use_sklearn_fallback,
                return_commit_predictions=want_preds,
            )
            if ckpt_json is not None and ckpt_csv is not None:
                ckpt_json.write_text(json.dumps(sc_report, indent=2), encoding="utf-8")
                win_df.to_csv(ckpt_csv, index=False)
                if want_preds and commit_df is not None and ckpt_pred is not None:
                    commit_df.to_parquet(ckpt_pred, index=False)
            if want_preds and commit_df is not None:
                saved_commit_preds[scenario.name] = commit_df
            if verbose:
                m = sc_report["window_mean_std"]
                print(
                    f"  [{scenario.name:15s}] ({sc_report['elapsed_seconds']:5.1f}s) | "
                    f"ROC={m['roc_auc']['mean']:.4f}, PR={m['pr_auc']['mean']:.4f}, "
                    f"R@20%={m['recall_at_20pct']['mean']:.4f}, P_opt={m['p_opt']['mean']:.4f}, "
                    f"IFA={m['ifa']['mean']:.2f}, ECE={m['ece']['mean']:.4f}"
                )

        scenario_reports[scenario.name] = sc_report
        all_win_frames.append(win_df)

    summary: dict[str, Any] = {
        "model": cg.name,
        "display_name": cg.display_name,
        "config": asdict(cg),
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
            "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
        },
        "scenarios": scenario_reports,
    }
    return summary, pd.concat(all_win_frames, ignore_index=True), saved_commit_preds


def save_chronoguard_vs_baselines_plot(
    cg_summary: dict[str, Any],
    baseline_summary: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Create a 2x2 publication plot comparing ChronoGuard vs top Step 3 baselines across delays."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sc_order = [s for s in cg_summary["scenarios"] if s in baseline_summary["scenarios"]]
    x_labels = [
        "Emp." if s == "delay_empirical" else f"{int(cg_summary['scenarios'][s]['delay_days'])}d"
        for s in sc_order
    ]
    xs = np.arange(len(sc_order))

    compare_baselines = [
        ("periodic_kamei_lgbm", "Periodic Kamei (LGBM)", "#dd6b20", "D"),
        ("periodic_multimodal_lgbm_naive_rank", "Periodic MM (Naive Rank)", "#3182ce", "v"),
        ("periodic_multimodal_lgbm_effort_rank", "Periodic MM (Effort Rank)", "#2f855a", "o"),
        ("naive_unverified_multimodal_lgbm", "Naive-Unverified MM (LGBM)", "#c53030", "X"),
    ]

    panels = [
        ("pr_auc", "PR-AUC (Higher ↑)"),
        ("recall_at_20pct", "Recall@20% Effort (Higher ↑)"),
        ("ifa", "Initial False Alarms — IFA (Lower ↓)"),
        ("ece", "Calibration Error — ECE (Lower ↓)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    for ax, (metric_key, title) in zip(axes.ravel(), panels):
        for b_key, b_label, color, marker in compare_baselines:
            if b_key not in baseline_summary["scenarios"][sc_order[0]]["baselines"]:
                continue
            ys = [
                baseline_summary["scenarios"][s]["baselines"][b_key]["window_mean_std"][metric_key]["mean"]
                for s in sc_order
            ]
            ax.plot(xs, ys, marker=marker, linewidth=1.8, linestyle="--", alpha=0.85, color=color, label=b_label)

        cg_ys = [
            cg_summary["scenarios"][s]["window_mean_std"][metric_key]["mean"]
            for s in sc_order
        ]
        ax.plot(
            xs,
            cg_ys,
            marker="*",
            markersize=10,
            linewidth=2.8,
            color="#1a202c",
            label=cg_summary["display_name"],
            zorder=10,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.grid(alpha=0.25)

    axes[1, 0].set_xlabel("Label Verification Delay")
    axes[1, 1].set_xlabel("Label Verification Delay")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("ChronoGuard vs. Step 3 Baselines Across Verification-Latency Regimes", y=1.08, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_reliability_and_uncertainty_plot(
    commit_preds_df: pd.DataFrame,
    out_path: str | Path,
    scenario_label: str = "delay_90d",
) -> Path:
    """Plot (left) Reliability Diagram (raw vs rolling-calibrated) and (right) Uncertainty vs Error."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    y = commit_preds_df["y_true"].to_numpy(dtype=int)
    p_raw = commit_preds_df["p_raw"].to_numpy(dtype=np.float64)
    p_cal = commit_preds_df["p_cal"].to_numpy(dtype=np.float64)
    unc = commit_preds_df["epistemic_std"].to_numpy(dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: Reliability diagram (10 quantile/equal-width bins)
    bins = np.linspace(0.0, 1.0, 11)
    for probs, label, color, marker in (
        (p_raw, "Raw Ensemble", "#e53e3e", "s"),
        (p_cal, "ChronoGuard (Rolling Calibrated)", "#2b6cb0", "o"),
    ):
        xs_b, ys_b = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            if mask.sum() >= 15:
                xs_b.append(float(probs[mask].mean()))
                ys_b.append(float(y[mask].mean()))
        ax1.plot(xs_b, ys_b, marker=marker, linewidth=2.0, color=color, label=label)
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    ax1.set_xlabel("Mean Predicted Defect Probability")
    ax1.set_ylabel("Empirical Defect Frequency")
    ax1.set_title(f"Reliability Diagram ({scenario_label})")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Right: Epistemic uncertainty deciles vs mean Brier error
    brier_err = (p_cal - y) ** 2
    quantiles = np.quantile(unc, np.linspace(0.0, 1.0, 11))
    u_means, e_means = [], []
    for lo, hi in zip(quantiles[:-1], quantiles[1:]):
        mask = (unc >= lo) & (unc <= hi)
        if mask.sum() >= 10:
            u_means.append(float(unc[mask].mean()))
            e_means.append(float(brier_err[mask].mean()))
    ax2.plot(u_means, e_means, marker="o", linewidth=2.2, color="#2f855a")
    ax2.set_xlabel("Epistemic Uncertainty (Ensemble Std σ)")
    ax2.set_ylabel("Mean Squared Error (Brier)")
    ax2.set_title(f"Uncertainty-Error Monotonicity ({scenario_label})")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

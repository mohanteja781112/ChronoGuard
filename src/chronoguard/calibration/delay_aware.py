"""Contribution 1: Delay-Aware Calibration Signal with Causal Censoring-Bias Correction.

Solves the verification-latency calibration bias problem in JIT defect prediction:
  - Recent commits appear artificially "clean" because late-arriving bugs have not yet been
    discovered/reported (right-censoring bias).
  - Naive calibration on recent commits systematically under-predicts defect risk.
  - Matured-only calibration avoids censoring bias, but lags behind temporal prior shifts.
  - DelayAwareCalibrator combines:
      (1) Strictly matured out-of-time Platt scaling (unbiased calibration slope & intercept),
      (2) A strictly causal discovery-delay CDF estimator F_hat(dt) fit only on older matured
          positive discovery times (avoiding right-truncation bias), and
      (3) Empirical-Bayes shrunk Horvitz-Thompson censoring-bias prior correction applied in
          log-odds space to track recent defect-rate drift without censoring contamination.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

from chronoguard.calibration.rolling import RollingCalibrator, logit_transform, sigmoid_transform
from chronoguard.evaluation.metrics import compute_brier_score, compute_ece
from chronoguard.simulation.delayed_stream import (
    DelayScenario,
    SECONDS_PER_DAY,
    assign_label_reveal_timestamps,
    extract_unix_timestamps,
)


@dataclass
class CausalDelayCDF:
    """Strictly causal estimator of the bug-discovery delay CDF F(dt) = P(delay <= dt | Y = 1).

    To avoid right-truncation bias (where recently committed bugs can only be observed if their
    delay was short), fits the LogNormal delay distribution exclusively on observed positive bugs
    whose commit age at `current_time_ts` is at least `min_cohort_age_days`.
    """

    min_cohort_age_days: float = 180.0
    min_positive_delays: int = 15
    default_median_days: float = 60.0
    default_sigma: float = 1.15
    _mu: float = field(default=float(np.log(60.0)), init=False)
    _sigma: float = field(default=1.15, init=False)
    _is_fixed_step: bool = field(default=False, init=False)
    _fixed_delay_days: float = field(default=0.0, init=False)
    _n_fit_samples: int = field(default=0, init=False)

    def fit(
        self,
        commit_ts: np.ndarray,
        reveal_ts: np.ndarray,
        true_labels: np.ndarray,
        current_time_ts: float,
    ) -> "CausalDelayCDF":
        """Fit delay CDF strictly from past revealed bugs (zero future leakage)."""
        ts = np.asarray(commit_ts, dtype=np.float64)
        rev = np.asarray(reveal_ts, dtype=np.float64)
        y = np.asarray(true_labels, dtype=int)

        # Strictly observable past positives whose commit is old enough to avoid truncation bias
        age_days = (current_time_ts - ts) / SECONDS_PER_DAY
        obs_pos_mask = (ts < current_time_ts) & (rev <= current_time_ts) & (y == 1)
        cohort_mask = obs_pos_mask & (age_days >= self.min_cohort_age_days)

        # Fall back to all observed past positives if early in the stream
        use_mask = cohort_mask if int(cohort_mask.sum()) >= self.min_positive_delays else obs_pos_mask
        n_obs = int(use_mask.sum())
        self._n_fit_samples = n_obs

        if n_obs < self.min_positive_delays:
            self._is_fixed_step = False
            self._mu = float(np.log(max(self.default_median_days, 1.0)))
            self._sigma = float(self.default_sigma)
            return self

        delays = np.maximum((rev[use_mask] - ts[use_mask]) / SECONDS_PER_DAY, 0.0)
        if float(np.std(delays)) < 1e-3:
            # Degenerate constant-delay regime (e.g. fixed D-day delay scenario)
            self._is_fixed_step = True
            self._fixed_delay_days = float(np.mean(delays))
            return self

        self._is_fixed_step = False
        log_d = np.log(np.maximum(delays, 0.5))
        self._mu = float(np.mean(log_d))
        self._sigma = float(np.clip(np.std(log_d, ddof=1), 0.15, 2.5))
        return self

    def cdf(self, age_days: np.ndarray | float) -> np.ndarray:
        """Evaluate F_hat(age_days) = P(bug revealed by age_days | Y = 1)."""
        ages = np.asarray(age_days, dtype=np.float64)
        if self._is_fixed_step:
            return (ages >= self._fixed_delay_days - 1e-6).astype(np.float64)

        out = np.zeros_like(ages, dtype=np.float64)
        pos = ages > 0.0
        if np.any(pos):
            z = (np.log(np.maximum(ages[pos], 1e-6)) - self._mu) / max(self._sigma, 1e-6)
            out[pos] = norm.cdf(z)
        return np.clip(out, 0.0, 1.0)


@dataclass
class DelayAwareCalibrator:
    """Delay-Aware Calibration Signal: Matured Platt + Horvitz-Thompson Censoring-Bias Correction."""

    rolling_window_size: int = 1200
    min_labeled_samples: int = 150
    maturity_days: float = 120.0
    recent_window_days: float = 180.0
    min_cdf_floor: float = 0.25         # Ignore ultra-young commits where F(dt) < 0.25 (high HT variance)
    shrinkage_strength: float = 250.0   # Empirical-Bayes prior pseudo-count toward matured rate
    prior_shift_damping: float = 0.85   # Damping gamma in [0, 1] for log-odds prior shift
    _base_cal: RollingCalibrator = field(init=False)
    _delay_cdf: CausalDelayCDF = field(init=False)
    _log_odds_shift: float = field(default=0.0, init=False)
    _diagnostics: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._base_cal = RollingCalibrator(
            method="platt",
            rolling_window_size=self.rolling_window_size,
            min_labeled_samples=self.min_labeled_samples,
        )
        self._delay_cdf = CausalDelayCDF(min_cohort_age_days=max(self.maturity_days, 180.0))

    def fit_causal(
        self,
        hist_raw_probs: np.ndarray,
        hist_commit_ts: np.ndarray,
        hist_reveal_ts: np.ndarray,
        hist_true_labels: np.ndarray,
        current_time_ts: float,
        bootstrap_probs: np.ndarray | None = None,
        bootstrap_labels: np.ndarray | None = None,
    ) -> "DelayAwareCalibrator":
        """Fit matured Platt calibrator + causal Horvitz-Thompson censoring-bias prior shift."""
        p_h = np.asarray(hist_raw_probs, dtype=np.float64)
        ts_h = np.asarray(hist_commit_ts, dtype=np.float64)
        rev_h = np.asarray(hist_reveal_ts, dtype=np.float64)
        y_h = np.asarray(hist_true_labels, dtype=int)

        past = ts_h < current_time_ts
        p_h, ts_h, rev_h, y_h = p_h[past], ts_h[past], rev_h[past], y_h[past]

        age_days = (current_time_ts - ts_h) / SECONDS_PER_DAY
        # Strictly observable labels at current_time_ts: a bug is visible iff reveal_ts <= current_time_ts
        y_obs_now = ((y_h == 1) & (rev_h <= current_time_ts)).astype(int)

        # 1. Fit causal delay CDF strictly from past revealed positives
        self._delay_cdf.fit(ts_h, rev_h, y_h, current_time_ts)

        # 2. Matured set for unbiased Platt calibration (both age >= maturity_days AND verified)
        # Note: under empirical delay, clean commits have reveal_ts = ts + clean_maturity_days;
        # requiring (rev_h <= current_time_ts) OR (age_days >= maturity_days) for clean commits ensures
        # high completeness while excluding fresh unverified commits!
        cdf_vals = self._delay_cdf.cdf(age_days)
        matured_mask = (age_days >= self.maturity_days) & (cdf_vals >= 0.70)
        # Also handle fixed-step delay where cdf_vals == 1.0 iff age >= delay_days
        if self._delay_cdf._is_fixed_step:
            matured_mask = rev_h <= current_time_ts

        mat_p = p_h[matured_mask]
        mat_y = y_obs_now[matured_mask]

        if len(mat_p) >= self.min_labeled_samples:
            self._base_cal.fit(mat_p, mat_y)
            use_mat_y = mat_y[-self.rolling_window_size :]
        elif bootstrap_probs is not None and bootstrap_labels is not None:
            comb_p = np.concatenate([bootstrap_probs, mat_p])
            comb_y = np.concatenate([bootstrap_labels, mat_y])
            self._base_cal.fit(comb_p, comb_y)
            use_mat_y = comb_y[-self.rolling_window_size :]
        else:
            self._log_odds_shift = 0.0
            return self

        pi_matured = float(np.clip(np.mean(use_mat_y), 0.005, 0.50))

        # 3. Horvitz-Thompson censoring-bias corrected recent defect rate on partially observed band
        recent_mask = (age_days <= self.recent_window_days) & (cdf_vals >= self.min_cdf_floor)
        n_recent = int(recent_mask.sum())
        naive_recent_rate = (
            float(np.mean(y_obs_now[age_days <= self.recent_window_days]))
            if int((age_days <= self.recent_window_days).sum()) > 0
            else pi_matured
        )

        if n_recent >= 30:
            obs_pos_recent = y_obs_now[recent_mask].astype(np.float64)
            f_recent = np.clip(cdf_vals[recent_mask], self.min_cdf_floor, 1.0)
            # Horvitz-Thompson estimator: each observed bug at age dt counts as 1 / F_hat(dt) expected bugs
            ht_raw_rate = float(np.sum(obs_pos_recent / f_recent) / n_recent)
            ht_raw_rate = float(np.clip(ht_raw_rate, 0.005, 0.50))
            # Effective sample size scales with observation completeness F_hat(dt)
            n_eff = float(np.sum(f_recent))
            pi_shrunk = (n_eff * ht_raw_rate + self.shrinkage_strength * pi_matured) / (
                n_eff + self.shrinkage_strength
            )
            pi_shrunk = float(np.clip(pi_shrunk, 0.005, 0.50))
            raw_shift = float(logit_transform(np.array([pi_shrunk]))[0] - logit_transform(np.array([pi_matured]))[0])
            self._log_odds_shift = float(np.clip(self.prior_shift_damping * raw_shift, -1.2, 1.2))
        else:
            ht_raw_rate = pi_matured
            pi_shrunk = pi_matured
            self._log_odds_shift = 0.0

        self._diagnostics = {
            "n_matured_cal": int(len(use_mat_y)),
            "n_recent_ht": n_recent,
            "pi_matured": round(pi_matured, 5),
            "pi_naive_recent_observed": round(naive_recent_rate, 5),
            "pi_ht_corrected": round(ht_raw_rate, 5),
            "pi_ht_shrunk": round(pi_shrunk, 5),
            "log_odds_shift": round(self._log_odds_shift, 4),
            "delay_cdf_samples": int(self._delay_cdf._n_fit_samples),
        }
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply matured Platt calibration followed by censoring-bias prior shift in log-odds space."""
        p_mat = self._base_cal.transform(raw_probs)
        if abs(self._log_odds_shift) < 1e-8:
            return p_mat
        logits = logit_transform(p_mat) + self._log_odds_shift
        return np.clip(sigmoid_transform(logits), 1e-6, 1.0 - 1e-6)


def _safe_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p_c) + (1 - y) * np.log(1.0 - p_c)))


def evaluate_calibration_strategies_on_stream(
    df_full: pd.DataFrame,
    commit_preds_df: pd.DataFrame,
    scenario: DelayScenario,
    rolling_window_size: int = 1200,
    min_labeled_samples: int = 150,
    maturity_days: float = 120.0,
    recent_window_days: float = 180.0,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compare 4 strictly causal calibration strategies on saved out-of-time stream predictions.

    Strategies compared identically on every chronological window:
      1. `uncalibrated_raw`: Raw ensemble probability p_raw (no post-hoc calibration).
      2. `naive_recent_biased`: Rolling Platt fit on ALL recent past commits using currently observed
         labels (pending bugs treated as clean -> demonstrates severe censoring bias!).
      3. `matured_only_platt`: Rolling Platt fit ONLY on matured commits (`age >= maturity_days` / verified).
      4. `delay_aware_ht_platt`: ChronoGuard Contribution 1 — Matured Platt + Causal Horvitz-Thompson
         censoring-bias prior-shift correction.

    Returns:
        summary: Aggregate metrics, censoring-bias stats, and paired Wilcoxon tests.
        window_metrics_df: Per-window ECE, Brier, Log-Loss, Mean Bias, and prior diagnostics.
        calibrated_preds_df: Commit-level predictions with columns `p_raw`, `p_naive_cal`,
            `p_matured_cal`, `p_delay_aware_cal` (directly feeds Phase 2!).
    """
    # Align timestamps onto commit_preds_df strictly via commit_id
    ts_all = extract_unix_timestamps(df_full)
    ts_map = pd.Series(ts_all, index=df_full["commit_id"].astype(str).to_numpy())
    df_p = commit_preds_df.copy().reset_index(drop=True)
    df_p["timestamp_unix"] = df_p["commit_id"].astype(str).map(ts_map).to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(df_p["timestamp_unix"])):
        raise ValueError("Some commit_ids in commit_preds_df were not found in df_full.")

    y_all_p = df_p["y_true"].to_numpy(dtype=int)
    ts_p = df_p["timestamp_unix"].to_numpy(dtype=np.float64)
    rev_p, _ = assign_label_reveal_timestamps(ts_p, y_all_p, scenario=scenario, seed=seed)
    df_p["reveal_ts"] = rev_p

    # Allocate output columns
    n_total = len(df_p)
    p_naive_out = np.empty(n_total, dtype=np.float64)
    p_matured_out = np.empty(n_total, dtype=np.float64)
    p_delay_out = np.empty(n_total, dtype=np.float64)

    naive_cal = RollingCalibrator(
        method="platt",
        rolling_window_size=rolling_window_size,
        min_labeled_samples=min_labeled_samples,
    )
    matured_cal = RollingCalibrator(
        method="platt",
        rolling_window_size=rolling_window_size,
        min_labeled_samples=min_labeled_samples,
    )
    delay_cal = DelayAwareCalibrator(
        rolling_window_size=rolling_window_size,
        min_labeled_samples=min_labeled_samples,
        maturity_days=maturity_days,
        recent_window_days=recent_window_days,
    )

    hist_p: list[np.ndarray] = []
    hist_ts: list[np.ndarray] = []
    hist_rev: list[np.ndarray] = []
    hist_y: list[np.ndarray] = []

    win_rows: list[dict[str, Any]] = []
    strategy_names = ("uncalibrated_raw", "naive_recent_biased", "matured_only_platt", "delay_aware_ht_platt")

    for win_id, grp in df_p.groupby("window_id", sort=True):
        idx = grp.index.to_numpy()
        w_start_ts = float(grp["timestamp_unix"].min())
        p_raw_w = grp["p_raw"].to_numpy(dtype=np.float64)
        y_w = grp["y_true"].to_numpy(dtype=int)
        rev_w = grp["reveal_ts"].to_numpy(dtype=np.float64)
        ts_w = grp["timestamp_unix"].to_numpy(dtype=np.float64)

        diag_info: dict[str, Any] = {
            "pi_true_recent": float("nan"),
            "pi_naive_recent_observed": float("nan"),
            "pi_matured": float("nan"),
            "pi_ht_shrunk": float("nan"),
            "log_odds_shift": 0.0,
        }

        if hist_p:
            hp = np.concatenate(hist_p)
            hts = np.concatenate(hist_ts)
            hrev = np.concatenate(hist_rev)
            hy = np.concatenate(hist_y)

            age_days = (w_start_ts - hts) / SECONDS_PER_DAY
            y_obs_now = ((hy == 1) & (hrev <= w_start_ts)).astype(int)

            # Strategy 2: Naive recent calibration (treats unverified recent commits as clean -> biased!)
            naive_cal.fit(hp, y_obs_now)

            # Strategy 3: Matured-only calibration (excludes recent unverified commits)
            if scenario.kind == "fixed":
                mat_mask = hrev <= w_start_ts
            else:
                mat_mask = age_days >= maturity_days
            if int(mat_mask.sum()) >= min_labeled_samples:
                matured_cal.fit(hp[mat_mask], y_obs_now[mat_mask])

            # Strategy 4: Delay-Aware Calibration (Matured Platt + Causal HT prior correction)
            delay_cal.fit_causal(hp, hts, hrev, hy, current_time_ts=w_start_ts)
            diag_info.update(delay_cal._diagnostics)

            # Ground-truth recent rate (for offline bias visualization ONLY, never used by model)
            rec_mask = age_days <= recent_window_days
            if int(rec_mask.sum()) >= 20:
                diag_info["pi_true_recent"] = round(float(np.mean(hy[rec_mask])), 5)

        p_naive_w = naive_cal.transform(p_raw_w)
        p_matured_w = matured_cal.transform(p_raw_w)
        p_delay_w = delay_cal.transform(p_raw_w)

        p_naive_out[idx] = p_naive_w
        p_matured_out[idx] = p_matured_w
        p_delay_out[idx] = p_delay_w

        # Record out-of-time predictions into causal history AFTER predicting window win_id
        hist_p.append(p_raw_w)
        hist_ts.append(ts_w)
        hist_rev.append(rev_w)
        hist_y.append(y_w)

        # Skip initial cold-start windows before calibrators have enough history to activate
        cal_ready = bool(matured_cal._is_fitted and naive_cal._is_fitted)
        win_iso = pd.Timestamp(w_start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d")

        for s_name, probs_w in (
            ("uncalibrated_raw", p_raw_w),
            ("naive_recent_biased", p_naive_w),
            ("matured_only_platt", p_matured_w),
            ("delay_aware_ht_platt", p_delay_w),
        ):
            mean_bias = float(np.mean(probs_w) - np.mean(y_w))
            win_rows.append(
                {
                    "scenario": scenario.name,
                    "window_id": int(win_id),
                    "window_start": win_iso,
                    "calibrator_active": cal_ready,
                    "strategy": s_name,
                    "n_commits": int(len(y_w)),
                    "true_defect_rate": round(float(np.mean(y_w)), 5),
                    "mean_pred_prob": round(float(np.mean(probs_w)), 5),
                    "signed_bias": round(mean_bias, 5),
                    "abs_bias": round(abs(mean_bias), 5),
                    "ece": round(float(compute_ece(y_w, probs_w)), 5),
                    "brier": round(float(compute_brier_score(y_w, probs_w)), 5),
                    "log_loss": round(_safe_log_loss(y_w, probs_w), 5),
                    **diag_info,
                }
            )

    df_p["p_naive_cal"] = p_naive_out
    df_p["p_matured_cal"] = p_matured_out
    df_p["p_delay_aware_cal"] = p_delay_out

    win_df = pd.DataFrame(win_rows)
    active_df = win_df[win_df["calibrator_active"]].copy()
    eval_df = active_df if len(active_df) >= 20 else win_df

    strategy_summary: dict[str, Any] = {}
    for s_name in strategy_names:
        sub = eval_df[eval_df["strategy"] == s_name]
        strategy_summary[s_name] = {
            "n_active_windows": int(len(sub)),
            "ece_mean": round(float(sub["ece"].mean()), 4),
            "brier_mean": round(float(sub["brier"].mean()), 4),
            "log_loss_mean": round(float(sub["log_loss"].mean()), 4),
            "signed_bias_mean": round(float(sub["signed_bias"].mean()), 4),
            "abs_bias_mean": round(float(sub["abs_bias"].mean()), 4),
        }

    # Paired Wilcoxon tests: delay_aware_ht_platt vs naive_recent_biased & uncalibrated_raw
    wilcoxon_tests: dict[str, Any] = {}
    da_sub = eval_df[eval_df["strategy"] == "delay_aware_ht_platt"].set_index("window_id")
    for ref_name in ("naive_recent_biased", "uncalibrated_raw", "matured_only_platt"):
        ref_sub = eval_df[eval_df["strategy"] == ref_name].set_index("window_id")
        common = sorted(da_sub.index.intersection(ref_sub.index))
        wilcoxon_tests[ref_name] = {}
        for metric in ("ece", "brier", "log_loss", "abs_bias"):
            a = da_sub.loc[common, metric].to_numpy(dtype=np.float64)
            b = ref_sub.loc[common, metric].to_numpy(dtype=np.float64)
            diff = b - a  # positive means delay_aware is better (lower error)
            if len(diff) < 5 or np.allclose(diff, 0.0):
                pval = 1.0
            else:
                try:
                    _, pval = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                    pval = float(pval)
                except ValueError:
                    pval = 1.0
            wilcoxon_tests[ref_name][metric] = {
                "mean_reduction": round(float(np.mean(diff)), 5),
                "win_rate": round(float(np.mean(diff > 1e-12)), 4),
                "p_value": pval,
            }

    summary = {
        "scenario": scenario.name,
        "kind": scenario.kind,
        "maturity_days": maturity_days,
        "recent_window_days": recent_window_days,
        "strategies": strategy_summary,
        "wilcoxon_delay_aware_vs": wilcoxon_tests,
    }
    return summary, win_df, df_p


def save_phase1_calibration_plot(
    summary: dict[str, Any],
    win_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot (left) Censoring Bias Recovery over Time and (right) Calibration Error Comparison."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    da = win_df[(win_df["strategy"] == "delay_aware_ht_platt") & (win_df["calibrator_active"])].sort_values("window_id")
    if len(da) == 0:
        da = win_df[win_df["strategy"] == "delay_aware_ht_platt"].sort_values("window_id")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # Left: Recent true rate vs biased naive observed rate vs causal HT censoring-corrected estimate
    dates = pd.to_datetime(da["window_start"])
    ax1.plot(dates, da["pi_true_recent"] * 100.0, label="True Recent Defect Rate", color="#1a202c", linewidth=2.4)
    ax1.plot(
        dates,
        da["pi_naive_recent_observed"] * 100.0,
        label="Naive Observed Rate (Censoring Bias ↓)",
        color="#c53030",
        linestyle="--",
        linewidth=2.0,
    )
    ax1.plot(
        dates,
        da["pi_ht_shrunk"] * 100.0,
        label="ChronoGuard Delay-Aware Corrected Rate",
        color="#2b6cb0",
        linewidth=2.2,
    )
    ax1.set_title(f"Censoring Bias Under Verification Latency ({summary['scenario']})", fontweight="bold")
    ax1.set_xlabel("Chronological Window")
    ax1.set_ylabel("Recent Defect Rate (%)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Right: ECE and |Mean Bias| across the 4 strategies
    order = ["uncalibrated_raw", "naive_recent_biased", "matured_only_platt", "delay_aware_ht_platt"]
    labels = ["Uncalibrated\nRaw", "Naive Recent\n(Biased)", "Matured-Only\nPlatt", "ChronoGuard\nDelay-Aware"]
    eces = [summary["strategies"][k]["ece_mean"] for k in order]
    biases = [summary["strategies"][k]["abs_bias_mean"] for k in order]

    xs = np.arange(len(order))
    w = 0.36
    ax2.bar(xs - w / 2, eces, width=w, label="ECE (↓)", color="#3182ce", alpha=0.9)
    ax2.bar(xs + w / 2, biases, width=w, label="|Mean Calibration Bias| (↓)", color="#dd6b20", alpha=0.9)
    for i, (e, b) in enumerate(zip(eces, biases)):
        ax2.text(i - w / 2, e + 0.001, f"{e:.3f}", ha="center", va="bottom", fontsize=8)
        ax2.text(i + w / 2, b + 0.001, f"{b:.3f}", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Error (Lower is Better ↓)")
    ax2.set_title(f"Calibration Error & Bias Comparison ({summary['scenario']})", fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

"""Unit tests for Phase 1 (Contribution 1): Delay-Aware Calibration Signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.calibration.delay_aware import (
    CausalDelayCDF,
    DelayAwareCalibrator,
    evaluate_calibration_strategies_on_stream,
    save_phase1_calibration_plot,
)
from chronoguard.calibration.rolling import sigmoid_transform
from chronoguard.simulation.delayed_stream import DelayScenario, SECONDS_PER_DAY


def _make_drifting_delayed_stream(n_windows: int = 24, per_win: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a synthetic chronological stream with strong temporal prior drift & realistic logits."""
    rng = np.random.default_rng(2026)
    n = n_windows * per_win
    base_ts = pd.Timestamp("2010-01-01", tz="UTC")
    # ~1 commit every 0.75 days -> ~90 days per window
    ts_list = [base_ts + pd.Timedelta(hours=int(i * 18)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in ts_list], dtype=np.float64)
    window_ids = np.repeat(np.arange(n_windows), per_win)

    # Strong smooth prior shift: starts ~18% buggy, shifts down to ~6%, rises to ~15%
    phase = np.linspace(0, 2.2 * np.pi, n)
    prior_shift = 0.65 * np.cos(phase)
    signal = rng.normal(0.0, 1.1, size=n)
    true_logits = -2.2 + prior_shift + signal
    true_p = sigmoid_transform(true_logits)
    y = rng.binomial(1, true_p).astype(int)

    # Raw model logits lag slightly and are mildly overconfident
    raw_p = sigmoid_transform(-2.0 + 1.35 * signal)

    df_full = pd.DataFrame(
        {
            "commit_id": [f"p1_{i:05d}" for i in range(n)],
            "timestamp": ts_list,
            "timestamp_unix": ts_unix,
            "label": y,
        }
    )
    preds_df = pd.DataFrame(
        {
            "commit_id": df_full["commit_id"],
            "window_id": window_ids,
            "y_true": y,
            "effort_loc": rng.uniform(5.0, 200.0, size=n),
            "p_raw": raw_p,
            "p_cal": raw_p,
            "epistemic_std": rng.uniform(0.01, 0.08, size=n),
        }
    )
    return df_full, preds_df


def test_causal_delay_cdf_recovers_lognormal_and_fixed() -> None:
    rng = np.random.default_rng(7)
    n = 500
    t_now = 1_700_000_000.0
    # Commits aged 200..800 days before t_now
    ages_days = rng.uniform(200.0, 800.0, size=n)
    commit_ts = t_now - ages_days * SECONDS_PER_DAY
    y = np.ones(n, dtype=int)

    # LogNormal(median=60d, sigma=1.0)
    delays = np.clip(rng.lognormal(mean=np.log(60.0), sigma=1.0, size=n), 1.0, 365.0)
    reveal_ts = commit_ts + delays * SECONDS_PER_DAY

    cdf_est = CausalDelayCDF(min_cohort_age_days=180.0).fit(commit_ts, reveal_ts, y, current_time_ts=t_now)
    assert not cdf_est._is_fixed_step
    # Median ~60d should give F(60) close to 0.50
    f60 = float(cdf_est.cdf(60.0))
    assert 0.35 <= f60 <= 0.65, f"Expected F(60) ~ 0.50, got {f60}"
    assert float(cdf_est.cdf(10.0)) < f60 < float(cdf_est.cdf(250.0))

    # Fixed 90-day delay
    reveal_fixed = commit_ts + 90.0 * SECONDS_PER_DAY
    cdf_fixed = CausalDelayCDF().fit(commit_ts, reveal_fixed, y, current_time_ts=t_now)
    assert cdf_fixed._is_fixed_step
    assert float(cdf_fixed.cdf(89.0)) == 0.0
    assert float(cdf_fixed.cdf(90.0)) == 1.0


def test_delay_aware_calibrator_zero_future_leakage() -> None:
    rng = np.random.default_rng(13)
    n = 600
    t_now = 1_700_000_000.0
    ages = np.linspace(500.0, 1.0, n)
    commit_ts = t_now - ages * SECONDS_PER_DAY
    raw_p = rng.uniform(0.05, 0.70, size=n)
    y = rng.binomial(1, 0.15, size=n)
    delays = rng.uniform(20.0, 150.0, size=n)
    reveal_ts = commit_ts + delays * SECONDS_PER_DAY

    cal_a = DelayAwareCalibrator(min_labeled_samples=50, maturity_days=120.0)
    cal_a.fit_causal(raw_p, commit_ts, reveal_ts, y, current_time_ts=t_now)

    # Flip true labels of ALL unrevealed commits (reveal_ts > t_now) -> causal fit must be 100% identical!
    y_flipped = y.copy()
    unrevealed = reveal_ts > t_now
    assert np.any(unrevealed)
    y_flipped[unrevealed] = 1 - y_flipped[unrevealed]

    cal_b = DelayAwareCalibrator(min_labeled_samples=50, maturity_days=120.0)
    cal_b.fit_causal(raw_p, commit_ts, reveal_ts, y_flipped, current_time_ts=t_now)

    test_grid = np.linspace(0.05, 0.90, 20)
    np.testing.assert_allclose(cal_a.transform(test_grid), cal_b.transform(test_grid), atol=1e-12)


def test_phase1_stream_benchmark_corrects_censoring_bias_and_plots(tmp_path: Path) -> None:
    df_full, preds_df = _make_drifting_delayed_stream(n_windows=20, per_win=120)
    sc_emp = DelayScenario(
        name="delay_empirical",
        kind="empirical_lognormal",
        delay_days=90.0,
        empirical_median_days=60.0,
        empirical_sigma=1.15,
        empirical_max_days=365.0,
        clean_maturity_days=90.0,
    )

    summary, win_df, cal_preds = evaluate_calibration_strategies_on_stream(
        df_full=df_full,
        commit_preds_df=preds_df,
        scenario=sc_emp,
        rolling_window_size=600,
        min_labeled_samples=100,
        maturity_days=120.0,
        recent_window_days=180.0,
        seed=42,
    )

    s = summary["strategies"]
    # Naive recent calibration must show negative signed censoring bias (under-predicts bugs!)
    assert s["naive_recent_biased"]["signed_bias_mean"] < -0.005
    # Delay-aware calibration must slash absolute bias & ECE compared to naive recent biased calibration
    assert s["delay_aware_ht_platt"]["abs_bias_mean"] < s["naive_recent_biased"]["abs_bias_mean"]
    assert s["delay_aware_ht_platt"]["ece_mean"] < s["naive_recent_biased"]["ece_mean"]
    assert {"p_naive_cal", "p_matured_cal", "p_delay_aware_cal"}.issubset(cal_preds.columns)

    fig_path = save_phase1_calibration_plot(summary, win_df, tmp_path / "p1_cal.png")
    assert fig_path.exists() and fig_path.stat().st_size > 0

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "07_phase1_delay_aware_calibration.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 3


if __name__ == "__main__":
    import tempfile

    test_causal_delay_cdf_recovers_lognormal_and_fixed()
    test_delay_aware_calibrator_zero_future_leakage()
    with tempfile.TemporaryDirectory() as tmp:
        test_phase1_stream_benchmark_corrects_censoring_bias_and_plots(Path(tmp))
    print("All Phase 1 Delay-Aware Calibration tests passed!")

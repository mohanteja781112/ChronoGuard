"""Unit tests for Phase 2 (Reliability-Weighted Allocation) & Phase 3 (ChronoReplay Protocol)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.calibration.rolling import sigmoid_transform
from chronoguard.evaluation.protocol import (
    assign_drift_era,
    evaluate_chronoreplay_protocol,
    save_chronoreplay_protocol_plot,
)
from chronoguard.models.allocation import (
    AllocationConfig,
    DEFAULT_ALLOCATION_CONFIGS,
    compute_online_reliability,
    run_phase2_allocation_benchmark,
    save_phase2_allocation_plot,
    score_commits_with_allocation,
)
from chronoguard.simulation.delayed_stream import DelayScenario


def test_online_reliability_responds_to_calibration_drift() -> None:
    rng = np.random.default_rng(42)
    n = 600
    logits = rng.normal(-2.0, 1.3, size=n)
    p_true = sigmoid_transform(logits)
    y = rng.binomial(1, p_true)

    # Well-calibrated predictions -> high reliability r_k
    r_good, diag_good = compute_online_reliability(p_true, y, min_samples=100)
    # Severely drifted / miscalibrated predictions -> sharp drop in r_k
    p_drifted = sigmoid_transform(logits + 1.5)
    r_bad, diag_bad = compute_online_reliability(p_drifted, y, min_samples=100)

    assert r_good > 0.55
    assert r_bad < r_good - 0.15
    assert diag_bad["recent_ece"] > diag_good["recent_ece"]


def test_adaptive_allocation_fallback_behavior() -> None:
    probs = np.array([0.25, 0.25])
    stds = np.array([0.02, 0.20])
    effort = np.array([20.0, 20.0])

    # Mode B (Uncertainty Audit): when r_k=1.0, penalizes high-uncertainty commit #1;
    # when r_k drops to 0.30, shifts conservatively to review high-uncertainty commit #1!
    cfg_unc = AllocationConfig(
        name="unc_audit",
        display_name="Unc Audit",
        mode="adaptive_uncertainty_audit",
        lambda_uncertainty=0.50,
        overhead_c0=15.0,
        uncertainty_audit_weight=1.60,
    )
    s_high_r = score_commits_with_allocation(probs, stds, effort, cfg_unc, reliability_r=1.0)
    s_low_r = score_commits_with_allocation(probs, stds, effort, cfg_unc, reliability_r=0.30)
    assert s_high_r[0] > s_high_r[1]  # Reliable -> prefer low-uncertainty commit
    assert s_low_r[1] > s_low_r[0]    # Unreliable -> audit high-uncertainty commit!

    # Mode A (Effort Fallback): when r_k drops, relative advantage of smaller commit over larger increases
    cfg_eff = AllocationConfig(
        name="eff_fb",
        display_name="Effort Fallback",
        mode="adaptive_effort_fallback",
        lambda_uncertainty=0.50,
        overhead_c0=15.0,
        effort_fallback_weight=0.60,
    )
    p2 = np.array([0.08, 0.30])
    s2 = np.array([0.02, 0.02])
    e2 = np.array([5.0, 200.0])
    ratio_high_r = score_commits_with_allocation(p2, s2, e2, cfg_eff, reliability_r=1.0)
    ratio_low_r = score_commits_with_allocation(p2, s2, e2, cfg_eff, reliability_r=0.30)
    assert (ratio_low_r[0] / ratio_low_r[1]) > (ratio_high_r[0] / ratio_high_r[1])


def test_phase2_and_phase3_end_to_end_and_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n_win, per_win = 16, 100
    n = n_win * per_win
    # Span 2007..2016 so all 3 drift eras are represented
    ts_list = [pd.Timestamp("2007-01-01", tz="UTC") + pd.Timedelta(days=int(i * 2.2)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in ts_list], dtype=np.float64)
    win_ids = np.repeat(np.arange(n_win), per_win)

    signal = rng.normal(0.0, 1.2, size=n)
    p_true = sigmoid_transform(-2.1 + signal)
    y = rng.binomial(1, p_true).astype(int)
    p_cal = np.clip(p_true + rng.normal(0.0, 0.04, size=n), 1e-4, 1.0 - 1e-4)
    effort = np.maximum(1.0, np.exp(2.8 + 0.5 * y + rng.normal(0, 0.7, size=n)))

    df_full = pd.DataFrame(
        {
            "commit_id": [f"p23_{i:05d}" for i in range(n)],
            "timestamp": ts_list,
            "timestamp_unix": ts_unix,
            "label": y,
        }
    )
    cal_preds = pd.DataFrame(
        {
            "commit_id": df_full["commit_id"],
            "window_id": win_ids,
            "y_true": y,
            "effort_loc": effort,
            "p_raw": p_cal,
            "p_delay_aware_cal": p_cal,
            "epistemic_std": rng.uniform(0.01, 0.12, size=n),
        }
    )
    sc = DelayScenario(name="delay_empirical", kind="empirical_lognormal", delay_days=90.0)

    # Phase 2
    p2_summary, p2_win_df, enriched = run_phase2_allocation_benchmark(
        df_full=df_full,
        calibrated_preds_df=cal_preds,
        scenario=sc,
        prob_col="p_delay_aware_cal",
        configs=DEFAULT_ALLOCATION_CONFIGS,
        seed=42,
    )
    assert len(p2_summary["overall"]) == len(DEFAULT_ALLOCATION_CONFIGS)
    assert 0.25 <= p2_summary["reliability_stats"]["min_r_k"] <= p2_summary["reliability_stats"]["max_r_k"] <= 1.0
    f2 = save_phase2_allocation_plot(p2_summary, p2_win_df, tmp_path / "p2.png")
    assert f2.exists() and f2.stat().st_size > 0

    # Phase 3: ChronoReplay protocol
    assert assign_drift_era("2008-05-01") == "2006-2009 (Surge)"
    assert assign_drift_era("2012-05-01") == "2010-2014 (Mature)"
    assert assign_drift_era("2016-05-01") == "2015-2017 (Late)"

    prio_map = {c.display_name: f"prio_{c.name}" for c in DEFAULT_ALLOCATION_CONFIGS}
    p3_summary, cum_df, era_df = evaluate_chronoreplay_protocol(
        enriched_preds_df=enriched,
        strategy_prio_cols=prio_map,
        budget_pct=0.20,
        scenario_name="delay_empirical",
    )
    assert len(p3_summary["strategies"]) == len(DEFAULT_ALLOCATION_CONFIGS)
    assert len(era_df) >= 3 * len(DEFAULT_ALLOCATION_CONFIGS)
    # Cumulative bugs caught must be non-decreasing within each strategy
    for _, grp in cum_df.groupby("strategy"):
        assert np.all(np.diff(grp["cum_bugs_caught"].to_numpy()) >= 0)

    f3 = save_chronoreplay_protocol_plot(cum_df, era_df, tmp_path / "p3.png", budget_pct=0.20)
    assert f3.exists() and f3.stat().st_size > 0

    # Verify Notebook 8 JSON is valid
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "08_phase2_3_allocation_and_protocol.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 3


if __name__ == "__main__":
    import tempfile

    test_online_reliability_responds_to_calibration_drift()
    test_adaptive_allocation_fallback_behavior()
    with tempfile.TemporaryDirectory() as tmp:
        test_phase2_and_phase3_end_to_end_and_plots(Path(tmp))
    print("All Phase 2 & Phase 3 tests passed!")

"""Unit tests for Step 3: evaluation metrics, zero-leakage delayed stream, and baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.evaluation.metrics import (
    compute_brier_score,
    compute_ece,
    compute_ifa,
    compute_p_opt,
    compute_recall_at_effort,
    evaluate_predictions,
)
from chronoguard.models.baselines import (
    DEFAULT_BASELINES,
    run_step3_baseline_benchmark,
    save_delay_degradation_plot,
    save_effort_budget_plot,
)
from chronoguard.simulation.delayed_stream import (
    DelayScenario,
    SECONDS_PER_DAY,
    SimulationConfig,
    assign_label_reveal_timestamps,
    build_chronological_windows,
    extract_unix_timestamps,
    get_observed_training_data,
)


def _make_synthetic_stream(n: int = 420) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(123)
    base_ts = pd.Timestamp("2012-01-01", tz="UTC")
    # ~1 commit every 3 days -> ~3.5 years total
    timestamps = [base_ts + pd.Timedelta(days=int(i * 3)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in timestamps], dtype=np.float64)

    # Create genuine signal in both Kamei features and embeddings
    latent = rng.normal(0.0, 1.0, size=n)
    probs = 1.0 / (1.0 + np.exp(-(latent * 1.1 - 1.5)))
    labels = rng.binomial(1, probs).astype(int)

    data: dict[str, object] = {
        "commit_id": [f"c_{i:04d}" for i in range(n)],
        "project": rng.choice(["proj_a", "proj_b"], size=n),
        "timestamp": timestamps,
        "timestamp_unix": ts_unix,
        "label": labels,
    }
    for j, feat in enumerate(DEFAULT_KAMEI_FEATURES):
        if feat == "la":
            data[feat] = np.maximum(1.0, np.exp(3.0 + 0.6 * labels + rng.normal(0, 0.7, size=n)))
        elif feat == "ld":
            data[feat] = np.maximum(0.0, np.exp(2.2 + 0.4 * labels + rng.normal(0, 0.6, size=n)))
        elif feat == "fix":
            data[feat] = rng.binomial(1, 0.25, size=n)
        elif j == 0:
            data[feat] = latent + rng.normal(0, 0.8, size=n)
        else:
            data[feat] = rng.normal(0, 1.0, size=n)
    data["effort_loc"] = np.maximum(1.0, np.asarray(data["la"]) + np.asarray(data["ld"]))

    df = pd.DataFrame(data)
    emb = rng.normal(0.0, 1.0, size=(n, 32)).astype(np.float32)
    emb[:, 0] += latent.astype(np.float32) * 1.5
    emb[:, 1] -= latent.astype(np.float32) * 0.8
    return df, emb


def test_effort_and_calibration_metrics_exact() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    effort = np.array([10.0, 20.0, 50.0, 100.0, 100.0, 120.0])  # total = 400

    # Oracle effort-aware ranking: smallest buggy commits first
    oracle_score = np.array([10.0, 9.0, 4.0, 3.0, 2.0, 1.0])
    worst_score = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    assert abs(compute_p_opt(y, effort, oracle_score) - 1.0) < 1e-9
    assert abs(compute_p_opt(y, effort, worst_score) - 0.0) < 1e-9
    assert compute_ifa(y, oracle_score, effort) == 0.0
    assert compute_ifa(y, worst_score, effort) == 4.0

    # At 10% budget (40 LOC), oracle inspects commits 0 (10 LOC) & 1 (20 LOC) -> finds 2/2 bugs!
    res = compute_recall_at_effort(y, effort, oracle_score, budget_pct=0.10)
    assert abs(res["recall"] - 1.0) < 1e-9
    assert abs(res["precision"] - 1.0) < 1e-9

    # Calibration sanity: perfect probabilities have 0 Brier and 0 ECE
    perfect_p = y.astype(float)
    assert abs(compute_brier_score(y, perfect_p)) < 1e-12
    assert abs(compute_ece(y, perfect_p)) < 1e-12

    full = evaluate_predictions(y, np.array([0.9, 0.8, 0.2, 0.1, 0.1, 0.05]), effort, oracle_score)
    assert full["roc_auc"] == 1.0
    assert full["pr_auc"] == 1.0
    assert abs(full["p_opt"] - 1.0) < 1e-9


def test_strict_anti_leakage_and_delay_modes() -> None:
    df, _ = _make_synthetic_stream(n=420)
    ts = extract_unix_timestamps(df)
    y = df["label"].to_numpy(dtype=int)

    sim_cfg = SimulationConfig(warmup_fraction=0.25, window_days=120, min_window_commits=40, eval_end_date=None)
    warmup_idx, windows = build_chronological_windows(df, config=sim_cfg)
    assert len(windows) >= 4

    # Verify disjointness & strict temporal ordering across warmup and all windows
    seen = set(warmup_idx.tolist())
    for w in windows:
        w_set = set(w.eval_indices.tolist())
        assert seen.isdisjoint(w_set)
        seen.update(w_set)
        assert ts[w.eval_indices[0]] >= ts[warmup_idx[-1]]

    # Fixed 90-day delay checks
    sc90 = DelayScenario(name="delay_90d", kind="fixed", delay_days=90.0)
    reveal90, _ = assign_label_reveal_timestamps(ts, y, sc90, seed=42)

    for w in windows[2:]:
        mat_idx, y_mat, stats_mat = get_observed_training_data(
            ts, y, reveal90, w.start_ts, warmup_idx, mode="matured_only"
        )
        # Anti-leakage: no evaluation or future commit may appear in training
        assert np.all(ts[mat_idx] < w.start_ts)
        # Non-warmup matured commits must strictly satisfy delay >= 90 days
        non_warmup = np.setdiff1d(mat_idx, warmup_idx)
        if len(non_warmup) > 0:
            assert np.all(ts[non_warmup] <= w.start_ts - 90.0 * SECONDS_PER_DAY + 1e-6)
        assert np.array_equal(y_mat, y[mat_idx])

        # Naive-unverified includes pending commits with observed label = 0
        nv_idx, y_nv, stats_nv = get_observed_training_data(
            ts, y, reveal90, w.start_ts, warmup_idx, mode="naive_unverified"
        )
        assert np.all(ts[nv_idx] < w.start_ts)
        assert len(nv_idx) >= len(mat_idx)
        assert stats_nv["n_pending"] == stats_mat["n_pending"]
        # Every pending commit in naive mode must be labeled 0
        pending_in_nv = (reveal90[nv_idx] > w.start_ts) & (~np.isin(nv_idx, warmup_idx))
        assert np.all(y_nv[pending_in_nv] == 0)

    # Empirical lognormal delay checks
    sc_emp = DelayScenario(name="delay_empirical", kind="empirical_lognormal")
    reveal_emp, delays_emp = assign_label_reveal_timestamps(ts, y, sc_emp, seed=42)
    assert np.all(delays_emp >= 1.0)
    assert np.all(reveal_emp >= ts + SECONDS_PER_DAY)


def test_step3_baselines_end_to_end(tmp_path: Path) -> None:
    df, emb = _make_synthetic_stream(n=360)
    sim_cfg = SimulationConfig(
        warmup_fraction=0.30,
        window_days=180,
        min_window_commits=40,
        eval_end_date=None,
        pca_components=8,
        pca_refit_every_windows=2,
    )
    scenarios = [
        DelayScenario(name="delay_0d", kind="fixed", delay_days=0.0),
        DelayScenario(name="delay_90d", kind="fixed", delay_days=90.0),
        DelayScenario(name="delay_empirical", kind="empirical_lognormal"),
    ]
    summary, win_df = run_step3_baseline_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        sim_config=sim_cfg,
        delay_scenarios=scenarios,
        baselines=DEFAULT_BASELINES,
        budgets=(0.10, 0.20),
        seed=42,
        use_sklearn_fallback=True,
        verbose=False,
    )

    assert len(summary["scenarios"]) == 3
    assert len(win_df) == 3 * len(DEFAULT_BASELINES) * summary["simulation"]["num_windows"]
    for b in DEFAULT_BASELINES:
        assert b.name in summary["scenarios"]["delay_90d"]["baselines"]
        m = summary["scenarios"]["delay_90d"]["baselines"][b.name]["window_mean_std"]
        assert 0.0 <= m["roc_auc"]["mean"] <= 1.0
        assert 0.0 <= m["p_opt"]["mean"] <= 1.0

    # Verify plots generate cleanly
    p1 = save_delay_degradation_plot(summary, tmp_path / "delay_deg.png")
    p2 = save_effort_budget_plot(summary, tmp_path / "effort_budget.png", scenario_name="delay_90d", budgets=(0.10, 0.20))
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0

    # Verify Notebook 3 JSON is valid
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "03_delayed_feedback_baselines.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 5


if __name__ == "__main__":
    import tempfile

    test_effort_and_calibration_metrics_exact()
    test_strict_anti_leakage_and_delay_modes()
    with tempfile.TemporaryDirectory() as tmp:
        test_step3_baselines_end_to_end(Path(tmp))
    print("All Step 3 tests passed!")

"""Unit tests for Step 4: rolling calibration, delayed-feedback weighting, and ChronoGuard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.calibration.rolling import RollingCalibrator, logit_transform, sigmoid_transform
from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.evaluation.metrics import compute_ece
from chronoguard.models.baselines import DEFAULT_BASELINES, run_step3_baseline_benchmark
from chronoguard.models.chronoguard import (
    ChronoGuardConfig,
    compute_delayed_feedback_training_set,
    compute_uncertainty_guided_utility,
    run_chronoguard_benchmark,
    save_chronoguard_vs_baselines_plot,
    save_reliability_and_uncertainty_plot,
)
from chronoguard.simulation.delayed_stream import (
    DelayScenario,
    SECONDS_PER_DAY,
    SimulationConfig,
    assign_label_reveal_timestamps,
    build_chronological_windows,
    extract_unix_timestamps,
)


def _make_synthetic_stream(n: int = 380) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(2026)
    base_ts = pd.Timestamp("2011-01-01", tz="UTC")
    timestamps = [base_ts + pd.Timedelta(days=int(i * 4)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in timestamps], dtype=np.float64)

    latent = rng.normal(0.0, 1.0, size=n)
    # Introduce mild temporal prior drift across the stream
    time_drift = np.linspace(0.3, -0.5, n)
    probs = 1.0 / (1.0 + np.exp(-(latent * 1.2 - 1.4 + time_drift)))
    labels = rng.binomial(1, probs).astype(int)

    data: dict[str, object] = {
        "commit_id": [f"cg_{i:04d}" for i in range(n)],
        "project": rng.choice(["proj_a", "proj_b", "proj_c"], size=n),
        "timestamp": timestamps,
        "timestamp_unix": ts_unix,
        "label": labels,
    }
    for j, feat in enumerate(DEFAULT_KAMEI_FEATURES):
        if feat == "la":
            data[feat] = np.maximum(1.0, np.exp(2.8 + 0.7 * labels + rng.normal(0, 0.7, size=n)))
        elif feat == "ld":
            data[feat] = np.maximum(0.0, np.exp(2.0 + 0.4 * labels + rng.normal(0, 0.6, size=n)))
        elif feat == "nf":
            data[feat] = np.maximum(1.0, rng.poisson(3, size=n).astype(float))
        elif feat == "fix":
            data[feat] = rng.binomial(1, 0.25, size=n)
        elif j == 0:
            data[feat] = latent + rng.normal(0, 0.7, size=n)
        else:
            data[feat] = rng.normal(0, 1.0, size=n)
    data["effort_loc"] = np.maximum(1.0, np.asarray(data["la"]) + np.asarray(data["ld"]))

    df = pd.DataFrame(data)
    emb = rng.normal(0.0, 1.0, size=(n, 24)).astype(np.float32)
    emb[:, 0] += latent.astype(np.float32) * 1.6
    emb[:, 1] -= latent.astype(np.float32) * 0.9
    return df, emb


def test_rolling_calibrator_reduces_ece_on_miscalibrated_probs() -> None:
    rng = np.random.default_rng(99)
    n = 1000
    true_logits = rng.normal(-2.0, 1.2, size=n)
    true_p = sigmoid_transform(true_logits)
    y = rng.binomial(1, true_p)

    # Simulate severe overconfidence + upward prior shift (like class-weighted GBDT)
    miscal_p = sigmoid_transform(true_logits * 1.6 + 1.2)
    ece_before = compute_ece(y[500:], miscal_p[500:])

    for method in ("platt", "temperature", "isotonic"):
        cal = RollingCalibrator(method=method, rolling_window_size=500, min_labeled_samples=100)
        cal.fit(miscal_p[:500], y[:500])
        assert cal._is_fitted
        p_cal = cal.transform(miscal_p[500:])
        assert np.all((p_cal > 0.0) & (p_cal < 1.0))
        ece_after = compute_ece(y[500:], p_cal)
        assert ece_after < ece_before * 0.5, f"{method} failed to slash ECE: {ece_before:.4f} -> {ece_after:.4f}"

    # Method 'none' is an exact identity
    cal_none = RollingCalibrator(method="none")
    cal_none.fit(miscal_p[:500], y[:500])
    np.testing.assert_allclose(cal_none.transform(miscal_p[500:]), np.clip(miscal_p[500:], 1e-6, 1 - 1e-6))


def test_delayed_feedback_weights_and_utility_ranking() -> None:
    df, _ = _make_synthetic_stream(n=300)
    ts = extract_unix_timestamps(df)
    y = df["label"].to_numpy(dtype=int)
    sim_cfg = SimulationConfig(warmup_fraction=0.25, window_days=120, min_window_commits=40, eval_end_date=None)
    warmup_idx, windows = build_chronological_windows(df, config=sim_cfg)

    sc90 = DelayScenario(name="delay_90d", kind="fixed", delay_days=90.0)
    reveal_ts, _ = assign_label_reveal_timestamps(ts, y, sc90, seed=42)
    cg_cfg = ChronoGuardConfig(
        use_recency_weighting=True,
        use_survival_pending_weighting=True,
        pending_max_weight=0.25,
    )

    w = windows[-1]
    tr_idx, y_tr, sw_tr, stats = compute_delayed_feedback_training_set(
        timestamps=ts,
        true_labels=y,
        reveal_ts=reveal_ts,
        current_time_ts=w.start_ts,
        warmup_indices=warmup_idx,
        cg_cfg=cg_cfg,
        scenario_delay_days=90.0,
    )
    # Zero future leakage
    assert np.all(ts[tr_idx] < w.start_ts)
    # Matured weights should be >= recency_min_weight and <= 1.0
    matured_w = sw_tr[: stats["n_matured"]]
    assert np.all((matured_w >= cg_cfg.recency_min_weight - 1e-9) & (matured_w <= 1.0 + 1e-9))
    # Recent matured commits must have strictly larger weight than oldest warmup commit
    assert matured_w[-1] > matured_w[0]
    # Pending weights must be strictly <= pending_max_weight
    if stats["n_pending_weighted"] > 0:
        pending_w = sw_tr[stats["n_matured"] :]
        assert np.all((pending_w > 0.0) & (pending_w <= cg_cfg.pending_max_weight + 1e-9))

    # Utility ranking sanity: fixes the 1-LOC false-alarm pathology!
    # Commit 0: noisy tiny 1-LOC clean commit (p=0.04, sigma=0.03, effort=1)
    # Commit 1: high-confidence 50-LOC buggy commit (p=0.85, sigma=0.04, effort=50)
    probs = np.array([0.04, 0.85])
    stds = np.array([0.03, 0.04])
    eff = np.array([1.0, 50.0])
    naive_density = probs / eff
    assert naive_density[0] > naive_density[1]  # Standard p/LOC falsely ranks tiny clean commit #1!
    cg_utility = compute_uncertainty_guided_utility(probs, stds, eff, lambda_uncertainty=0.5, overhead_c0=15.0)
    assert cg_utility[1] > cg_utility[0]  # ChronoGuard cleanly ranks the true high-risk commit #1!


def test_chronoguard_end_to_end_with_checkpointing_and_plots(tmp_path: Path) -> None:
    df, emb = _make_synthetic_stream(n=380)
    sim_cfg = SimulationConfig(
        warmup_fraction=0.30,
        window_days=180,
        min_window_commits=45,
        eval_end_date=None,
        pca_components=8,
        pca_refit_every_windows=2,
    )
    scenarios = [
        DelayScenario(name="delay_0d", kind="fixed", delay_days=0.0),
        DelayScenario(name="delay_90d", kind="fixed", delay_days=90.0),
    ]
    ckpt_dir = tmp_path / "step4_ckpt"
    cg_cfg = ChronoGuardConfig(
        calibration_window_size=400,
        calibration_min_samples=50,
    )

    summary1, win_df1, preds1 = run_chronoguard_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        cg_cfg=cg_cfg,
        sim_config=sim_cfg,
        delay_scenarios=scenarios,
        budgets=(0.10, 0.20),
        seed=42,
        checkpoint_dir=ckpt_dir,
        force_rerun=False,
        save_preds_for=("delay_90d",),
        use_sklearn_fallback=True,
        verbose=False,
    )
    assert "delay_0d" in summary1["scenarios"]
    assert "delay_90d" in summary1["scenarios"]
    assert "delay_90d" in preds1 and len(preds1["delay_90d"]) > 0
    assert len(win_df1) == 2 * summary1["simulation"]["num_windows"]

    # Re-run from checkpoint: must load cached outputs identically and instantaneously
    summary2, win_df2, preds2 = run_chronoguard_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        cg_cfg=cg_cfg,
        sim_config=sim_cfg,
        delay_scenarios=scenarios,
        budgets=(0.10, 0.20),
        seed=42,
        checkpoint_dir=ckpt_dir,
        force_rerun=False,
        save_preds_for=("delay_90d",),
        use_sklearn_fallback=True,
        verbose=False,
    )
    assert (
        summary1["scenarios"]["delay_90d"]["window_mean_std"]["pr_auc"]["mean"]
        == summary2["scenarios"]["delay_90d"]["window_mean_std"]["pr_auc"]["mean"]
    )
    assert len(win_df2) == len(win_df1)
    assert len(preds2["delay_90d"]) == len(preds1["delay_90d"])

    # Verify plots against Step 3 baseline summary + reliability diagram
    b_summary, _ = run_step3_baseline_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        sim_config=sim_cfg,
        delay_scenarios=scenarios,
        baselines=DEFAULT_BASELINES[:4],
        budgets=(0.10, 0.20),
        seed=42,
        use_sklearn_fallback=True,
        verbose=False,
    )
    p1 = save_chronoguard_vs_baselines_plot(summary1, b_summary, tmp_path / "cg_vs_base.png")
    p2 = save_reliability_and_uncertainty_plot(preds1["delay_90d"], tmp_path / "rel_unc.png")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0

    # Verify Notebook 4 JSON is valid
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "04_chronoguard_framework.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 5


if __name__ == "__main__":
    import tempfile

    test_rolling_calibrator_reduces_ece_on_miscalibrated_probs()
    test_delayed_feedback_weights_and_utility_ranking()
    with tempfile.TemporaryDirectory() as tmp:
        test_chronoguard_end_to_end_with_checkpointing_and_plots(Path(tmp))
    print("All Step 4 tests passed!")

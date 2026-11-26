"""Unit tests for Step 5: Wilcoxon + Holm + Cliff's delta, Pareto sweep, ablations, and LaTeX export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.evaluation.ablations import (
    run_pareto_sensitivity_sweep,
    run_step5_ablation_suite,
    save_ablation_bar_plot,
    save_longitudinal_drift_plot,
    save_pareto_frontier_plot,
)
from chronoguard.evaluation.statistics import (
    compute_cliffs_delta,
    export_ablation_latex,
    export_main_comparison_latex,
    export_statistical_tests_latex,
    holm_bonferroni_adjust,
    run_paired_significance_suite,
)
from chronoguard.models.baselines import DEFAULT_BASELINES, run_step3_baseline_benchmark
from chronoguard.models.chronoguard import ChronoGuardConfig, run_chronoguard_benchmark
from chronoguard.simulation.delayed_stream import DelayScenario, SimulationConfig


def _make_synthetic_stream(n: int = 380) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(77)
    base_ts = pd.Timestamp("2011-01-01", tz="UTC")
    timestamps = [base_ts + pd.Timedelta(days=int(i * 4)) for i in range(n)]
    ts_unix = np.array([t.timestamp() for t in timestamps], dtype=np.float64)

    latent = rng.normal(0.0, 1.0, size=n)
    probs = 1.0 / (1.0 + np.exp(-(latent * 1.2 - 1.5)))
    labels = rng.binomial(1, probs).astype(int)

    data: dict[str, object] = {
        "commit_id": [f"s5_{i:04d}" for i in range(n)],
        "project": rng.choice(["proj_a", "proj_b"], size=n),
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
    emb = rng.normal(0.0, 1.0, size=(n, 20)).astype(np.float32)
    emb[:, 0] += latent.astype(np.float32) * 1.5
    return df, emb


def test_cliffs_delta_and_holm_bonferroni_exact() -> None:
    d_pos, mag_pos = compute_cliffs_delta([10, 11, 12], [1, 2, 3])
    assert abs(d_pos - 1.0) < 1e-12 and mag_pos == "large"

    d_zero, mag_zero = compute_cliffs_delta([1, 2, 3], [1, 2, 3])
    assert abs(d_zero) < 1e-12 and mag_zero == "negligible"

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.03, 0.50])
    # Sorted: 0.001*4=0.004, 0.03*3=0.09, 0.04*2=0.08 -> clamped to 0.09, 0.50*1=0.50
    np.testing.assert_allclose(adj, [0.004, 0.09, 0.09, 0.50], atol=1e-12)


def test_step5_end_to_end_stats_pareto_ablations_and_latex(tmp_path: Path) -> None:
    df, emb = _make_synthetic_stream(n=380)
    sim_cfg = SimulationConfig(
        warmup_fraction=0.25,
        window_days=140,
        min_window_commits=35,
        eval_end_date=None,
        pca_components=8,
        pca_refit_every_windows=3,
    )
    sc90 = DelayScenario(name="delay_90d", kind="fixed", delay_days=90.0)

    b_summary, b_win_df = run_step3_baseline_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        sim_config=sim_cfg,
        delay_scenarios=[sc90],
        baselines=DEFAULT_BASELINES,
        budgets=(0.10, 0.20),
        seed=42,
        use_sklearn_fallback=True,
        verbose=False,
    )
    cg_summary, cg_win_df, preds = run_chronoguard_benchmark(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        cg_cfg=ChronoGuardConfig(calibration_window_size=200, calibration_min_samples=40),
        sim_config=sim_cfg,
        delay_scenarios=[sc90],
        budgets=(0.10, 0.20),
        seed=42,
        save_preds_for=("delay_90d",),
        use_sklearn_fallback=True,
        verbose=False,
    )

    # 1. Paired Wilcoxon + Holm + Cliff's delta
    sig_df = run_paired_significance_suite(cg_win_df, b_win_df)
    assert len(sig_df) > 0
    assert {"p_value_holm", "cliffs_delta", "effect_magnitude", "sig"}.issubset(sig_df.columns)

    # 2. Instant Pareto sweep on saved commit predictions
    pareto_df = run_pareto_sensitivity_sweep(
        preds["delay_90d"],
        scenario_name="delay_90d",
        c0_values=(0.0, 10.0, 25.0),
        lambda_values=(0.0, 0.50),
        budgets=(0.10, 0.20),
    )
    assert len(pareto_df) == 6
    assert {"overhead_c0", "lambda_uncertainty", "ifa", "recall_at_20pct", "p_opt"}.issubset(pareto_df.columns)

    # 3. Complete ablation suite (5 post-hoc + 3 training ablations = 8 rows) + checkpoint resume
    ckpt5 = tmp_path / "step5_ckpt"
    abl_df = run_step5_ablation_suite(
        df=df,
        embeddings=emb,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        scenarios=[sc90],
        full_commit_preds=preds,
        sim_config=sim_cfg,
        budgets=(0.10, 0.20),
        seed=42,
        checkpoint_dir=ckpt5,
        use_sklearn_fallback=True,
        verbose=False,
    )
    assert len(abl_df) == 8
    assert "chronoguard_full" in set(abl_df["variant"])
    assert "ablation_no_ensemble_lgbm_only" in set(abl_df["variant"])

    # 4. LaTeX tables & figures
    t1 = export_main_comparison_latex(cg_summary, b_summary, sig_df, tmp_path / "t1.tex")
    t2 = export_statistical_tests_latex(sig_df, tmp_path / "t2.tex")
    t3 = export_ablation_latex(abl_df, tmp_path / "t3.tex")
    for t in (t1, t2, t3):
        txt = t.read_text(encoding="utf-8")
        assert r"\begin{table*}" in txt and r"\end{table*}" in txt

    f1 = save_pareto_frontier_plot(pareto_df, tmp_path / "pareto.png")
    f2 = save_ablation_bar_plot(abl_df, tmp_path / "abl.png", scenario_name="delay_90d")
    f3 = save_longitudinal_drift_plot(cg_win_df, b_win_df, tmp_path / "drift.png", scenario_name="delay_90d")
    for f in (f1, f2, f3):
        assert f.exists() and f.stat().st_size > 0

    # 5. Notebook 5 JSON valid
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "05_ablations_and_significance.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 6


if __name__ == "__main__":
    import tempfile

    test_cliffs_delta_and_holm_bonferroni_exact()
    with tempfile.TemporaryDirectory() as tmp:
        test_step5_end_to_end_stats_pareto_ablations_and_latex(Path(tmp))
    print("All Step 5 tests passed!")

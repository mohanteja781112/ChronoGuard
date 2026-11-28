"""Evaluation metrics, statistical tests, ablations, and LaTeX table exporters."""

from .ablations import (
    build_training_ablation_configs,
    evaluate_posthoc_ranking_variant,
    run_pareto_sensitivity_sweep,
    run_step5_ablation_suite,
    save_ablation_bar_plot,
    save_longitudinal_drift_plot,
    save_pareto_frontier_plot,
)
from .metrics import (
    compute_brier_score,
    compute_ece,
    compute_effort_curve_area,
    compute_ifa,
    compute_p_opt,
    compute_recall_at_effort,
    evaluate_predictions,
)
from .protocol import (
    assign_drift_era,
    evaluate_chronoreplay_protocol,
    save_chronoreplay_protocol_plot,
)
from .statistics import (
    compute_cliffs_delta,
    export_ablation_latex,
    export_main_comparison_latex,
    export_statistical_tests_latex,
    holm_bonferroni_adjust,
    run_paired_significance_suite,
    significance_stars,
)

__all__ = [
    "assign_drift_era",
    "build_training_ablation_configs",
    "compute_brier_score",
    "compute_cliffs_delta",
    "compute_ece",
    "compute_effort_curve_area",
    "compute_ifa",
    "compute_p_opt",
    "compute_recall_at_effort",
    "evaluate_chronoreplay_protocol",
    "evaluate_posthoc_ranking_variant",
    "evaluate_predictions",
    "export_ablation_latex",
    "export_main_comparison_latex",
    "export_statistical_tests_latex",
    "holm_bonferroni_adjust",
    "run_paired_significance_suite",
    "run_pareto_sensitivity_sweep",
    "run_step5_ablation_suite",
    "save_ablation_bar_plot",
    "save_chronoreplay_protocol_plot",
    "save_longitudinal_drift_plot",
    "save_pareto_frontier_plot",
    "significance_stars",
]

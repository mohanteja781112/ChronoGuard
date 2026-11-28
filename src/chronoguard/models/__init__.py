"""Baseline and ChronoGuard models for chronological delayed-feedback JIT defect prediction."""

from .allocation import (
    AllocationConfig,
    DEFAULT_ALLOCATION_CONFIGS,
    compute_online_reliability,
    run_phase2_allocation_benchmark,
    save_phase2_allocation_plot,
    score_commits_with_allocation,
)
from .baselines import (
    BaselineSpec,
    DEFAULT_BASELINES,
    run_step3_baseline_benchmark,
    save_delay_degradation_plot,
    save_effort_budget_plot,
)
from .chronoguard import (
    ChronoGuardConfig,
    compute_delayed_feedback_training_set,
    compute_uncertainty_guided_utility,
    run_chronoguard_benchmark,
    run_chronoguard_scenario,
    save_chronoguard_vs_baselines_plot,
    save_reliability_and_uncertainty_plot,
)

__all__ = [
    "AllocationConfig",
    "BaselineSpec",
    "DEFAULT_ALLOCATION_CONFIGS",
    "DEFAULT_BASELINES",
    "compute_online_reliability",
    "run_phase2_allocation_benchmark",
    "run_step3_baseline_benchmark",
    "save_delay_degradation_plot",
    "save_effort_budget_plot",
    "save_phase2_allocation_plot",
    "score_commits_with_allocation",
    "ChronoGuardConfig",
    "compute_delayed_feedback_training_set",
    "compute_uncertainty_guided_utility",
    "run_chronoguard_benchmark",
    "run_chronoguard_scenario",
    "save_chronoguard_vs_baselines_plot",
    "save_reliability_and_uncertainty_plot",
]

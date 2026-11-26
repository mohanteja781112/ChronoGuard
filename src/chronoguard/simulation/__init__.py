"""Chronological streaming and verification-latency (delayed-feedback) simulation engine."""

from .delayed_stream import (
    ChronologicalWindow,
    DelayScenario,
    SimulationConfig,
    assign_label_reveal_timestamps,
    build_chronological_windows,
    get_observed_training_data,
)

__all__ = [
    "ChronologicalWindow",
    "DelayScenario",
    "SimulationConfig",
    "assign_label_reveal_timestamps",
    "build_chronological_windows",
    "get_observed_training_data",
]

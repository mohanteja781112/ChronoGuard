"""Configuration loading and path resolution for local and Google Colab environments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved canonical directories for the ChronoGuard project."""

    root: Path
    configs: Path
    data_raw: Path
    data_processed: Path
    data_embeddings: Path
    results_metrics: Path
    results_figures: Path
    results_tables: Path
    paper: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "ProjectPaths":
        base = Path(root).expanduser().resolve()
        paths = cls(
            root=base,
            configs=base / "configs",
            data_raw=base / "data" / "raw",
            data_processed=base / "data" / "processed",
            data_embeddings=base / "data" / "embeddings",
            results_metrics=base / "results" / "metrics",
            results_figures=base / "results" / "figures",
            results_tables=base / "results" / "tables",
            paper=base / "paper",
        )
        return paths

    def ensure_directories(self) -> None:
        """Create any missing workspace output directories."""
        for directory in (
            self.configs,
            self.data_raw,
            self.data_processed,
            self.data_embeddings,
            self.results_metrics,
            self.results_figures,
            self.results_tables,
            self.paper,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def detect_project_root(explicit_root: str | Path | None = None) -> Path:
    """Detect the project root directory across local PC and Google Colab."""
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()

    # Walk upward from this file: src/chronoguard/config.py -> repo root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs" / "experiment_config.yaml").exists():
        return candidate

    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / "configs" / "experiment_config.yaml").exists():
            return parent

    return cwd


def load_config(config_path: str | Path | None = None, root: str | Path | None = None) -> dict[str, Any]:
    """Load the central YAML experiment configuration."""
    if config_path is None:
        project_root = detect_project_root(root)
        config_path = project_root / "configs" / "experiment_config.yaml"
    else:
        config_path = Path(config_path).expanduser().resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found at: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(data).__name__}")
    return data

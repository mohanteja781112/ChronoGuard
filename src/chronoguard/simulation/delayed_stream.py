"""Strict chronological stream builder and delayed-feedback (verification latency) simulator.

Models real-world JIT defect prediction under verification latency (Cabral et al. ICSE '19):
- Fixed verification-latency scenarios D in {0, 30, 60, 90, 180} days.
- Empirical heavy-tailed defect discovery latency (LogNormal calibrated to Cabral ICSE '19).
- Explicit right-censoring cutoff (e.g., 2017-12-31 on JIT-Defects4J) to prevent end-of-history
  SZZ censoring artifacts from distorting chronological evaluation.
- Zero-leakage invariant: no commit with timestamp >= window_start ever enters training, scaling,
  PCA fitting, or calibration; matured labels satisfy reveal_timestamp <= window_start.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class DelayScenario:
    """Specification of a verification-latency scenario."""

    name: str
    kind: Literal["fixed", "empirical_lognormal"] = "fixed"
    delay_days: float = 0.0
    # For empirical_lognormal (calibrated to Cabral ICSE'19: median ~60 days, heavy right tail):
    # Buggy commits reveal after LogNormal(median=60d, sigma=1.15); clean commits require
    # waiting_days maturity before being confidently treated as verified clean.
    empirical_median_days: float = 60.0
    empirical_sigma: float = 1.15
    empirical_max_days: float = 365.0
    clean_maturity_days: float = 90.0


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for chronological stream windowing."""

    warmup_fraction: float = 0.20
    window_days: int = 90
    min_window_commits: int = 50
    eval_end_date: str | None = "2017-12-31"  # Avoids 2018-2019 SZZ right-censoring tail
    pca_components: int = 64
    pca_refit_every_windows: int = 4  # Refit strictly-past PCA every ~1 year (4 quarterly windows)


@dataclass(frozen=True)
class ChronologicalWindow:
    """A single chronological evaluation window."""

    window_id: int
    start_ts: float  # Unix seconds (inclusive)
    end_ts: float  # Unix seconds (exclusive on next window)
    start_iso: str
    end_iso: str
    eval_indices: np.ndarray  # Row indices into the chronological DataFrame


def build_standard_delay_scenarios(
    fixed_days: tuple[int, ...] = (0, 30, 60, 90, 180),
    include_empirical: bool = True,
) -> list[DelayScenario]:
    """Build the canonical ChronoGuard delay scenarios from config."""
    scenarios = [
        DelayScenario(name=f"delay_{d}d", kind="fixed", delay_days=float(d))
        for d in fixed_days
    ]
    if include_empirical:
        scenarios.append(
            DelayScenario(
                name="delay_empirical",
                kind="empirical_lognormal",
                delay_days=90.0,
                empirical_median_days=60.0,
                empirical_sigma=1.15,
                empirical_max_days=365.0,
                clean_maturity_days=90.0,
            )
        )
    return scenarios


def extract_unix_timestamps(df: pd.DataFrame) -> np.ndarray:
    """Extract monotonically non-decreasing UTC unix timestamps in float64 seconds."""
    if "timestamp_unix" in df.columns and df["timestamp_unix"].notna().all():
        ts = df["timestamp_unix"].to_numpy(dtype=np.float64)
    elif "timestamp" in df.columns:
        dt = pd.to_datetime(df["timestamp"], utc=True)
        ts = (dt.astype("int64") / 1e9).to_numpy(dtype=np.float64)
    else:
        raise ValueError("DataFrame must contain 'timestamp' or 'timestamp_unix'.")

    if np.any(np.diff(ts) < -1e-6):
        raise ValueError("DataFrame timestamps must be sorted in non-decreasing chronological order.")
    return ts


def build_chronological_windows(
    df: pd.DataFrame,
    config: SimulationConfig | None = None,
) -> tuple[np.ndarray, list[ChronologicalWindow]]:
    """Split a chronologically sorted DataFrame into an initial warmup slice and evaluation windows.

    Returns:
        warmup_indices: Integer row indices belonging to the initial warmup history.
        windows: Ordered list of ChronologicalWindow objects strictly after warmup.
    """
    cfg = config or SimulationConfig()
    ts = extract_unix_timestamps(df)
    n = len(df)
    if n < 20:
        raise ValueError(f"Dataset too small ({n} rows) for chronological windowing.")

    # Optional right-censoring cutoff (e.g. 2017-12-31 for JIT-Defects4J)
    if cfg.eval_end_date is not None:
        cutoff_ts = float(pd.Timestamp(cfg.eval_end_date, tz="UTC").timestamp())
        eligible_mask = ts <= cutoff_ts
    else:
        eligible_mask = np.ones(n, dtype=bool)

    eligible_indices = np.flatnonzero(eligible_mask)
    if len(eligible_indices) < 20:
        raise ValueError("Too few commits remain before eval_end_date.")

    n_warmup = max(10, int(round(len(eligible_indices) * cfg.warmup_fraction)))
    warmup_indices = eligible_indices[:n_warmup]
    stream_indices = eligible_indices[n_warmup:]

    if len(stream_indices) == 0:
        raise ValueError("No post-warmup commits available for chronological evaluation.")

    window_sec = float(cfg.window_days) * SECONDS_PER_DAY
    windows: list[ChronologicalWindow] = []

    cursor = 0
    win_id = 0
    while cursor < len(stream_indices):
        win_start_ts = float(ts[stream_indices[cursor]])
        target_end_ts = win_start_ts + window_sec

        # Advance until we pass target_end_ts AND collect at least min_window_commits
        end_cursor = cursor
        while end_cursor < len(stream_indices):
            cur_ts = float(ts[stream_indices[end_cursor]])
            if cur_ts >= target_end_ts and (end_cursor - cursor) >= cfg.min_window_commits:
                break
            end_cursor += 1

        # If remaining tail after end_cursor is smaller than min_window_commits, merge into this window
        if 0 < (len(stream_indices) - end_cursor) < cfg.min_window_commits:
            end_cursor = len(stream_indices)

        eval_idx = stream_indices[cursor:end_cursor]
        actual_end_ts = float(ts[eval_idx[-1]])
        windows.append(
            ChronologicalWindow(
                window_id=win_id,
                start_ts=win_start_ts,
                end_ts=actual_end_ts,
                start_iso=pd.Timestamp(win_start_ts, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                end_iso=pd.Timestamp(actual_end_ts, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                eval_indices=eval_idx,
            )
        )
        win_id += 1
        cursor = end_cursor

    return warmup_indices, windows


def assign_label_reveal_timestamps(
    timestamps: np.ndarray,
    labels: np.ndarray,
    scenario: DelayScenario,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-commit label verification (reveal) timestamps under a delay scenario.

    Returns:
        reveal_ts: Unix timestamp when commit i's label becomes reliably verified.
            - For fixed delay D: `reveal_ts[i] = timestamps[i] + D * 86400`.
            - For empirical_lognormal:
                * Buggy commits (y=1) are discovered at `timestamps[i] + delta_i` where
                  `delta_i ~ clip(LogNormal(ln(median), sigma), 1d, max_days)`.
                * Clean commits (y=0) are verified as matured clean after `clean_maturity_days`.
        delay_days_per_commit: Realized delay in days per commit (for diagnostics & Step 4 survival weighting).
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    y = np.asarray(labels, dtype=int)

    if scenario.kind == "fixed":
        delay_days = np.full(len(ts), float(scenario.delay_days), dtype=np.float64)
        reveal_ts = ts + delay_days * SECONDS_PER_DAY
        return reveal_ts, delay_days

    if scenario.kind == "empirical_lognormal":
        rng = np.random.default_rng(seed)
        mu = float(np.log(max(scenario.empirical_median_days, 1.0)))
        sampled_bug_delays = rng.lognormal(mean=mu, sigma=float(scenario.empirical_sigma), size=len(ts))
        sampled_bug_delays = np.clip(sampled_bug_delays, 1.0, float(scenario.empirical_max_days))

        delay_days = np.where(y == 1, sampled_bug_delays, float(scenario.clean_maturity_days))
        reveal_ts = ts + delay_days * SECONDS_PER_DAY
        return reveal_ts, delay_days

    raise ValueError(f"Unknown delay scenario kind: {scenario.kind}")


def get_observed_training_data(
    timestamps: np.ndarray,
    true_labels: np.ndarray,
    reveal_ts: np.ndarray,
    current_time_ts: float,
    warmup_indices: np.ndarray,
    mode: Literal["matured_only", "naive_unverified", "warmup_only"] = "matured_only",
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return the exact training indices and observed labels visible at `current_time_ts`.

    Guarantees ZERO future leakage: every returned index satisfies `timestamps[idx] < current_time_ts`
    (or is in `warmup_indices`, which strictly precedes all evaluation windows).

    Modes:
        - `warmup_only`: Returns only `warmup_indices` with their true labels (static offline baseline).
        - `matured_only`: Returns all strictly-past commits whose label has already been verified
          (`reveal_ts <= current_time_ts`), plus warmup commits (so initial model always has history).
        - `naive_unverified`: Returns ALL strictly-past commits (`timestamps < current_time_ts`).
          Commits already verified (`reveal_ts <= current_time_ts`) carry their true label `y`;
          commits NOT yet verified (`reveal_ts > current_time_ts`) are naively observed as `0`
          (clean-assumed production behavior -> false-negative label noise under delay!).
    """
    if mode == "warmup_only":
        idx = np.asarray(warmup_indices, dtype=np.int64)
        y_obs = true_labels[idx].astype(int)
        stats = {
            "n_train": int(len(idx)),
            "n_matured": int(len(idx)),
            "n_pending": 0,
            "n_hidden_bugs": 0,
        }
        return idx, y_obs, stats

    past_mask = timestamps < current_time_ts
    matured_mask = past_mask & (reveal_ts <= current_time_ts)
    pending_mask = past_mask & (reveal_ts > current_time_ts)

    # Always include warmup history as already-matured initial training data
    warmup_mask = np.zeros(len(timestamps), dtype=bool)
    warmup_mask[warmup_indices] = True

    if mode == "matured_only":
        selected_mask = matured_mask | warmup_mask
        idx = np.flatnonzero(selected_mask)
        y_obs = true_labels[idx].astype(int)
        stats = {
            "n_train": int(len(idx)),
            "n_matured": int(len(idx)),
            "n_pending": int(pending_mask.sum()),
            "n_hidden_bugs": int(true_labels[pending_mask].sum()),
        }
        return idx, y_obs, stats

    if mode == "naive_unverified":
        selected_mask = past_mask | warmup_mask
        idx = np.flatnonzero(selected_mask)
        # Verified past commits (and warmup) reveal their true label; pending commits look clean (0)
        is_verified = (reveal_ts[idx] <= current_time_ts) | warmup_mask[idx]
        y_obs = np.where(is_verified, true_labels[idx], 0).astype(int)
        hidden_bugs = int(((~is_verified) & (true_labels[idx] == 1)).sum())
        stats = {
            "n_train": int(len(idx)),
            "n_matured": int(is_verified.sum()),
            "n_pending": int((~is_verified).sum()),
            "n_hidden_bugs": hidden_bugs,
        }
        return idx, y_obs, stats

    raise ValueError(f"Unsupported training observation mode: {mode}")

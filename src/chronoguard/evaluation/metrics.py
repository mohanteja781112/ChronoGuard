"""Discrimination, effort-aware review-budget, and probabilistic calibration metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score


def _validate_arrays(
    y_true: Sequence[int] | np.ndarray,
    *arrays: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, ...]:
    y = np.asarray(y_true, dtype=int).ravel()
    out = [y]
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float64).ravel()
        if len(a) != len(y):
            raise ValueError(f"Array length mismatch: expected {len(y)}, got {len(a)}.")
        out.append(a)
    return tuple(out)


def _rank_order(priority_score: np.ndarray, effort: np.ndarray) -> np.ndarray:
    """Sort commits by priority_score descending, breaking ties by smaller effort ascending."""
    return np.lexsort((effort, -priority_score))


def compute_recall_at_effort(
    y_true: Sequence[int] | np.ndarray,
    effort: Sequence[float] | np.ndarray,
    priority_score: Sequence[float] | np.ndarray,
    budget_pct: float = 0.20,
) -> dict[str, float]:
    """Compute Recall@B%Effort, Precision@B%Effort, and PCI@B%Effort under a fixed LOC budget.

    Commits are inspected sequentially in descending order of `priority_score` until
    cumulative inspection effort reaches `budget_pct * total_effort`.
    """
    y, eff, score = _validate_arrays(y_true, effort, priority_score)
    n = len(y)
    if n == 0:
        return {"recall": float("nan"), "precision": float("nan"), "pci": float("nan"), "inspected_commits": 0.0}

    eff = np.maximum(eff, 1.0)
    total_effort = float(eff.sum())
    total_bugs = int(y.sum())
    budget_loc = float(budget_pct) * total_effort

    order = _rank_order(score, eff)
    cum_effort = np.cumsum(eff[order])
    selected_mask = cum_effort <= budget_loc

    # Always inspect at least the single top-ranked commit if budget_pct > 0 and budget_loc > 0
    if not np.any(selected_mask) and budget_pct > 0:
        selected_mask[0] = True

    n_inspected = int(selected_mask.sum())
    bugs_found = int(y[order][selected_mask].sum())

    recall = float(bugs_found / total_bugs) if total_bugs > 0 else float("nan")
    precision = float(bugs_found / n_inspected) if n_inspected > 0 else 0.0
    pci = float(n_inspected / n)
    return {
        "recall": recall,
        "precision": precision,
        "pci": pci,
        "inspected_commits": float(n_inspected),
    }


def compute_effort_curve_area(
    y_sorted: np.ndarray,
    eff_sorted: np.ndarray,
) -> float:
    """Compute normalized area under the cumulative-effort vs. cumulative-defect-recall curve."""
    total_bugs = float(y_sorted.sum())
    total_eff = float(eff_sorted.sum())
    if total_bugs <= 0 or total_eff <= 0:
        return float("nan")

    x = np.concatenate(([0.0], np.cumsum(eff_sorted) / total_eff))
    y = np.concatenate(([0.0], np.cumsum(y_sorted) / total_bugs))
    return float(np.trapezoid(y, x))


def compute_p_opt(
    y_true: Sequence[int] | np.ndarray,
    effort: Sequence[float] | np.ndarray,
    priority_score: Sequence[float] | np.ndarray,
) -> float:
    """Compute effort-aware P_opt (Mende & Koschke 2010; Kamei et al. TSE 2013).

    P_opt = 1 - (Area(Optimal) - Area(Model)) / (Area(Optimal) - Area(Worst))
    Returns 1.0 for an oracle effort-aware ranking and 0.0 for the worst possible ranking.
    """
    y, eff, score = _validate_arrays(y_true, effort, priority_score)
    total_bugs = int(y.sum())
    if len(y) == 0 or total_bugs == 0 or total_bugs == len(y):
        return float("nan")

    eff = np.maximum(eff, 1.0)

    # Model ranking
    model_order = _rank_order(score, eff)
    area_model = compute_effort_curve_area(y[model_order], eff[model_order])

    # Optimal ranking: buggy (1) first by smallest effort, then clean (0) by smallest effort
    opt_order = np.lexsort((eff, -y))
    area_opt = compute_effort_curve_area(y[opt_order], eff[opt_order])

    # Worst ranking: clean (0) first by largest effort, then buggy (1) by largest effort
    worst_order = np.lexsort((-eff, y))
    area_worst = compute_effort_curve_area(y[worst_order], eff[worst_order])

    denom = area_opt - area_worst
    if abs(denom) < 1e-12:
        return float("nan")
    return float(1.0 - (area_opt - area_model) / denom)


def compute_ifa(
    y_true: Sequence[int] | np.ndarray,
    priority_score: Sequence[float] | np.ndarray,
    effort: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Compute Initial False Alarms (IFA): number of clean commits inspected before the first true bug."""
    if effort is None:
        y, score = _validate_arrays(y_true, priority_score)
        order = np.argsort(-score, kind="mergesort")
    else:
        y, eff, score = _validate_arrays(y_true, effort, priority_score)
        order = _rank_order(score, np.maximum(eff, 1.0))

    y_ranked = y[order]
    bug_positions = np.flatnonzero(y_ranked == 1)
    if len(bug_positions) == 0:
        return float("nan")
    return float(bug_positions[0])


def compute_brier_score(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> float:
    """Compute Brier score (mean squared probabilistic error; lower is better)."""
    y, p = _validate_arrays(y_true, y_prob)
    if len(y) == 0:
        return float("nan")
    p = np.clip(p, 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_ece(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins on [0, 1]."""
    y, p = _validate_arrays(y_true, y_prob)
    n = len(y)
    if n == 0:
        return float("nan")

    p = np.clip(p, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(p[mask].mean())
            avg_acc = float(y[mask].mean())
            ece_val += (count / n) * abs(avg_acc - avg_conf)
    return float(ece_val)


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    effort: Sequence[float] | np.ndarray,
    priority_score: Sequence[float] | np.ndarray | None = None,
    budgets: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    ece_bins: int = 15,
) -> dict[str, float]:
    """Compute the full ChronoGuard evaluation suite for a set of predictions.

    Args:
        y_true: Ground-truth binary defect labels {0, 1}.
        y_prob: Predicted defect probabilities in [0, 1] (used for AUC, Brier, ECE, F1).
        effort: Inspection effort per commit (LOC = la + ld, floor 1).
        priority_score: Optional ranking score for review prioritization (defaults to `y_prob`).
        budgets: Effort budget fractions to evaluate Recall@B%Effort, Precision@B%, and PCI@B%.
    """
    prio = y_prob if priority_score is None else priority_score
    y, p, eff, score = _validate_arrays(y_true, y_prob, effort, prio)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    eff = np.maximum(eff, 1.0)

    n = len(y)
    n_pos = int(y.sum())
    has_both_classes = (n_pos > 0) and (n_pos < n)

    metrics: dict[str, float] = {
        "n_commits": float(n),
        "n_buggy": float(n_pos),
        "defect_rate": float(n_pos / n) if n > 0 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if has_both_classes else float("nan"),
        "f1_at_05": float(f1_score(y, (p >= 0.5).astype(int), zero_division=0)) if n > 0 else float("nan"),
        "brier": compute_brier_score(y, p),
        "ece": compute_ece(y, p, n_bins=ece_bins),
        "log_loss": float(log_loss(y, p, labels=[0, 1])) if n > 0 else float("nan"),
        "p_opt": compute_p_opt(y, eff, score),
        "ifa": compute_ifa(y, score, eff),
    }

    for b in budgets:
        pct = int(round(b * 100))
        res = compute_recall_at_effort(y, eff, score, budget_pct=b)
        metrics[f"recall_at_{pct}pct"] = res["recall"]
        metrics[f"precision_at_{pct}pct"] = res["precision"]
        metrics[f"pci_at_{pct}pct"] = res["pci"]

    return metrics

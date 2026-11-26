"""Production ChronoGuard predictor bundle for scoring and verifying real-life commits."""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from chronoguard.calibration.rolling import RollingCalibrator
from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.evaluation.metrics import evaluate_predictions
from chronoguard.features.semantic import SemanticExtractionConfig, extract_semantic_embeddings
from chronoguard.models.chronoguard import (
    ChronoGuardConfig,
    build_commit_local_features,
    compute_uncertainty_guided_utility,
)
from chronoguard.simulation.delayed_stream import SECONDS_PER_DAY, extract_unix_timestamps


def _fit_member_model(
    member_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    seed: int = 42,
    use_sklearn_fallback: bool = False,
) -> tuple[str, Any]:
    """Fit and return a serializable `(member_name, model_or_tuple)` object."""
    if member_name == "lightgbm":
        if not use_sklearn_fallback:
            try:
                import lightgbm as lgb

                clf = lgb.LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    max_bin=127,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    min_child_samples=25,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    random_state=seed,
                    n_jobs=-1,
                    verbosity=-1,
                )
                clf.fit(x_train, y_train, sample_weight=sample_weight)
                return member_name, clf
            except ImportError:
                pass
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=seed,
        )
        clf.fit(x_train, y_train, sample_weight=sample_weight)
        return member_name, clf

    if member_name == "catboost":
        if not use_sklearn_fallback:
            try:
                from catboost import CatBoostClassifier

                clf = CatBoostClassifier(
                    iterations=240,
                    learning_rate=0.06,
                    depth=6,
                    l2_leaf_reg=5.0,
                    border_count=128,
                    random_seed=seed,
                    thread_count=-1,
                    verbose=0,
                    allow_writing_files=False,
                )
                clf.fit(x_train, y_train, sample_weight=sample_weight)
                return member_name, clf
            except ImportError:
                pass
        clf = ExtraTreesClassifier(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(x_train, y_train, sample_weight=sample_weight)
        return member_name, clf

    if member_name == "mlp":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train)
        use_es = len(y_train) >= 120 and int(y_train.sum()) >= 10
        clf = MLPClassifier(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            alpha=1e-2,
            batch_size=min(256, max(32, len(y_train) // 10)),
            learning_rate_init=1e-3,
            max_iter=30,
            early_stopping=use_es,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            fit_params = inspect.signature(clf.fit).parameters
            if "sample_weight" in fit_params:
                clf.fit(x_tr_s, y_train, sample_weight=sample_weight)
            else:
                clf.fit(x_tr_s, y_train)
        return member_name, (scaler, clf)

    raise ValueError(f"Unsupported ensemble member: {member_name}")


def _predict_member_model(member_name: str, model_obj: Any, x_eval: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
        if member_name == "mlp":
            scaler, clf = model_obj
            probs = clf.predict_proba(scaler.transform(x_eval))[:, 1]
        else:
            probs = model_obj.predict_proba(x_eval)[:, 1]
    return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)


class ChronoGuardPredictor:
    """Reusable production ChronoGuard inference bundle (PCA + 3-family ensemble + calibrator)."""

    def __init__(
        self,
        cg_cfg: ChronoGuardConfig,
        kamei_features: Sequence[str],
        pca_scaler: StandardScaler,
        pca_model: PCA,
        models: dict[str, Any],
        calibrator: RollingCalibrator,
        kamei_stats: dict[str, tuple[float, float]],
        semantic_model_name: str = "microsoft/codebert-base",
        semantic_max_length: int = 256,
        train_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.cg_cfg = cg_cfg
        self.kamei_features = list(kamei_features)
        self.pca_scaler = pca_scaler
        self.pca_model = pca_model
        self.models = models
        self.calibrator = calibrator
        self.kamei_stats = kamei_stats
        self.semantic_model_name = semantic_model_name
        self.semantic_max_length = semantic_max_length
        self.train_metadata = train_metadata or {}

    @classmethod
    def fit_from_dataset(
        cls,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        kamei_features: Sequence[str] = DEFAULT_KAMEI_FEATURES,
        cg_cfg: ChronoGuardConfig | None = None,
        pca_components: int = 64,
        cal_fraction: float = 0.12,
        seed: int = 42,
        semantic_model_name: str = "microsoft/codebert-base",
        semantic_max_length: int = 256,
        use_sklearn_fallback: bool = False,
    ) -> "ChronoGuardPredictor":
        """Train a deployable ChronoGuard bundle strictly chronologically (zero future leakage).

        Uses the chronological tail (`cal_fraction` of training commits) strictly out-of-time
        to fit the Platt calibrator, then fits the final production ensemble on 100% of the
        training commits with exponential recency weighting.
        """
        cg = cg_cfg or ChronoGuardConfig()
        n = len(df)
        if n < 60:
            raise ValueError(f"Need at least 60 training commits, got {n}.")

        ts = extract_unix_timestamps(df)
        y = df["label"].to_numpy(dtype=int)
        x_tab = build_commit_local_features(df, kamei_features, use_domain_ratios=cg.use_domain_ratios)

        # Compute baseline Kamei feature distributions for human-readable commit risk explanations
        kamei_stats: dict[str, tuple[float, float]] = {}
        for feat in kamei_features:
            if feat in df.columns:
                vals = pd.to_numeric(df[feat], errors="coerce").dropna().to_numpy(dtype=np.float64)
                kamei_stats[feat] = (float(np.mean(vals)), float(max(np.std(vals), 1e-6)))

        # Step A: Strictly chronological out-of-time split to calibrate probabilities
        split_idx = max(30, int(n * (1.0 - cal_fraction)))
        pca_scaler_cal = StandardScaler()
        eff_k = min(int(pca_components), split_idx, int(embeddings.shape[1]))
        pca_cal = PCA(n_components=eff_k, random_state=seed)
        emb_fit_pca = pca_cal.fit_transform(pca_scaler_cal.fit_transform(embeddings[:split_idx])).astype(np.float32)
        emb_val_pca = pca_cal.transform(pca_scaler_cal.transform(embeddings[split_idx:])).astype(np.float32)

        x_cal_fit = np.hstack([x_tab[:split_idx], emb_fit_pca])
        x_cal_val = np.hstack([x_tab[split_idx:], emb_val_pca])

        age_fit_days = np.maximum(0.0, (ts[split_idx] - ts[:split_idx]) / SECONDS_PER_DAY)
        w_fit = (
            np.clip(
                np.exp(-np.log(2.0) * age_fit_days / float(cg.recency_half_life_days)),
                float(cg.recency_min_weight),
                1.0,
            )
            if cg.use_recency_weighting
            else np.ones(split_idx, dtype=np.float64)
        )

        val_member_preds: list[np.ndarray] = []
        raw_weights = np.asarray(cg.member_weights[: len(cg.ensemble_members)], dtype=np.float64)
        weights = raw_weights / raw_weights.sum()
        for idx, m_name in enumerate(cg.ensemble_members):
            _, m_obj = _fit_member_model(
                m_name, x_cal_fit, y[:split_idx], w_fit, seed=seed + idx * 17, use_sklearn_fallback=use_sklearn_fallback
            )
            val_member_preds.append(_predict_member_model(m_name, m_obj, x_cal_val))

        p_val_raw = np.average(np.vstack(val_member_preds), axis=0, weights=weights)
        calibrator = RollingCalibrator(
            method=cg.calibration_method,
            rolling_window_size=max(len(p_val_raw), cg.calibration_window_size),
            min_labeled_samples=min(cg.calibration_min_samples, max(30, len(p_val_raw) // 2)),
        )
        calibrator.fit(p_val_raw, y[split_idx:])

        # Step B: Fit final production PCA + 3-family ensemble on 100% of training history
        pca_scaler_full = StandardScaler()
        eff_k_full = min(int(pca_components), n, int(embeddings.shape[1]))
        pca_full = PCA(n_components=eff_k_full, random_state=seed)
        emb_full_pca = pca_full.fit_transform(pca_scaler_full.fit_transform(embeddings)).astype(np.float32)
        x_full = np.hstack([x_tab, emb_full_pca])

        age_full_days = np.maximum(0.0, (ts[-1] - ts) / SECONDS_PER_DAY)
        w_full = (
            np.clip(
                np.exp(-np.log(2.0) * age_full_days / float(cg.recency_half_life_days)),
                float(cg.recency_min_weight),
                1.0,
            )
            if cg.use_recency_weighting
            else np.ones(n, dtype=np.float64)
        )

        final_models: dict[str, Any] = {}
        for idx, m_name in enumerate(cg.ensemble_members):
            _, m_obj = _fit_member_model(
                m_name, x_full, y, w_full, seed=seed + idx * 17, use_sklearn_fallback=use_sklearn_fallback
            )
            final_models[m_name] = m_obj

        meta = {
            "n_train_commits": int(n),
            "train_buggy_rate": round(float(y.mean()), 4),
            "train_start": str(pd.Timestamp(ts[0], unit="s", tz="UTC").strftime("%Y-%m-%d")),
            "train_end": str(pd.Timestamp(ts[-1], unit="s", tz="UTC").strftime("%Y-%m-%d")),
            "calibrator_fitted": bool(calibrator._is_fitted),
            "pca_components": int(eff_k_full),
        }
        return cls(
            cg_cfg=cg,
            kamei_features=kamei_features,
            pca_scaler=pca_scaler_full,
            pca_model=pca_full,
            models=final_models,
            calibrator=calibrator,
            kamei_stats=kamei_stats,
            semantic_model_name=semantic_model_name,
            semantic_max_length=semantic_max_length,
            train_metadata=meta,
        )

    def save(self, out_path: str | Path) -> Path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ChronoGuardPredictor":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ChronoGuardPredictor, loaded {type(obj).__name__}")
        return obj

    def _explain_commit_drivers(self, row: pd.Series) -> str:
        """Identify the top 3 human-readable process/effort risk signals for a single commit."""
        driver_descriptions = {
            "la": ("large lines added", True),
            "ld": ("large lines deleted", True),
            "nf": ("many files modified", True),
            "nd": ("many directories touched", True),
            "ns": ("cross-subsystem change", True),
            "entropy": ("high change scatter/entropy", True),
            "ndev": ("many past contributors on files", True),
            "nuc": ("high prior file churn", True),
            "lt": ("large modified files", True),
            "fix": ("bug-fix commit", True),
            "exp": ("low author experience", False),
            "sexp": ("low subsystem experience", False),
        }
        scored: list[tuple[float, str]] = []
        for feat, (label, high_is_risky) in driver_descriptions.items():
            if feat not in row or feat not in self.kamei_stats:
                continue
            val = float(row[feat])
            mean_v, std_v = self.kamei_stats[feat]
            z = (val - mean_v) / std_v
            risk_z = z if high_is_risky else -z
            if risk_z > 0.4:
                scored.append((risk_z, f"{label} ({feat}={val:g})"))
        scored.sort(key=lambda t: t[0], reverse=True)
        if not scored:
            return "semantic diff pattern / baseline profile"
        return "; ".join(desc for _, desc in scored[:3])

    def predict_commits(
        self,
        commits_df: pd.DataFrame,
        embeddings: np.ndarray | None = None,
        encoder_fn: Callable[[list[str], list[str]], np.ndarray] | None = None,
        high_risk_threshold: float = 0.35,
        medium_risk_threshold: float = 0.15,
    ) -> pd.DataFrame:
        """Score one or more real commits and return ranked review predictions + explanations."""
        df = commits_df.copy().reset_index(drop=True)
        if "effort_loc" not in df.columns:
            la = df["la"].fillna(0.0) if "la" in df.columns else 0.0
            ld = df["ld"].fillna(0.0) if "ld" in df.columns else 0.0
            df["effort_loc"] = np.maximum(1.0, la + ld)

        if embeddings is None:
            ext_cfg = SemanticExtractionConfig(
                model_name=self.semantic_model_name,
                max_length=self.semantic_max_length,
                batch_size=32,
                pooling="mean",
                use_fp16=True,
                sort_by_length=False,
            )
            emb, _ = extract_semantic_embeddings(
                df=df,
                config=ext_cfg,
                encoder_fn=encoder_fn,
                show_progress=False,
            )
        else:
            emb = np.asarray(embeddings, dtype=np.float32)

        x_tab = build_commit_local_features(df, self.kamei_features, use_domain_ratios=self.cg_cfg.use_domain_ratios)
        x_pca = self.pca_model.transform(self.pca_scaler.transform(emb)).astype(np.float32)
        x_full = np.hstack([x_tab, x_pca])

        members = self.cg_cfg.ensemble_members
        raw_weights = np.asarray(self.cg_cfg.member_weights[: len(members)], dtype=np.float64)
        weights = raw_weights / raw_weights.sum()

        per_member: dict[str, np.ndarray] = {}
        stack: list[np.ndarray] = []
        for m_name in members:
            pm = _predict_member_model(m_name, self.models[m_name], x_full)
            per_member[m_name] = pm
            stack.append(pm)

        mat = np.vstack(stack)
        p_raw = np.average(mat, axis=0, weights=weights)
        epistemic_std = np.std(mat, axis=0) if len(members) > 1 else np.zeros_like(p_raw)
        p_cal = self.calibrator.transform(p_raw)

        effort = np.maximum(df["effort_loc"].to_numpy(dtype=np.float64), 1.0)
        priority = compute_uncertainty_guided_utility(
            calibrated_probs=p_cal,
            epistemic_std=epistemic_std,
            effort=effort,
            lambda_uncertainty=self.cg_cfg.lambda_uncertainty,
            overhead_c0=self.cg_cfg.overhead_c0,
            effort_alpha=self.cg_cfg.effort_alpha,
        )

        # Rank descending by ChronoGuard priority score (1 = inspect first!)
        order = np.lexsort((effort, -priority))
        ranks = np.empty(len(df), dtype=int)
        ranks[order] = np.arange(1, len(df) + 1)

        tiers = [
            "HIGH" if p >= high_risk_threshold else ("MEDIUM" if p >= medium_risk_threshold else "LOW")
            for p in p_cal
        ]
        conf_labels = [
            "High Agreement" if s < 0.05 else ("Moderate Agreement" if s < 0.12 else "Uncertain (Models Disagree)")
            for s in epistemic_std
        ]
        drivers = [self._explain_commit_drivers(df.iloc[i]) for i in range(len(df))]

        out = pd.DataFrame(
            {
                "review_rank": ranks,
                "commit_id": df["commit_id"].astype(str) if "commit_id" in df.columns else [f"c_{i}" for i in range(len(df))],
                "project": df["project"].astype(str) if "project" in df.columns else "custom",
                "risk_tier": tiers,
                "p_cal": np.round(p_cal, 4),
                "p_raw": np.round(p_raw, 4),
                "epistemic_std": np.round(epistemic_std, 4),
                "confidence": conf_labels,
                "effort_loc": effort.astype(int),
                "priority_score": np.round(priority, 6),
                "top_risk_drivers": drivers,
                "commit_message": df["commit_message"].astype(str).str.slice(0, 90),
            }
        )
        for m_name, pm in per_member.items():
            out[f"p_{m_name}"] = np.round(pm, 4)

        return out.sort_values("review_rank").reset_index(drop=True)


def compute_verification_report(
    y_true: Sequence[int] | np.ndarray,
    pred_df: pd.DataFrame,
    thresholds: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    top_k_list: Sequence[int] = (10, 20, 50),
) -> dict[str, Any]:
    """Compute comprehensive accuracy, confusion matrix, top-K hit rate, and ranking metrics.

    Note: `pred_df` may be sorted by `review_rank`; pass `y_true` aligned with `pred_df` OR
    include a `y_true` column directly in `pred_df`.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p_cal = pred_df["p_cal"].to_numpy(dtype=np.float64)
    eff = pred_df["effort_loc"].to_numpy(dtype=np.float64)
    prio = pred_df["priority_score"].to_numpy(dtype=np.float64)

    ranking_metrics = evaluate_predictions(y_true=y, y_prob=p_cal, effort=eff, priority_score=prio)

    threshold_reports: list[dict[str, Any]] = []
    for thr in thresholds:
        y_hat = (p_cal >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
        threshold_reports.append(
            {
                "threshold": float(thr),
                "accuracy": round(float(accuracy_score(y, y_hat)), 4),
                "precision": round(float(precision_score(y, y_hat, zero_division=0)), 4),
                "recall": round(float(recall_score(y, y_hat, zero_division=0)), 4),
                "f1": round(float(f1_score(y, y_hat, zero_division=0)), 4),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "flagged_commits": int(tp + fp),
            }
        )

    # Top-K hit rate (both by calibrated probability and by ChronoGuard priority queue)
    order_prob = np.argsort(-p_cal)
    order_prio = np.lexsort((eff, -prio))
    top_k_hits: dict[str, dict[str, float]] = {}
    base_rate = float(y.mean()) if len(y) > 0 else 0.0
    for k in top_k_list:
        k_eff = min(int(k), len(y))
        if k_eff == 0:
            continue
        p_hit = float(y[order_prob[:k_eff]].mean())
        u_hit = float(y[order_prio[:k_eff]].mean())
        top_k_hits[f"top_{k_eff}"] = {
            "base_bug_rate": round(base_rate, 4),
            "precision_by_risk_prob": round(p_hit, 4),
            "lift_by_risk_prob": round(p_hit / max(base_rate, 1e-6), 2),
            "precision_by_priority_queue": round(u_hit, 4),
            "lift_by_priority_queue": round(u_hit / max(base_rate, 1e-6), 2),
        }

    return {
        "n_commits": int(len(y)),
        "n_buggy": int(y.sum()),
        "base_bug_rate": round(base_rate, 4),
        "ranking_and_calibration": {
            k: round(float(v), 4) if np.isfinite(v) else None for k, v in ranking_metrics.items()
        },
        "threshold_confusion_matrices": threshold_reports,
        "top_k_hit_rates": top_k_hits,
    }

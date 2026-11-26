"""Schema discovery, dataset unification, and chronological EDA for JIT defect datasets."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_KAMEI_FEATURES: tuple[str, ...] = (
    "ns",
    "nd",
    "nf",
    "entropy",
    "la",
    "ld",
    "lt",
    "fix",
    "ndev",
    "age",
    "nuc",
    "exp",
    "rexp",
    "sexp",
)

COMMIT_ID_CANDIDATES = ("commit_hash", "commit_id", "commit", "hash", "id")
LABEL_CANDIDATES = ("is_buggy_commit", "buggy", "is_buggy", "label", "target", "defect")
TIMESTAMP_CANDIDATES = (
    "author_date_unix_timestamp",
    "author_date",
    "commit_date",
    "timestamp",
    "date",
    "time",
)
PROJECT_CANDIDATES = ("project", "project_name", "repo", "repository")


def _is_metadata_path(path: Path) -> bool:
    """Return True for macOS archive metadata files (e.g., __MACOSX/ or ._foo.pkl)."""
    return "__MACOSX" in path.parts or path.name.startswith(".")


def discover_dataset_files(root_dir: str | Path) -> dict[str, list[Path]]:
    """Recursively discover data files grouped by extension, skipping archive metadata files."""
    root = Path(root_dir).expanduser().resolve()
    discovered: dict[str, list[Path]] = {"pkl": [], "csv": [], "parquet": [], "json": []}
    if not root.exists():
        return discovered
    for ext in discovered:
        discovered[ext] = sorted(p for p in root.rglob(f"*.{ext}") if not _is_metadata_path(p))
    return discovered


def inspect_pickle_object(pkl_path: str | Path) -> dict[str, Any]:
    """Safely inspect the structure of a pickle file without assuming its schema."""
    path = Path(pkl_path)
    try:
        obj = pd.read_pickle(path)
    except Exception:
        with path.open("rb") as fh:
            obj = pickle.load(fh)

    info: dict[str, Any] = {"file": str(path), "type": type(obj).__name__}
    if isinstance(obj, pd.DataFrame):
        info["shape"] = list(obj.shape)
        info["columns"] = [str(c) for c in obj.columns.tolist()]
        info["dtypes"] = {str(k): str(v) for k, v in obj.dtypes.items()}
    elif isinstance(obj, (list, tuple)):
        info["length"] = len(obj)
        info["element_summary"] = []
        for idx, item in enumerate(obj[:6]):
            item_info: dict[str, Any] = {"index": idx, "type": type(item).__name__}
            if hasattr(item, "__len__"):
                item_info["length"] = len(item)
            if isinstance(item, (list, tuple)) and len(item) > 0:
                item_info["first_item_type"] = type(item[0]).__name__
                item_info["first_item_preview"] = repr(item[0])[:160]
            info["element_summary"].append(item_info)
    elif isinstance(obj, dict):
        info["num_keys"] = len(obj)
        info["sample_keys"] = [str(k) for k in list(obj.keys())[:10]]
    return info


def _find_matching_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {str(c).lower(): str(c) for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _flatten_code_change(raw_code: Any) -> str:
    """Convert JIT-Fine code diff structures (dict/list/str) into a single clean text string."""
    if raw_code is None or (isinstance(raw_code, float) and np.isnan(raw_code)):
        return ""
    if isinstance(raw_code, str):
        return raw_code.strip()
    if isinstance(raw_code, dict):
        added = raw_code.get("added_code", [])
        removed = raw_code.get("removed_code", [])
        parts: list[str] = []
        if added:
            if isinstance(added, set):
                parts.extend(f"+ {line}" for line in sorted(added, key=str))
            elif isinstance(added, (list, tuple)):
                parts.extend(f"+ {line}" for line in added)
            else:
                parts.append(f"+ {added}")
        if removed:
            if isinstance(removed, set):
                parts.extend(f"- {line}" for line in sorted(removed, key=str))
            elif isinstance(removed, (list, tuple)):
                parts.extend(f"- {line}" for line in removed)
            else:
                parts.append(f"- {removed}")
        if parts:
            return "\n".join(parts)
        return " ".join(f"{k}: {v}" for k, v in raw_code.items())
    if isinstance(raw_code, (list, tuple, set)):
        items = sorted(raw_code, key=str) if isinstance(raw_code, set) else raw_code
        return "\n".join(_flatten_code_change(x) for x in items if x is not None)
    return str(raw_code)


def _parse_changes_pickle(changes_path: Path) -> pd.DataFrame:
    """Parse a JIT-Fine changes_*.pkl file into a DataFrame with commit_id, commit_message, code_diff."""
    with changes_path.open("rb") as fh:
        obj = pickle.load(fh)

    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
        cid_col = _find_matching_column(df.columns, COMMIT_ID_CANDIDATES)
        msg_col = _find_matching_column(df.columns, ("commit_message", "msg", "message"))
        code_col = _find_matching_column(df.columns, ("code_diff", "codes", "code", "diff"))
        out = pd.DataFrame(index=df.index)
        if cid_col:
            out["commit_id"] = df[cid_col].astype(str)
        if msg_col:
            out["commit_message"] = df[msg_col].fillna("").astype(str)
        if code_col:
            out["code_diff"] = df[code_col].map(_flatten_code_change)
        return out

    # Standard JIT-Fine format: list/tuple of 4 parallel lists -> [commit_hashes, labels, messages, codes]
    if isinstance(obj, (list, tuple)) and len(obj) >= 4:
        hashes, labels, messages, codes = obj[0], obj[1], obj[2], obj[3]
        return pd.DataFrame(
            {
                "commit_id": [str(h) for h in hashes],
                "changes_label": [int(y) for y in labels],
                "commit_message": ["" if m is None else str(m) for m in messages],
                "code_diff": [_flatten_code_change(c) for c in codes],
            }
        )

    raise ValueError(f"Unsupported changes pickle structure in {changes_path}: {type(obj).__name__}")


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse unix timestamps (seconds/ms) or ISO date strings into UTC datetime."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True, errors="coerce")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.8:
        median_val = float(numeric.dropna().median())
        unit = "ms" if median_val > 1e11 else "s"
        return pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")

    return pd.to_datetime(series, utc=True, errors="coerce")


def standardize_jit_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, timestamp, label, and effort_loc for ChronoGuard."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    # Commit ID
    cid_col = _find_matching_column(out.columns, COMMIT_ID_CANDIDATES)
    if cid_col and cid_col != "commit_id":
        out["commit_id"] = out[cid_col].astype(str)
    elif "commit_id" not in out.columns:
        out["commit_id"] = [f"commit_{i}" for i in range(len(out))]
    else:
        out["commit_id"] = out["commit_id"].astype(str)

    # Label
    label_col = _find_matching_column(out.columns, LABEL_CANDIDATES)
    if label_col is None:
        raise ValueError(f"Could not find defect label column in columns: {out.columns.tolist()}")
    out["label"] = pd.to_numeric(out[label_col], errors="coerce").fillna(0).astype(int)

    # Project
    proj_col = _find_matching_column(out.columns, PROJECT_CANDIDATES)
    if proj_col and proj_col != "project":
        out["project"] = out[proj_col].astype(str)
    elif "project" not in out.columns:
        out["project"] = "unknown"

    # Timestamp
    ts_col = _find_matching_column(out.columns, TIMESTAMP_CANDIDATES)
    if ts_col is not None:
        parsed_ts = _parse_timestamps(out[ts_col])
        out["timestamp"] = parsed_ts
        out["timestamp_unix"] = (parsed_ts.astype("int64") // 10**9).where(parsed_ts.notna(), np.nan)
    else:
        out["timestamp"] = pd.NaT
        out["timestamp_unix"] = np.nan

    # Normalize Kamei feature names to lowercase where matched case-insensitively
    lower_lookup = {c.lower(): c for c in out.columns}
    bool_map = {"true": 1, "1": 1, "1.0": 1, "yes": 1, "false": 0, "0": 0, "0.0": 0, "no": 0}
    for feat in DEFAULT_KAMEI_FEATURES:
        if feat not in out.columns and feat in lower_lookup:
            out[feat] = out[lower_lookup[feat]]
        if feat in out.columns:
            if feat == "fix":
                if pd.api.types.is_bool_dtype(out[feat]):
                    out[feat] = out[feat].astype(int)
                else:
                    mapped = out[feat].astype(str).str.strip().str.lower().map(bool_map)
                    out[feat] = mapped.fillna(pd.to_numeric(out[feat], errors="coerce")).fillna(0).astype(int)
            elif pd.api.types.is_bool_dtype(out[feat]):
                out[feat] = out[feat].astype(int)
            else:
                out[feat] = pd.to_numeric(out[feat], errors="coerce")

    # Inspection effort (LOC = la + ld, clipped below at 1 to avoid division by zero)
    if "la" in out.columns and "ld" in out.columns:
        out["effort_loc"] = (out["la"].fillna(0) + out["ld"].fillna(0)).clip(lower=1.0)
    elif "la" in out.columns:
        out["effort_loc"] = out["la"].fillna(0).clip(lower=1.0)
    else:
        out["effort_loc"] = 1.0

    # Ensure semantic text columns exist
    for text_col in ("commit_message", "code_diff"):
        if text_col not in out.columns:
            out[text_col] = ""
        else:
            out[text_col] = out[text_col].fillna("").astype(str)

    # Sort strictly chronologically whenever timestamps are available
    if out["timestamp"].notna().any():
        out = out.sort_values(by=["timestamp", "commit_id"], kind="mergesort").reset_index(drop=True)

    return out


def load_and_unify_jit_defects4j(extracted_dir: str | Path) -> pd.DataFrame:
    """Locate JIT-Defects4J split files, join features with code diffs/messages, and unify chronologically."""
    root = Path(extracted_dir).expanduser().resolve()

    # Prefer the canonical `jitfine` subdirectory (avoids cc2vec/deepjit list-formatted features_*.pkl)
    jitfine_dirs = sorted(
        p for p in root.rglob("jitfine") if p.is_dir() and not _is_metadata_path(p)
    )
    search_root = jitfine_dirs[0] if jitfine_dirs else root

    splits = ("train", "valid", "test")
    frames: list[pd.DataFrame] = []

    for split in splits:
        feat_matches = sorted(
            p
            for p in list(search_root.rglob(f"features_{split}.pkl"))
            + list(search_root.rglob(f"features_{split}.csv"))
            if not _is_metadata_path(p)
        )
        chg_matches = sorted(
            p for p in search_root.rglob(f"changes_{split}.pkl") if not _is_metadata_path(p)
        )

        if not feat_matches:
            continue

        # Select the first candidate that loads as a DataFrame
        feat_df = None
        for feat_path in feat_matches:
            candidate = pd.read_pickle(feat_path) if feat_path.suffix == ".pkl" else pd.read_csv(feat_path)
            if isinstance(candidate, pd.DataFrame):
                feat_df = candidate.copy()
                break
        if feat_df is None:
            continue

        feat_df["original_split"] = split

        if chg_matches:
            chg_df = _parse_changes_pickle(chg_matches[0])
            cid_col = _find_matching_column(feat_df.columns, COMMIT_ID_CANDIDATES)
            if cid_col and "commit_id" in chg_df.columns:
                feat_df["commit_id"] = feat_df[cid_col].astype(str)
                chg_dedup = chg_df.drop_duplicates(subset=["commit_id"])
                # Avoid _x/_y collision if feat_df already has commit_message
                has_msg = "commit_message" in feat_df.columns
                desired_cols = ("commit_id", "code_diff") if has_msg else ("commit_id", "commit_message", "code_diff")
                join_cols = [c for c in desired_cols if c in chg_dedup.columns]
                feat_df = feat_df.merge(chg_dedup[join_cols], on="commit_id", how="left")
                if has_msg and "commit_message" in chg_dedup.columns:
                    msg_map = chg_dedup.set_index("commit_id")["commit_message"]
                    empty_mask = feat_df["commit_message"].fillna("").astype(str).str.strip().eq("")
                    feat_df.loc[empty_mask, "commit_message"] = feat_df.loc[empty_mask, "commit_id"].map(msg_map).fillna("")
            elif len(chg_df) == len(feat_df):
                for col in ("commit_message", "code_diff"):
                    if col in chg_df.columns and col not in feat_df.columns:
                        feat_df[col] = chg_df[col].to_numpy()

        frames.append(feat_df)

    if not frames:
        raise FileNotFoundError(
            f"Could not find DataFrame features_{{train,valid,test}}.pkl/.csv under {search_root}. "
            "Run discover_dataset_files() to inspect the extracted archive layout."
        )

    combined = pd.concat(frames, ignore_index=True)
    return standardize_jit_dataframe(combined)


def compute_chronological_eda(
    df: pd.DataFrame,
    kamei_features: Sequence[str] = DEFAULT_KAMEI_FEATURES,
) -> dict[str, Any]:
    """Compute a reproducible JSON-serializable EDA report for Step 1."""
    n_rows = int(len(df))
    n_buggy = int(df["label"].sum()) if "label" in df.columns else 0
    defect_rate = float(n_buggy / n_rows) if n_rows > 0 else 0.0

    present_kamei = [f for f in kamei_features if f in df.columns]
    missing_kamei = [f for f in kamei_features if f not in df.columns]

    report: dict[str, Any] = {
        "total_commits": n_rows,
        "buggy_commits": n_buggy,
        "clean_commits": n_rows - n_buggy,
        "defect_rate": round(defect_rate, 6),
        "unique_commit_ids": int(df["commit_id"].nunique()) if "commit_id" in df.columns else n_rows,
        "duplicate_commit_ids": int(n_rows - df["commit_id"].nunique()) if "commit_id" in df.columns else 0,
        "num_projects": int(df["project"].nunique()) if "project" in df.columns else 0,
        "present_kamei_features": present_kamei,
        "missing_kamei_features": missing_kamei,
        "missing_values_top10": {
            str(k): int(v)
            for k, v in df.isna().sum().sort_values(ascending=False).head(10).items()
            if int(v) > 0
        },
    }

    if "original_split" in df.columns:
        split_summary = {}
        for split_name, grp in df.groupby("original_split", dropna=False):
            split_summary[str(split_name)] = {
                "count": int(len(grp)),
                "buggy": int(grp["label"].sum()),
                "defect_rate": round(float(grp["label"].mean()), 6),
            }
        report["original_splits"] = split_summary

    # Chronological coverage & temporal drift by year
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        valid_ts = df["timestamp"].dropna()
        span_days = float((valid_ts.max() - valid_ts.min()).total_seconds() / 86400.0)
        report["chronology"] = {
            "has_timestamps": True,
            "non_null_timestamps": int(valid_ts.shape[0]),
            "min_timestamp": valid_ts.min().isoformat(),
            "max_timestamp": valid_ts.max().isoformat(),
            "span_days": round(span_days, 2),
            "span_years": round(span_days / 365.25, 2),
            "is_monotonic_increasing": bool(valid_ts.is_monotonic_increasing),
        }
        yearly = (
            df.dropna(subset=["timestamp"])
            .assign(year=lambda x: x["timestamp"].dt.year)
            .groupby("year")
            .agg(commits=("label", "size"), buggy=("label", "sum"), defect_rate=("label", "mean"))
            .reset_index()
        )
        report["yearly_drift"] = [
            {
                "year": int(r.year),
                "commits": int(r.commits),
                "buggy": int(r.buggy),
                "defect_rate": round(float(r.defect_rate), 4),
            }
            for r in yearly.itertuples(index=False)
        ]
    else:
        report["chronology"] = {"has_timestamps": False}

    # Effort distribution
    if "effort_loc" in df.columns:
        eff = df["effort_loc"].dropna()
        quantiles = eff.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).to_dict()
        report["effort_loc_summary"] = {
            "mean": round(float(eff.mean()), 2),
            "std": round(float(eff.std()), 2),
            "min": round(float(eff.min()), 2),
            "max": round(float(eff.max()), 2),
            "quantiles": {str(k): round(float(v), 2) for k, v in quantiles.items()},
            "median_buggy": round(float(df.loc[df["label"] == 1, "effort_loc"].median()), 2)
            if n_buggy > 0
            else None,
            "median_clean": round(float(df.loc[df["label"] == 0, "effort_loc"].median()), 2)
            if (n_rows - n_buggy) > 0
            else None,
        }

    # Semantic text coverage
    for col in ("commit_message", "code_diff"):
        if col in df.columns:
            non_empty = df[col].astype(str).str.strip().str.len() > 0
            word_lens = df[col].astype(str).str.split().str.len()
            report[f"{col}_coverage"] = {
                "non_empty_fraction": round(float(non_empty.mean()), 4),
                "median_tokens": float(word_lens.median()),
                "p90_tokens": float(word_lens.quantile(0.9)),
            }

    return report


def save_eda_report(report: dict[str, Any], out_path: str | Path) -> Path:
    """Persist the Step 1 EDA summary dictionary to JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return path


def save_eda_plots(df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Generate diagnostic EDA figures for temporal drift and review effort distribution."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Temporal volume & defect rate evolution
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        yearly = (
            df.dropna(subset=["timestamp"])
            .assign(year=lambda x: x["timestamp"].dt.year)
            .groupby("year")
            .agg(commits=("label", "size"), defect_rate=("label", "mean"))
            .reset_index()
        )
        if len(yearly) >= 2:
            fig, ax1 = plt.subplots(figsize=(9, 4.2))
            ax1.bar(yearly["year"], yearly["commits"], alpha=0.35, color="#2b6cb0", label="Commits")
            ax1.set_xlabel("Year")
            ax1.set_ylabel("Commit Count", color="#2b6cb0")
            ax1.tick_params(axis="y", labelcolor="#2b6cb0")

            ax2 = ax1.twinx()
            ax2.plot(
                yearly["year"],
                yearly["defect_rate"] * 100.0,
                color="#c53030",
                marker="o",
                linewidth=2.0,
                label="Defect Rate (%)",
            )
            ax2.set_ylabel("Defect-Inducing Rate (%)", color="#c53030")
            ax2.tick_params(axis="y", labelcolor="#c53030")
            ax1.set_title("Chronological Commit Volume & Defect-Rate Evolution")
            fig.tight_layout()
            p1 = out / "step1_temporal_defect_rate.png"
            fig.savefig(p1, dpi=200)
            plt.close(fig)
            saved.append(p1)

    # 2. Effort (LOC) distribution: buggy vs clean
    if "effort_loc" in df.columns and "label" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        clean_eff = np.log1p(df.loc[df["label"] == 0, "effort_loc"].dropna())
        buggy_eff = np.log1p(df.loc[df["label"] == 1, "effort_loc"].dropna())
        ax.hist(clean_eff, bins=40, alpha=0.55, density=True, label="Clean commits", color="#3182ce")
        ax.hist(buggy_eff, bins=40, alpha=0.55, density=True, label="Defect-inducing commits", color="#e53e3e")
        ax.set_xlabel("log(1 + Effort LOC)  [LA + LD]")
        ax.set_ylabel("Density")
        ax.set_title("Inspection Effort Distribution: Clean vs. Defect-Inducing Commits")
        ax.legend()
        fig.tight_layout()
        p2 = out / "step1_effort_distribution.png"
        fig.savefig(p2, dpi=200)
        plt.close(fig)
        saved.append(p2)

    return saved

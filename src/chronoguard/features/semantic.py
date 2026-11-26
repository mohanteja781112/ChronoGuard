"""CodeBERT / UniXcoder semantic embedding extraction and leakage-free chronological PCA."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


@dataclass(frozen=True)
class SemanticExtractionConfig:
    """Configuration for frozen transformer semantic representation extraction."""

    model_name: str = "microsoft/codebert-base"
    max_length: int = 256
    batch_size: int = 64
    pooling: str = "mean"  # 'mean' (masked mean pooling) or 'cls'
    use_fp16: bool = True
    normalize_l2: bool = False
    sort_by_length: bool = True
    max_msg_chars: int = 1000
    max_diff_chars: int = 8000


def _sanitize_text_pair(message: Any, diff: Any, max_msg_chars: int, max_diff_chars: int) -> tuple[str, str]:
    """Clean and pre-truncate extreme strings before tokenization to keep CPU tokenization fast."""
    msg = "" if message is None or (isinstance(message, float) and np.isnan(message)) else str(message).strip()
    code = "" if diff is None or (isinstance(diff, float) and np.isnan(diff)) else str(diff).strip()
    if len(msg) > max_msg_chars:
        msg = msg[:max_msg_chars]
    if len(code) > max_diff_chars:
        code = code[:max_diff_chars]
    return msg, code


def _batched_order(messages: Sequence[str], diffs: Sequence[str], sort_by_length: bool) -> np.ndarray:
    """Return an index permutation sorted by approximate character length to minimize padding."""
    n = len(messages)
    if not sort_by_length or n <= 1:
        return np.arange(n, dtype=np.int64)
    lengths = np.fromiter((len(m) + len(d) for m, d in zip(messages, diffs)), dtype=np.int64, count=n)
    return np.argsort(lengths, kind="mergesort")


def extract_semantic_embeddings(
    df: pd.DataFrame,
    config: SemanticExtractionConfig | None = None,
    device: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_every_batches: int = 50,
    encoder_fn: Callable[[list[str], list[str]], np.ndarray] | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract fixed-size semantic embeddings for every commit in `df` preserving exact row order.

    Args:
        df: Unified chronological DataFrame containing `commit_message` and `code_diff`.
        config: SemanticExtractionConfig specifying model, max_length, batch_size, pooling, etc.
        device: Torch device ('cuda', 'cpu', or None for auto-detection).
        checkpoint_path: Optional path to a `.npz` checkpoint file for crash-safe resumption.
        checkpoint_every_batches: Save intermediate progress every N batches when checkpoint_path is set.
        encoder_fn: Optional custom batch encoder `(msgs, diffs) -> np.ndarray[B, D]` (for testing/mocking).
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        embeddings: float32 array of shape `(len(df), hidden_dim)` aligned 1-to-1 with `df`.
        metadata: JSON-serializable extraction metadata & norm diagnostics.
    """
    cfg = config or SemanticExtractionConfig()
    if "commit_message" not in df.columns or "code_diff" not in df.columns:
        raise ValueError("DataFrame must contain 'commit_message' and 'code_diff' columns.")

    n_rows = len(df)
    if n_rows == 0:
        raise ValueError("Cannot extract embeddings from an empty DataFrame.")

    clean_pairs = [
        _sanitize_text_pair(m, d, cfg.max_msg_chars, cfg.max_diff_chars)
        for m, d in zip(df["commit_message"].tolist(), df["code_diff"].tolist())
    ]
    messages = [p[0] for p in clean_pairs]
    diffs = [p[1] for p in clean_pairs]

    order = _batched_order(messages, diffs, sort_by_length=cfg.sort_by_length)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_rows, dtype=np.int64)

    active_device = device or "custom"
    if encoder_fn is None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        active_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModel.from_pretrained(cfg.model_name)
        model.eval()
        model.to(active_device)
        use_amp = bool(cfg.use_fp16 and active_device.startswith("cuda"))

        def _hf_encode(batch_msgs: list[str], batch_diffs: list[str]) -> np.ndarray:
            encoded = tokenizer(
                batch_msgs,
                batch_diffs,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(active_device, non_blocking=True) for k, v in encoded.items()}
            with torch.inference_mode():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = model(**encoded)
                else:
                    outputs = model(**encoded)
                hidden = outputs.last_hidden_state  # [B, T, D]
                if cfg.pooling == "cls":
                    pooled = hidden[:, 0, :]
                elif cfg.pooling == "mean":
                    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    summed = (hidden * mask).sum(dim=1)
                    denom = mask.sum(dim=1).clamp(min=1e-6)
                    pooled = summed / denom
                else:
                    raise ValueError(f"Unsupported pooling strategy: {cfg.pooling}")
                return pooled.float().cpu().numpy()

        batch_encoder = _hf_encode
    else:
        batch_encoder = encoder_fn

    # Check for existing partial checkpoint (in sorted order)
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    sorted_embeddings: np.ndarray | None = None
    start_pos = 0
    if ckpt is not None and ckpt.exists():
        loaded = np.load(ckpt)
        if (
            "sorted_embeddings" in loaded
            and "next_pos" in loaded
            and "n_rows" in loaded
            and int(loaded["n_rows"]) == n_rows
        ):
            sorted_embeddings = loaded["sorted_embeddings"].astype(np.float32)
            start_pos = int(loaded["next_pos"])
            if show_progress:
                print(f"[Semantic] Resuming from checkpoint {ckpt} at row {start_pos}/{n_rows}")

    t0 = time.perf_counter()
    batch_indices = range(start_pos, n_rows, cfg.batch_size)
    iterator = tqdm(batch_indices, desc=f"Encoding ({cfg.model_name})", disable=not show_progress)

    batches_since_ckpt = 0
    for pos in iterator:
        end = min(pos + cfg.batch_size, n_rows)
        idx_slice = order[pos:end]
        batch_msgs = [messages[i] for i in idx_slice]
        batch_diffs = [diffs[i] for i in idx_slice]

        emb_batch = np.asarray(batch_encoder(batch_msgs, batch_diffs), dtype=np.float32)
        if emb_batch.ndim != 2 or emb_batch.shape[0] != len(idx_slice):
            raise ValueError(
                f"Expected batch embedding shape ({len(idx_slice)}, D), got {emb_batch.shape}"
            )

        if sorted_embeddings is None:
            sorted_embeddings = np.zeros((n_rows, emb_batch.shape[1]), dtype=np.float32)

        sorted_embeddings[pos:end] = emb_batch
        batches_since_ckpt += 1

        if ckpt is not None and batches_since_ckpt >= checkpoint_every_batches and end < n_rows:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                ckpt,
                sorted_embeddings=sorted_embeddings,
                next_pos=np.int64(end),
                n_rows=np.int64(n_rows),
            )
            batches_since_ckpt = 0

    assert sorted_embeddings is not None
    # Restore exact chronological order matching `df`
    embeddings = sorted_embeddings[inv_order]

    if cfg.normalize_l2:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.clip(norms, 1e-12, None)

    elapsed_sec = time.perf_counter() - t0

    # Clean up temporary partial checkpoint once extraction finishes completely
    if ckpt is not None and ckpt.exists():
        try:
            ckpt.unlink()
        except OSError:
            pass

    norms = np.linalg.norm(embeddings, axis=1)
    metadata: dict[str, Any] = {
        "config": asdict(cfg),
        "device": active_device,
        "num_commits": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "elapsed_seconds": round(float(elapsed_sec), 2),
        "commits_per_second": round(float(n_rows / max(elapsed_sec, 1e-6)), 2),
        "finite_fraction": round(float(np.isfinite(embeddings).mean()), 6),
        "l2_norm_summary": {
            "mean": round(float(norms.mean()), 4),
            "std": round(float(norms.std()), 4),
            "min": round(float(norms.min()), 4),
            "max": round(float(norms.max()), 4),
        },
    }
    return embeddings, metadata


def save_embeddings(
    embeddings: np.ndarray,
    commit_ids: Sequence[str],
    out_path: str | Path,
    metadata: dict[str, Any] | None = None,
    save_dtype: str = "float16",
) -> tuple[Path, Path]:
    """Save aligned embeddings (.npz) and companion JSON metadata.

    Storing embeddings in float16 cuts disk/Drive size in half (~40 MB for 27k x 768)
    while retaining <1e-3 relative reconstruction error; load_embeddings always returns float32.
    """
    npz_path = Path(out_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if len(commit_ids) != embeddings.shape[0]:
        raise ValueError(
            f"Length mismatch: {len(commit_ids)} commit_ids vs {embeddings.shape[0]} embedding rows."
        )

    dtype_obj = np.float16 if save_dtype == "float16" else np.float32
    np.savez_compressed(
        npz_path,
        embeddings=embeddings.astype(dtype_obj),
        commit_ids=np.asarray([str(c) for c in commit_ids], dtype=str),
    )

    meta = dict(metadata or {})
    meta["saved_dtype"] = str(dtype_obj.__name__)
    meta["file_size_mb"] = round(npz_path.stat().st_size / (1024 * 1024), 2)
    meta_path = npz_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path


def load_embeddings(
    npz_path: str | Path,
    expected_commit_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load embeddings as float32 and optionally verify exact 1-to-1 commit_id alignment."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding archive not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        embeddings = archive["embeddings"].astype(np.float32)
        commit_ids = archive["commit_ids"].astype(str)

    if expected_commit_ids is not None:
        expected = np.asarray([str(c) for c in expected_commit_ids], dtype=str)
        if len(expected) != len(commit_ids) or not np.array_equal(expected, commit_ids):
            raise ValueError(
                "Commit ID alignment mismatch between DataFrame and cached embeddings. "
                "Re-extract or re-index embeddings before training."
            )

    return embeddings, commit_ids


def fit_chronological_pca(
    embeddings: np.ndarray,
    fit_mask: np.ndarray,
    n_components: int = 64,
    random_state: int = 42,
) -> tuple[np.ndarray, PCA, StandardScaler]:
    """Fit StandardScaler + PCA strictly on `fit_mask` (past/warmup commits only) and transform all rows.

    This guarantees zero future temporal leakage into the semantic subspace.
    """
    fit_mask_bool = np.asarray(fit_mask, dtype=bool)
    if fit_mask_bool.shape != (embeddings.shape[0],):
        raise ValueError(f"fit_mask shape {fit_mask_bool.shape} does not match rows {embeddings.shape[0]}.")
    n_fit = int(fit_mask_bool.sum())
    if n_fit < 2:
        raise ValueError("fit_mask must select at least 2 commits.")

    eff_components = min(int(n_components), n_fit, int(embeddings.shape[1]))
    scaler = StandardScaler()
    x_fit_scaled = scaler.fit_transform(embeddings[fit_mask_bool])
    pca = PCA(n_components=eff_components, random_state=random_state)
    pca.fit(x_fit_scaled)

    x_all_transformed = pca.transform(scaler.transform(embeddings)).astype(np.float32)
    return x_all_transformed, pca, scaler


def run_step2_embedding_diagnostics(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    kamei_features: Sequence[str],
    warmup_fraction: float = 0.20,
    pca_components: int = 64,
    random_state: int = 42,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run leakage-free chronological diagnostics comparing Kamei, CodeBERT-PCA, and Combined features.

    Uses the first `warmup_fraction` of commits to fit PCA + LogisticRegression probes,
    and evaluates strictly chronologically on the next 20% future window.
    """
    n_rows = len(df)
    n_warmup = max(20, int(n_rows * warmup_fraction))
    n_val_end = min(n_rows, n_warmup + max(20, int(n_rows * 0.20)))

    fit_mask = np.zeros(n_rows, dtype=bool)
    fit_mask[:n_warmup] = True
    val_mask = np.zeros(n_rows, dtype=bool)
    val_mask[n_warmup:n_val_end] = True

    emb_pca, pca_model, _ = fit_chronological_pca(
        embeddings=embeddings,
        fit_mask=fit_mask,
        n_components=pca_components,
        random_state=random_state,
    )
    cum_var = np.cumsum(pca_model.explained_variance_ratio_)

    y = df["label"].to_numpy(dtype=int)
    present_kamei = [f for f in kamei_features if f in df.columns]
    x_kamei = df[present_kamei].fillna(0.0).to_numpy(dtype=np.float32)

    def _probe(x_mat: np.ndarray) -> dict[str, float]:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_mat[fit_mask])
        x_va = scaler.transform(x_mat[val_mask])
        y_tr, y_va = y[fit_mask], y[val_mask]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            return {"roc_auc": float("nan"), "pr_auc": float("nan")}
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.5,
            random_state=random_state,
        )
        clf.fit(x_tr, y_tr)
        probs = clf.predict_proba(x_va)[:, 1]
        return {
            "roc_auc": round(float(roc_auc_score(y_va, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_va, probs)), 4),
        }

    x_combined = np.hstack([x_kamei, emb_pca])
    diagnostics: dict[str, Any] = {
        "warmup_commits": int(n_warmup),
        "probe_eval_commits": int(val_mask.sum()),
        "warmup_defect_rate": round(float(y[fit_mask].mean()), 4),
        "probe_eval_defect_rate": round(float(y[val_mask].mean()), 4),
        "pca_components": int(emb_pca.shape[1]),
        "pca_explained_variance_total": round(float(cum_var[-1]), 4),
        "pca_explained_variance_at": {
            str(k): round(float(cum_var[min(k, len(cum_var)) - 1]), 4)
            for k in (8, 16, 32, 64)
            if k <= len(cum_var)
        },
        "chronological_linear_probe": {
            "kamei_only_14d": _probe(x_kamei),
            f"codebert_pca_{emb_pca.shape[1]}d": _probe(emb_pca),
            "kamei_plus_codebert": _probe(x_combined),
        },
    }
    return diagnostics, pca_model.explained_variance_ratio_


def save_pca_variance_plot(
    explained_variance_ratio: np.ndarray,
    out_path: str | Path,
    model_label: str = "CodeBERT-base",
) -> Path:
    """Save a publication-style cumulative explained variance curve for warmup-fitted PCA."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cum_var = np.cumsum(explained_variance_ratio) * 100.0
    xs = np.arange(1, len(cum_var) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(xs, cum_var, color="#2b6cb0", linewidth=2.2, label="Cumulative Variance (%)")
    ax.fill_between(xs, 0, cum_var, color="#2b6cb0", alpha=0.12)
    for k in (16, 32, 64):
        if k <= len(cum_var):
            ax.scatter([k], [cum_var[k - 1]], color="#c53030", zorder=5)
            ax.annotate(
                f"k={k}: {cum_var[k - 1]:.1f}%",
                xy=(k, cum_var[k - 1]),
                xytext=(k - 4, cum_var[k - 1] - 8),
                fontsize=9,
                color="#742a2a",
            )
    ax.set_xlabel("Principal Components (Fit Strictly on Warmup History)")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title(f"{model_label} Semantic Embeddings: Leakage-Free Warmup PCA Spectrum")
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

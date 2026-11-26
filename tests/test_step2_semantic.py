"""Unit tests for Step 2: semantic embedding extraction, alignment, and leakage-free PCA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.data.inspection import DEFAULT_KAMEI_FEATURES
from chronoguard.features.semantic import (
    SemanticExtractionConfig,
    extract_semantic_embeddings,
    fit_chronological_pca,
    load_embeddings,
    run_step2_embedding_diagnostics,
    save_embeddings,
    save_pca_variance_plot,
)


def _make_synthetic_unified_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base_ts = pd.Timestamp("2010-01-01", tz="UTC")
    timestamps = [base_ts + pd.Timedelta(days=i * 3) for i in range(n)]
    labels = rng.binomial(1, 0.25, size=n)

    data: dict[str, object] = {
        "commit_id": [f"cid_{i:04d}" for i in range(n)],
        "project": rng.choice(["ant-ivy", "commons-math"], size=n),
        "timestamp": timestamps,
        "label": labels,
        # Vary text lengths widely so length-sorted batching shuffles heavily
        "commit_message": [f"msg_{i} " + ("fix " * ((i * 7) % 15)) for i in range(n)],
        "code_diff": [f"+ int v_{i} = {i};\n" * (1 + ((i * 13) % 20)) for i in range(n)],
    }
    for feat in DEFAULT_KAMEI_FEATURES:
        if feat == "fix":
            data[feat] = rng.binomial(1, 0.3, size=n)
        else:
            data[feat] = rng.uniform(0.0, 50.0, size=n)
    data["effort_loc"] = np.maximum(1.0, np.asarray(data["la"]) + np.asarray(data["ld"]))
    return pd.DataFrame(data)


def _deterministic_mock_encoder(msgs: list[str], diffs: list[str]) -> np.ndarray:
    """Encode each row deterministically from its message index so order bugs are caught immediately."""
    dim = 16
    out = np.zeros((len(msgs), dim), dtype=np.float32)
    for row_idx, (m, d) in enumerate(zip(msgs, diffs)):
        cid_num = int(m.split()[0].replace("msg_", ""))
        rng = np.random.default_rng(1000 + cid_num)
        vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        vec[0] = float(cid_num)
        vec[1] = float(len(d)) / 100.0
        out[row_idx] = vec
    return out


def test_length_sorted_extraction_preserves_exact_order_and_alignment(tmp_path: Path) -> None:
    df = _make_synthetic_unified_df(n=120)
    cfg = SemanticExtractionConfig(
        model_name="mock-codebert",
        batch_size=17,
        sort_by_length=True,
        normalize_l2=False,
    )
    ckpt_path = tmp_path / "partial_ckpt.npz"
    embeddings, meta = extract_semantic_embeddings(
        df=df,
        config=cfg,
        checkpoint_path=ckpt_path,
        checkpoint_every_batches=2,
        encoder_fn=_deterministic_mock_encoder,
        show_progress=False,
    )

    assert embeddings.shape == (120, 16)
    assert meta["num_commits"] == 120
    assert meta["embedding_dim"] == 16
    assert meta["finite_fraction"] == 1.0
    # Verify exact 1-to-1 row order restoration after length-sorted batching
    np.testing.assert_allclose(embeddings[:, 0], np.arange(120, dtype=np.float32))
    # Temporary checkpoint should be cleaned up on completion
    assert not ckpt_path.exists()

    # Save & load round-trip with strict commit_id check
    npz_path, meta_path = save_embeddings(
        embeddings=embeddings,
        commit_ids=df["commit_id"].tolist(),
        out_path=tmp_path / "codebert_embeddings.npz",
        metadata=meta,
        save_dtype="float16",
    )
    assert npz_path.exists() and meta_path.exists()
    loaded_emb, loaded_ids = load_embeddings(npz_path, expected_commit_ids=df["commit_id"].tolist())
    assert loaded_emb.dtype == np.float32
    assert len(loaded_ids) == 120
    np.testing.assert_allclose(loaded_emb, embeddings, rtol=1e-2, atol=1e-1)

    # Mismatched commit_id order must raise ValueError
    raised = False
    try:
        load_embeddings(npz_path, expected_commit_ids=list(reversed(df["commit_id"].tolist())))
    except ValueError as exc:
        raised = "alignment mismatch" in str(exc)
    assert raised, "Expected ValueError on mismatched commit_id ordering"


def test_chronological_pca_has_zero_future_leakage(tmp_path: Path) -> None:
    df = _make_synthetic_unified_df(n=120)
    embeddings, _ = extract_semantic_embeddings(
        df=df,
        config=SemanticExtractionConfig(batch_size=32, sort_by_length=True),
        encoder_fn=_deterministic_mock_encoder,
        show_progress=False,
    )

    fit_mask = np.zeros(len(df), dtype=bool)
    fit_mask[:40] = True

    proj_a, pca_a, _ = fit_chronological_pca(embeddings, fit_mask=fit_mask, n_components=8, random_state=42)

    # Perturb future rows drastically — warmup PCA axes and warmup projections must remain identical!
    perturbed = embeddings.copy()
    perturbed[40:] = perturbed[40:] * 100.0 + 999.0
    proj_b, pca_b, _ = fit_chronological_pca(perturbed, fit_mask=fit_mask, n_components=8, random_state=42)

    np.testing.assert_allclose(pca_a.components_, pca_b.components_, atol=1e-6)
    np.testing.assert_allclose(proj_a[:40], proj_b[:40], atol=1e-5)

    # End-to-end diagnostics + plot
    diag, evr = run_step2_embedding_diagnostics(
        df=df,
        embeddings=embeddings,
        kamei_features=DEFAULT_KAMEI_FEATURES,
        warmup_fraction=0.35,
        pca_components=8,
        random_state=42,
    )
    assert diag["pca_components"] == 8
    assert "kamei_plus_codebert" in diag["chronological_linear_probe"]

    fig_path = save_pca_variance_plot(evr, tmp_path / "pca_var.png")
    assert fig_path.exists() and fig_path.stat().st_size > 0


def test_notebook2_valid_json() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "02_codebert_semantic_extraction.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 5


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_length_sorted_extraction_preserves_exact_order_and_alignment(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        test_chronological_pca_has_zero_future_leakage(Path(tmp))
    test_notebook2_valid_json()
    print("All Step 2 tests passed!")

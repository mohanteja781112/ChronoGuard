"""Semantic feature extraction and leakage-free dimensionality reduction."""

from .semantic import (
    SemanticExtractionConfig,
    extract_semantic_embeddings,
    fit_chronological_pca,
    load_embeddings,
    run_step2_embedding_diagnostics,
    save_embeddings,
    save_pca_variance_plot,
)

__all__ = [
    "SemanticExtractionConfig",
    "extract_semantic_embeddings",
    "fit_chronological_pca",
    "load_embeddings",
    "run_step2_embedding_diagnostics",
    "save_embeddings",
    "save_pca_variance_plot",
]

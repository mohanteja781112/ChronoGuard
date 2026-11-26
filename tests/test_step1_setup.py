"""Unit tests verifying Step 1 project setup, unification, and chronological EDA."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from chronoguard.config import ProjectPaths, load_config
from chronoguard.data.inspection import (
    DEFAULT_KAMEI_FEATURES,
    compute_chronological_eda,
    discover_dataset_files,
    inspect_pickle_object,
    load_and_unify_jit_defects4j,
    save_eda_plots,
    save_eda_report,
)


def _create_synthetic_jit_fine_dataset(base_dir: Path) -> Path:
    rng = np.random.default_rng(42)
    split_sizes = {"train": 60, "valid": 20, "test": 20}
    base_ts = 1483228800  # 2017-01-01 UTC

    data_dir = base_dir / "data" / "jitfine"
    data_dir.mkdir(parents=True, exist_ok=True)

    offset = 0
    for split, n in split_sizes.items():
        commit_ids = [f"hash_{offset + i:04d}" for i in range(n)]
        # Deliberately shuffle timestamps slightly to test chronological sorting
        timestamps = base_ts + rng.integers(0, 365 * 4 * 86400, size=n)
        labels = rng.binomial(1, 0.25, size=n)

        feat_dict = {
            "commit_hash": commit_ids,
            "project": rng.choice(["commons-lang", "commons-math", "closure"], size=n),
            "author_date_unix_timestamp": timestamps,
            "commit_message": [f"Fix issue #{offset + i} in module" for i in range(n)],
            "is_buggy_commit": labels,
        }
        for feat in DEFAULT_KAMEI_FEATURES:
            if feat in ("la", "ld"):
                feat_dict[feat] = rng.integers(0, 200, size=n)
            elif feat == "fix":
                feat_dict[feat] = rng.choice(["False", "True"], size=n)
            else:
                feat_dict[feat] = rng.uniform(0.1, 10.0, size=n)

        feat_df = pd.DataFrame(feat_dict)
        feat_df.to_pickle(data_dir / f"features_{split}.pkl")

        messages = [f"Fix issue #{offset + i} in module" for i in range(n)]
        codes = [
            {"added_code": {f"int x = {i};"}, "removed_code": {f"int x = {i - 1};"}}
            for i in range(n)
        ]
        with (data_dir / f"changes_{split}.pkl").open("wb") as fh:
            pickle.dump([commit_ids, labels.tolist(), messages, codes], fh)

        # Also create a list-formatted cc2vec decoy to verify jitfine DataFrame is preferred
        cc2vec_dir = base_dir / "data" / "cc2vec"
        cc2vec_dir.mkdir(parents=True, exist_ok=True)
        with (cc2vec_dir / f"features_{split}.pkl").open("wb") as fh:
            pickle.dump([commit_ids, labels.tolist(), messages, codes], fh)

        offset += n

    return base_dir


def test_config_and_paths_load() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = ProjectPaths.from_root(root)
    cfg = load_config(root=root)

    assert paths.configs.exists()
    assert cfg["project"]["name"] == "ChronoGuard"
    assert len(cfg["datasets"]["primary"]["kamei_features"]) == 14


def test_unify_eda_and_plots(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_jit_fine_dataset(tmp_path / "extracted")

    # Inject macOS AppleDouble junk files that start with \x00 to ensure they are skipped
    macos_dir = dataset_root / "__MACOSX" / "data" / "jitfine"
    macos_dir.mkdir(parents=True, exist_ok=True)
    (macos_dir / "._features_train.pkl").write_bytes(b"\x00\x05\x16\x07appledouble")
    (dataset_root / "data" / "jitfine" / "._changes_train.pkl").write_bytes(b"\x00\x05\x16\x07appledouble")

    discovered = discover_dataset_files(dataset_root)
    assert all("__MACOSX" not in p.parts and not p.name.startswith("._") for p in discovered["pkl"])

    # Verify pickle inspector works on both DataFrame and 4-element list pickles
    feat_info = inspect_pickle_object(dataset_root / "data" / "jitfine" / "features_train.pkl")
    chg_info = inspect_pickle_object(dataset_root / "data" / "jitfine" / "changes_train.pkl")
    assert feat_info["type"] == "DataFrame"
    assert chg_info["type"] == "list"
    assert chg_info["length"] == 4

    # Verify unification and strict chronological sorting
    df = load_and_unify_jit_defects4j(dataset_root)
    assert len(df) == 100
    assert df["timestamp"].is_monotonic_increasing
    assert (df["effort_loc"] >= 1.0).all()
    assert (df["commit_message"].str.len() > 0).all()
    assert (df["code_diff"].str.contains(r"\+ int x =", regex=True)).all()

    # Verify EDA summary & outputs
    report = compute_chronological_eda(df)
    assert report["total_commits"] == 100
    assert report["chronology"]["has_timestamps"] is True
    assert report["chronology"]["is_monotonic_increasing"] is True
    assert len(report["present_kamei_features"]) == 14
    assert report["missing_kamei_features"] == []

    report_path = save_eda_report(report, tmp_path / "eda.json")
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["total_commits"] == 100

    plot_paths = save_eda_plots(df, tmp_path / "plots")
    assert len(plot_paths) == 2
    for p in plot_paths:
        assert p.exists() and p.stat().st_size > 0


if __name__ == "__main__":
    import tempfile

    test_config_and_paths_load()
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_unify_eda_and_plots(Path(tmp_dir))
    print("All Step 1 tests passed!")

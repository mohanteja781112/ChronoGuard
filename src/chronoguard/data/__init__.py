"""Dataset acquisition, schema inspection, and chronological EDA utilities."""

from chronoguard.data.download import (
    download_apachejit,
    download_cabral_icse19,
    download_jit_defects4j,
    download_zenodo_record,
)
from chronoguard.data.inspection import (
    compute_chronological_eda,
    discover_dataset_files,
    inspect_pickle_object,
    load_and_unify_jit_defects4j,
    save_eda_plots,
    save_eda_report,
)

__all__ = [
    "download_jit_defects4j",
    "download_cabral_icse19",
    "download_apachejit",
    "download_zenodo_record",
    "discover_dataset_files",
    "inspect_pickle_object",
    "load_and_unify_jit_defects4j",
    "compute_chronological_eda",
    "save_eda_report",
    "save_eda_plots",
]

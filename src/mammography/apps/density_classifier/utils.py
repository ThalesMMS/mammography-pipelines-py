#
# utils.py
# mammography-pipelines
#
# Utility helpers for backing up classification CSVs within the density classifier UI flow.
#
# Thales Matheus Mendonça Santos - November 2025
#
"""Small utility helpers used by the density classifier UI."""

import datetime
from pathlib import Path
import shutil

import pandas as pd

from mammography.utils.annotation_paths import annotation_child, classification_path


def load_classifications(path: Path) -> pd.DataFrame:
    path = annotation_child(path.parent, path.name)
    if path.exists():
        df = pd.read_csv(path, dtype={"AccessionNumber": str})
        if not {"AccessionNumber", "Classification"} <= set(df.columns):
            raise ValueError("Expected AccessionNumber and Classification columns")
        return df.set_index("AccessionNumber", verify_integrity=True)
    df = pd.DataFrame(columns=["Classification", "ClassificationDate"])
    df.index.name = "AccessionNumber"
    return df


def save_classification(df, path: Path, accession: str, label: int) -> None:
    path = annotation_child(path.parent, path.name)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df.loc[accession, ["Classification", "ClassificationDate"]] = [label, timestamp]
    df.to_csv(path)


# --- Backup Helper Function ---

def backup_classification_csv(project_root: str):
    """Keep both classification files when the workspace contains both names."""
    root = Path(project_root)
    source = classification_path(root)
    if not source.is_file():
        raise FileNotFoundError("No classification CSV to back up.")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = annotation_child(root, "backups") / f"backup_classification_{timestamp}"
    target.mkdir(parents=True)
    for name in ("classification.csv", "classificacao.csv"):
        source = annotation_child(root, name)
        if source.is_file():
            shutil.copy2(source, target / name)
    print(f"Backup completed: {target}")

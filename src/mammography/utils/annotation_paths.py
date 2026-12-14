"""Resolve existing annotation files without moving the original datasets."""

from pathlib import Path


def classification_path(project_root: Path) -> Path:
    primary = project_root / "classification.csv"
    legacy = project_root / "classificacao.csv"
    return legacy if legacy.is_file() and not primary.exists() else primary


def annotations_path(project_root: Path) -> Path:
    primary = project_root / "annotations.csv"
    legacy = project_root / "markups.csv"
    return legacy if legacy.is_file() and not primary.exists() else primary

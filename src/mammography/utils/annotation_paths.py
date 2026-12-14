"""Resolve existing annotation files without moving the original datasets."""

import os
from pathlib import Path, PureWindowsPath
import stat


def annotation_child(parent: Path, name: str) -> Path:
    """Accept a single ordinary file or directory, never a link or device."""
    if (
        not name
        or name.endswith((" ", "."))
        or any(c in name for c in "/\\:\x00")
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("Invalid annotation path component")
    path = parent / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path  # A new output in the checked parent.
    if (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
        or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)
    ):
        raise ValueError("Linked or special annotation paths are not allowed")
    return path


def study_files(archive: Path, accession: str, extension: str) -> list[str]:
    """List ordinary files within a single study."""
    folder = annotation_child(archive, accession)
    if not folder.is_dir():
        return []
    return sorted(
        name
        for name in os.listdir(folder)
        if name.lower().endswith(extension.lower())
        and annotation_child(folder, name).is_file()
    )


def classification_path(project_root: Path) -> Path:
    primary = annotation_child(project_root, "classification.csv")
    legacy = annotation_child(project_root, "classificacao.csv")
    return legacy if legacy.is_file() and not primary.exists() else primary


def annotations_path(project_root: Path) -> Path:
    primary = annotation_child(project_root, "annotations.csv")
    legacy = annotation_child(project_root, "markups.csv")
    return legacy if legacy.is_file() and not primary.exists() else primary

#
# utils.py
# mammography-pipelines
#
# Helper functions for backing up, cleaning, and normalizing PNG annotations in patch marking workflows.
#
# Thales Matheus Mendonça Santos - November 2025
#
# src/utils.py

import csv
import datetime
from pathlib import Path
import shutil
import unicodedata

from mammography.utils.annotation_paths import (
    annotation_child,
    annotations_path,
    study_files,
)

# --- Helper Functions for Backup and Cleanup ---


def _normalize_choice(choice: str) -> str:
    """Convert user input to lowercase ASCII for comparisons."""
    return unicodedata.normalize('NFKD', choice).encode('ascii', 'ignore').decode('ascii')


def backup_pngs(archive_path: str, patient_folders: list, project_root: str):
    """Back up both annotation filenames and the PNGs in the selected studies."""
    root = Path(project_root)
    archive = annotation_child(root, "archive")
    if Path(archive_path) != archive:
        raise ValueError("Archive must belong to the selected project")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = annotation_child(root, "png_backups") / f"backup_{timestamp}"
    target.mkdir(parents=True)
    for name in ("annotations.csv", "markups.csv"):
        source = annotation_child(root, name)
        if source.is_file():
            shutil.copy2(source, target / name)
    for accession in patient_folders:
        folder = annotation_child(archive, accession)
        for name in study_files(archive, accession, ".png"):
            destination = annotation_child(target, accession)
            destination.mkdir(exist_ok=True)
            shutil.copy2(folder / name, destination / name)
    print(f"Backup completed: {target}")


def cleanup_pngs(archive_path: str, patient_folders: list, project_root: str, confirm: bool = False):
    """Remove only recorded crops from the selected studies, leaving other PNGs intact."""
    root = Path(project_root)
    archive = annotation_child(root, "archive")
    if Path(archive_path) != archive:
        raise ValueError("Archive must belong to the selected project")
    path = annotations_path(root)
    if not path.is_file():
        return False
    if (root / "annotations.csv").exists() and (root / "markups.csv").exists():
        raise ValueError("Both annotation files exist. Resolve the duplicate files before cleanup.")
    if not confirm:
        answer = _normalize_choice(input(f"Delete crops recorded in {path.name}? (y/n): "))
        if answer not in ("y", "yes"):
            return False

    folders = set(patient_folders)
    crops = []
    keep = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields or not {"AccessionNumber", "Saved_PNG_Filename"} <= set(fields):
            raise ValueError("Invalid ROI annotation header")
        for row in reader:
            accession = row["AccessionNumber"]
            if accession not in folders:
                keep.append(row)
                continue
            name = row["Saved_PNG_Filename"]
            if not name or Path(name).name != name or Path(name).suffix.lower() != ".png":
                raise ValueError("Invalid ROI filename")
            folder = annotation_child(archive, accession)
            crops.append(annotation_child(folder, name))
    if not crops:
        return False
    for crop in crops:
        crop.unlink(missing_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(keep)
    return True

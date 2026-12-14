#
# utils.py
# mammography-pipelines
#
# Helper functions for backing up, cleaning, and normalizing PNG annotations in patch marking workflows.
#
# Thales Matheus Mendonça Santos - November 2025
#
# src/utils.py

import shutil
import datetime
import csv
import unicodedata
from pathlib import Path

from mammography.utils.annotation_paths import annotations_path
from mammography.utils.security import safe_child_path

# --- Helper Functions for Backup and Cleanup ---


def _normalize_choice(choice: str) -> str:
    """Convert user input to lowercase ASCII for comparisons."""
    return unicodedata.normalize('NFKD', choice).encode('ascii', 'ignore').decode('ascii')


def backup_pngs(archive_path: str, patient_folders: list, project_root: str):
    """Back up both annotation filenames and the PNGs in the selected studies."""
    root = Path(project_root)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = root / "png_backups" / f"backup_{timestamp}"
    target.mkdir(parents=True)
    for name in ("annotations.csv", "markups.csv"):
        if (root / name).is_file():
            shutil.copy2(root / name, target / name)
    for accession in patient_folders:
        folder = safe_child_path(archive_path, accession)
        for image in folder.iterdir():
            if image.is_file() and image.suffix.lower() == ".png":
                destination = safe_child_path(target, accession)
                destination.mkdir(exist_ok=True)
                shutil.copy2(image, destination / image.name)
    print(f"Backup completed: {target}")


def cleanup_pngs(archive_path: str, patient_folders: list, project_root: str, confirm: bool = False):
    """Remove only recorded crops from the selected studies, leaving other PNGs intact."""
    root = Path(project_root)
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
            folder = safe_child_path(archive_path, accession)
            if (folder / name).is_symlink():
                raise ValueError("Cannot remove a linked ROI")
            crops.append(safe_child_path(folder, name))
    if not crops:
        return False
    for crop in crops:
        crop.unlink(missing_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(keep)
    return True

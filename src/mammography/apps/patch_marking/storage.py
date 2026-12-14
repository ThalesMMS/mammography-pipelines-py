"""Persist ROI crops and metadata for the desktop and web viewers."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from mammography.utils.annotation_paths import annotation_child, annotations_path

from .dicom_loader import apply_windowing
from .roi_selector import RoiSelector


def _ensure_annotations_csv(project_root: Path) -> Path:
    path = annotations_path(project_root)
    if not path.exists():
        header = [
            "AccessionNumber",
            "DCM_Filename",
            "Adjusted_ROI_Center_X",
            "Adjusted_ROI_Center_Y",
            "ROI_Size",
            "Saved_PNG_Filename",
        ]
        with path.open("x", encoding="utf-8") as handle:
            handle.write(",".join(header) + "\n")
    return path


def _save_roi(
    project_root: Path,
    folder_path: Path,
    dicom_filename: str,
    pixel_data: np.ndarray,
    view_params: dict,
    roi_selector: RoiSelector,
) -> tuple[bool, str]:
    if not roi_selector.is_defined():
        return False, "ROI is not defined."
    roi_float = roi_selector.extract_roi_from_image(pixel_data)
    if roi_float is None:
        return False, "Failed to extract ROI."
    roi_uint8 = apply_windowing(
        roi_float,
        view_params["wc"],
        view_params["ww"],
        view_params["photometric"],
    )
    if folder_path.parent == project_root:
        parent = project_root
    elif folder_path.parent == project_root / "archive":
        parent = annotation_child(project_root, "archive")
    else:
        raise ValueError("Study must belong to the selected project")
    folder_path = annotation_child(parent, folder_path.name)
    base_name = annotation_child(folder_path, dicom_filename).stem
    output_path = None
    png_filename = None
    for idx in range(0, 1001):
        suffix = "" if idx == 0 else f"_{idx}"
        candidate = f"{base_name}{suffix}.png"
        candidate_path = annotation_child(folder_path, candidate)
        if not candidate_path.exists():
            output_path = candidate_path
            png_filename = candidate
            break
    if output_path is None or png_filename is None:
        return False, "Too many PNG files for this DICOM."
    csv_path = _ensure_annotations_csv(project_root)
    with output_path.open("xb") as image_file:
        Image.fromarray(roi_uint8).save(image_file, format="PNG")
    xmin, ymin, xmax, ymax = roi_selector.current_roi_bounds or (0, 0, 0, 0)
    adj_center_x = (xmin + xmax) / 2.0
    adj_center_y = (ymin + ymax) / 2.0
    row = [
        folder_path.name,
        dicom_filename,
        adj_center_x,
        adj_center_y,
        roi_selector.roi_size,
        png_filename,
    ]
    try:
        with csv_path.open("a", newline="", encoding="utf-8") as csvfile:
            csv.writer(csvfile).writerow(row)
    except OSError:
        output_path.unlink()
        raise
    return True, f"Saved {png_filename}"

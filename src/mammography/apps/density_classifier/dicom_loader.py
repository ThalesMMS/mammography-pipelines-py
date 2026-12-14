#
# dicom_loader.py
# mammography-pipelines
#
# Background-friendly DICOM loader that prepares uint8 windowed images for the density classifier UI.
#
# Thales Matheus Mendonça Santos - November 2025
#
"""Background-friendly DICOM loader used by the density classifier UI."""

from math import ceil, sqrt

import numpy as np
from PIL import Image

from mammography.apps.patch_marking.dicom_loader import DicomImageLoader, apply_windowing


def load_view(path: str) -> np.ndarray:
    pixels, params = DicomImageLoader().load_dicom_data(path)
    if pixels is None or params is None or pixels.ndim != 2:
        raise ValueError("Expected a readable 2D DICOM image")
    return apply_windowing(pixels, params["wc"], params["ww"], params["photometric"])


def load_dicom_task(paths, accession_number, shared_buffer):
    """Prepare one bounded, aspect-preserving grid per exam in the prefetch pool."""
    columns = ceil(sqrt(len(paths)))
    rows = ceil(len(paths) / columns)
    width, height = 2048 // columns, 2048 // rows
    canvas = Image.new("L", (2048, 2048))
    try:
        for i, path in enumerate(paths):
            view = Image.fromarray(load_view(path))
            view.thumbnail((width, height))
            x = (i % columns) * width + (width - view.width) // 2
            y = (i // columns) * height + (height - view.height) // 2
            canvas.paste(view, (x, y))
        shared_buffer[accession_number] = np.asarray(canvas)
    except ValueError as exc:
        print(f"Error loading exam: {exc}")
        shared_buffer[accession_number] = None

#
# streamlit_app.py
# mammography-pipelines
#
# Streamlit UI for patch marking without desktop UI dependencies.
#
# Thales Matheus Mendonca Santos - November 2025
#
"""Streamlit UI to browse DICOMs and save ROI crops as PNGs."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import sys
import types
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover - optional UI dependency
    st = None
    _STREAMLIT_IMPORT_ERROR = exc
else:
    _STREAMLIT_IMPORT_ERROR = None
    if getattr(st, "web", None) is None:
        st.web = types.SimpleNamespace(cli=types.SimpleNamespace())

from mammography.apps.patch_marking.data_manager import DataManager
from mammography.apps.patch_marking.dicom_loader import DicomImageLoader, apply_windowing
from mammography.apps.patch_marking.roi_selector import RoiSelector
from mammography.apps.patch_marking.storage import (
    _ensure_annotations_csv as _ensure_annotations_csv,
    _save_roi,
)
from mammography.apps.patch_marking.utils import backup_pngs, cleanup_pngs


def _require_streamlit() -> None:
    if st is None:
        raise ImportError(
            "Streamlit is required to run the patch marking UI."
        ) from _STREAMLIT_IMPORT_ERROR


def _guess_project_root() -> Path:
    candidates = [Path.cwd(), Path(__file__).resolve().parent]
    for base in candidates:
        for parent in [base, *base.parents]:
            if (parent / "archive").is_dir():
                return parent
    return Path.cwd()


def _draw_roi_overlay(image: np.ndarray, bounds: tuple[int, int, int, int] | None) -> np.ndarray:
    if bounds is None:
        return image
    img = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(img)
    xmin, ymin, xmax, ymax = bounds
    draw.rectangle([xmin, ymin, xmax - 1, ymax - 1], outline="lime", width=3)
    return np.array(img)


def _clickable_image(overlay: np.ndarray) -> None:
    """Map a click on the scaled preview back to the original DICOM pixels."""
    image = Image.fromarray(overlay)
    image.thumbnail((1400, 1600))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    preview = st.components.v2.component(
        "roi_preview",
        html='<img alt="DICOM with ROI overlay" style="width:100%;cursor:crosshair">',
        js="""
        export default function({ parentElement, data, setTriggerValue }) {
            const img = parentElement.querySelector("img");
            img.src = "data:image/png;base64," + data;
            img.onclick = event => {
                const r = img.getBoundingClientRect();
                setTriggerValue("point", [(event.clientX-r.left)/r.width,
                                          (event.clientY-r.top)/r.height]);
            };
        }
        """,
    )

    height, width = overlay.shape[:2]

    def move_center():
        x, y = st.session_state.roi_preview.point
        st.session_state.roi_center_x = min(width - 1, max(0, int(x * width)))
        st.session_state.roi_center_y = min(height - 1, max(0, int(y * height)))

    preview(
        data=base64.b64encode(buffer.getvalue()).decode("ascii"),
        key="roi_preview", on_point_change=move_center,
    )


def _ensure_session_defaults() -> None:
    if "annotation_root" not in st.session_state:
        st.session_state.annotation_root = str(_guess_project_root())
    if "target_filter" not in st.session_state:
        st.session_state.target_filter = "all"
    if "skip_pngs" not in st.session_state:
        st.session_state.skip_pngs = False
    if "dm" not in st.session_state:
        st.session_state.dm = None
    if "current_accession" not in st.session_state:
        st.session_state.current_accession = None
    if "dicom_file" not in st.session_state:
        st.session_state.dicom_file = None
    if "roi_image_shape" not in st.session_state:
        st.session_state.roi_image_shape = None


def _load_studies() -> None:
    project_root = Path(st.session_state.annotation_root)
    archive_dir = project_root / "archive"
    if not archive_dir.is_dir():
        st.error(f"Archive directory not found: {archive_dir}")
        return
    try:
        dm = DataManager(str(archive_dir))
    except Exception as exc:
        st.error(str(exc))
        return
    target_filter = st.session_state.target_filter
    target_value = 0 if target_filter == "target0" else None
    dm.filter_folders(
        only_folders_without_pngs=st.session_state.skip_pngs,
        target_value_filter=target_value,
    )
    st.session_state.dm = dm
    st.session_state.current_accession = None
    st.session_state.dicom_file = None
    st.session_state.roi_image_shape = None
    st.session_state.patch_index = dm.get_current_folder_index_display() or 1


def _reset_roi_center(height: int, width: int) -> None:
    st.session_state.roi_center_x = width // 2
    st.session_state.roi_center_y = height // 2
    st.session_state.roi_image_shape = (height, width)


def main() -> None:
    _require_streamlit()
    st.set_page_config(page_title="Patch Marking", layout="wide")
    st.title("Patch Marking")

    _ensure_session_defaults()

    with st.sidebar:
        st.header("Dataset")
        st.session_state.annotation_root = st.text_input(
            "Project root", value=st.session_state.annotation_root, key="patch_root"
        )
        archive = Path(st.session_state.annotation_root) / "archive"
        if st.session_state.dm and Path(st.session_state.dm.archive_dir) != archive:
            st.session_state.dm = None
        st.radio(
            "Target filter",
            options=["all", "target0"],
            format_func=lambda v: "All targets" if v == "all" else "Only target = 0",
            key="target_filter",
        )
        st.checkbox("Skip folders with existing PNGs", key="skip_pngs")
        if st.button("Load studies"):
            _load_studies()
        st.divider()
        st.header("Backup & Cleanup")
        if st.button("Backup PNGs"):
            project_root = Path(st.session_state.annotation_root)
            archive_dir = project_root / "archive"
            try:
                dm = st.session_state.dm or DataManager(str(archive_dir))
                backup_pngs(str(archive_dir), dm._all_valid_patient_folders, str(project_root))
                st.success("Backup completed.")
            except Exception as exc:
                st.error(str(exc))
        confirm_cleanup = st.checkbox("Delete saved ROI crops and their CSV entries")
        if st.button("Cleanup PNGs") and confirm_cleanup:
            project_root = Path(st.session_state.annotation_root)
            archive_dir = project_root / "archive"
            try:
                dm = st.session_state.dm or DataManager(str(archive_dir))
                removed = cleanup_pngs(
                    str(archive_dir),
                    dm._all_valid_patient_folders,
                    str(project_root),
                    confirm=True,
                )
                st.success("Cleanup finished." if removed else "No recorded crops to remove.")
            except Exception as exc:
                st.error(str(exc))

    dm: DataManager | None = st.session_state.dm
    if dm is None or dm.get_total_navigable_folders() == 0:
        st.info("Load studies to begin.")
        return

    total = dm.get_total_navigable_folders()
    current_index = dm.get_current_folder_index_display()
    if current_index == 0:
        st.warning("No folders match the selected filters.")
        return

    col_prev, col_next, col_jump = st.columns([1, 1, 2])
    if col_prev.button("Previous") and dm.move_to_previous_folder():
        st.session_state.patch_index = current_index - 1
    if col_next.button("Next") and dm.move_to_next_folder():
        st.session_state.patch_index = current_index + 1
    st.session_state.setdefault("patch_index", current_index)
    jump_value = col_jump.number_input(
        "Study index", min_value=1, max_value=total,
        key="patch_index",
    )
    dm.current_folder_index = int(jump_value) - 1
    current_index = int(jump_value)

    details = dm.get_current_folder_details()
    if not details:
        st.warning("No folder details available.")
        return

    accession = details["accession_number"]
    st.subheader(f"Study {current_index} of {total}")
    st.caption(
        f"Accession: {accession} | Target: {details.get('target')} | "
        f"Laterality: {details.get('laterality')} | Patient: {details.get('patient_id')}"
    )

    dicom_files = details.get("dicom_files", [])
    if not dicom_files:
        st.warning("No DICOM files found in this folder.")
        return

    if st.session_state.current_accession != accession or st.session_state.dicom_file not in dicom_files:
        st.session_state.current_accession = accession
        st.session_state.dicom_file = dicom_files[0]
        st.session_state.roi_image_shape = None

    dicom_file = st.selectbox(
        "DICOM file",
        dicom_files,
        key="dicom_file",
    )

    folder_path = Path(details["folder_path"])
    dicom_path = folder_path / dicom_file

    if "dicom_loader" not in st.session_state:
        st.session_state.dicom_loader = DicomImageLoader()
    loader: DicomImageLoader = st.session_state.dicom_loader
    pixel_data, view_params = loader.load_dicom_data(str(dicom_path))
    if pixel_data is None or view_params is None or pixel_data.ndim != 2:
        st.error("Failed to load DICOM data.")
        return

    image_uint8 = apply_windowing(
        pixel_data,
        view_params["wc"],
        view_params["ww"],
        view_params["photometric"],
    )

    height, width = image_uint8.shape[:2]
    if (st.session_state.roi_image_shape != (height, width)
            or st.session_state.get("roi_source") != str(dicom_path)
            or "roi_center_x" not in st.session_state):
        st.session_state.roi_source = str(dicom_path)
        _reset_roi_center(height, width)

    col_image, col_controls = st.columns([3, 2])
    roi_size = col_controls.number_input(
        "ROI size",
        min_value=64,
        max_value=1024,
        value=448,
        step=16,
        key="roi_size",
    )
    center_x = col_controls.number_input(
        "Center X",
        min_value=0,
        max_value=width - 1,
        step=1,
        key="roi_center_x",
    )
    center_y = col_controls.number_input(
        "Center Y",
        min_value=0,
        max_value=height - 1,
        step=1,
        key="roi_center_y",
    )

    roi_selector = RoiSelector(roi_size=int(roi_size))
    roi_selector.set_center(int(center_x), int(center_y), height, width)
    overlay = _draw_roi_overlay(image_uint8, roi_selector.current_roi_bounds)
    with col_image:
        _clickable_image(overlay)
        st.caption("Click the image to move the ROI. Press Enter to save.")

    roi_preview = roi_selector.extract_roi_from_image(pixel_data)
    if roi_preview is not None:
        roi_preview_uint8 = apply_windowing(
            roi_preview,
            view_params["wc"],
            view_params["ww"],
            view_params["photometric"],
        )
        col_controls.image(roi_preview_uint8, caption="ROI preview", clamp=True)

    if col_controls.button("Save ROI", shortcut="Enter"):
        success, message = _save_roi(
            Path(st.session_state.annotation_root),
            folder_path,
            dicom_file,
            pixel_data,
            view_params,
            roi_selector,
        )
        if success:
            st.success(message)
        else:
            st.error(message)

    png_files = dm.get_png_files(accession)
    if png_files:
        with st.expander("Existing PNGs", expanded=False):
            st.write(png_files)


def run(argv: Sequence[str] | None = None) -> int:
    _require_streamlit()
    script_path = Path(__file__).resolve()
    args = list(argv) if argv else []
    stcli = getattr(getattr(st, "web", None), "cli", None)
    if not callable(getattr(stcli, "main", None)):
        stcli = None
    if stcli is None:
        try:
            from streamlit.web import cli as imported_stcli
        except (ImportError, AttributeError):
            stcli = None
        else:
            stcli = imported_stcli
            if not callable(getattr(stcli, "main", None)):
                stcli = None
    if stcli is None:
        try:
            from streamlit.web import bootstrap
        except Exception as exc:  # pragma: no cover - optional UI dependency
            raise ImportError(
                "Streamlit CLI is required to launch the patch marking UI."
            ) from exc
        try:
            bootstrap.run(str(script_path), "", args, {})
        except SystemExit as exc:
            return int(exc.code) if exc.code else 0
        return 0
    saved_argv = sys.argv[:]
    sys.argv = ["streamlit", "run", str(script_path), *args]
    try:
        stcli.main()
    except SystemExit as exc:
        return int(exc.code) if exc.code else 0
    finally:
        sys.argv = saved_argv
    return 0


if __name__ == "__main__":
    main()

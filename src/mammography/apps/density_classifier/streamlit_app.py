#
# streamlit_app.py
# mammography-pipelines
#
# Streamlit UI for labeling breast density with in-process navigation and CSV persistence.
#
# Thales Matheus Mendonca Santos - November 2025
#
"""Streamlit UI to label breast density without OpenCV or subprocesses."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Sequence

import pandas as pd

if TYPE_CHECKING:
    import numpy as np

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover - optional UI dependency
    st = None
    _STREAMLIT_IMPORT_ERROR = exc
else:
    _STREAMLIT_IMPORT_ERROR = None

from mammography.apps.annotation_project import (
    _guess_project_root as _guess_project_root,
)
from mammography.apps.annotation_project import (
    select_project,
)
from mammography.apps.density_classifier.dicom_loader import load_view
from mammography.apps.density_classifier.utils import (
    backup_classification_csv,
)
from mammography.apps.density_classifier.utils import (
    load_classifications as _load_classification_df,
)
from mammography.apps.density_classifier.utils import (
    save_classification as _save_classification,
)
from mammography.utils.annotation_paths import annotation_child, study_files
from mammography.utils.annotation_paths import (
    classification_path as _resolve_classification_path,
)

LABELS = {
    1: "1 - Fatty",
    2: "2 - Mostly Fatty",
    3: "3 - Mostly Dense",
    4: "4 - Dense",
    5: "5 - Issue/Skip",
}


def _require_streamlit() -> None:
    if st is None:
        raise ImportError(
            "Streamlit is required to run the density labeling UI."
        ) from _STREAMLIT_IMPORT_ERROR


def _load_train_accessions(archive_dir: Path) -> list[str]:
    train_csv = annotation_child(archive_dir, "train.csv")
    if not train_csv.exists():
        raise FileNotFoundError(f"train.csv not found at {train_csv}")
    df = pd.read_csv(train_csv, dtype={"AccessionNumber": str})
    if "AccessionNumber" not in df.columns:
        raise ValueError("train.csv missing AccessionNumber column")
    index = set(df["AccessionNumber"].astype(str))
    folders = [
        name
        for name in sorted(os.listdir(archive_dir))
        if name in index and annotation_child(archive_dir, name).is_dir()
    ]
    return folders


def _get_dicom_files(archive_dir: Path, accession: str) -> list[str]:
    return study_files(archive_dir, accession, ".dcm")


@lru_cache(maxsize=16)
def _load_dicom_image(path: str) -> tuple[np.ndarray | None, str | None]:
    try:
        return load_view(path), None
    except Exception as exc:
        return None, str(exc)


def _ensure_session_defaults() -> None:
    if "accessions" not in st.session_state:
        st.session_state.accessions = []
    if "current_index" not in st.session_state:
        st.session_state.current_index = 0
    if "classification_df" not in st.session_state:
        st.session_state.classification_df = None
    if "classification_path" not in st.session_state:
        st.session_state.classification_path = None


def _load_exams(project_root: Path) -> None:
    try:
        archive_dir = annotation_child(project_root, "archive")
        if not archive_dir.is_dir():
            st.error("Archive directory not found.")
            return
        folders = _load_train_accessions(archive_dir)
        classification_path = _resolve_classification_path(project_root)
        classification_df = _load_classification_df(classification_path)
    except Exception as exc:
        st.error(str(exc))
        return
    if st.session_state.show_only_unclassified and not classification_df.empty:
        classified = set(classification_df.index.astype(str))
        folders = [acc for acc in folders if acc not in classified]
    st.session_state.accessions = folders
    st.session_state.current_index = 0
    st.session_state.classification_df = classification_df
    st.session_state.classification_path = str(classification_path)
    if folders:
        st.session_state.density_index = 1


def _set_index(new_index: int) -> None:
    st.session_state.current_index = new_index
    st.session_state.density_index = new_index + 1


def _apply_label(label: int, project_root: Path) -> None:
    accessions: list[str] = st.session_state.accessions
    if not accessions:
        return
    index = st.session_state.current_index
    if index >= len(accessions):
        return
    accession = accessions[index]
    df = st.session_state.classification_df
    path = st.session_state.classification_path
    if df is None or path is None:
        st.error("Dataset not loaded.")
        return
    try:
        target = _resolve_classification_path(project_root)
        if str(target) != path:
            st.error("Reload the selected project before saving.")
            return
        _save_classification(df, target, accession, label)
    except (OSError, ValueError):
        st.error("Cannot save the classification CSV.")
        return
    if st.session_state.show_only_unclassified:
        accessions.pop(index)
        if accessions:
            st.session_state.accessions = accessions
            if index >= len(accessions):
                index = len(accessions) - 1
            _set_index(index)
        else:
            st.session_state.accessions = accessions
            st.session_state.current_index = 0
    else:
        next_index = min(index + 1, len(accessions) - 1)
        _set_index(next_index)


def _render_exam(archive_dir: Path, accession: str) -> None:
    dicom_files = _get_dicom_files(archive_dir, accession)
    if not dicom_files:
        st.warning("No DICOM files found for this exam.")
        return
    columns = st.columns(min(len(dicom_files), 4))
    for i, filename in enumerate(dicom_files):
        image, error = _load_dicom_image(str(archive_dir / accession / filename))
        column = columns[i % len(columns)]
        if image is None:
            column.error(f"Failed to load {filename}: {error}")
        else:
            column.image(image, caption=filename, clamp=True, width="stretch")


def main() -> None:
    _require_streamlit()
    st.set_page_config(page_title="Density Labeling", layout="wide")
    st.title("Breast Density Labeling")

    _ensure_session_defaults()

    with st.sidebar:
        st.header("Dataset")
        try:
            project_root = select_project(st, "density_root")
            archive_dir = annotation_child(project_root, "archive")
        except (OSError, ValueError):
            st.error("Invalid annotation project or linked archive.")
            return
        st.checkbox(
            "Show only unclassified", value=True, key="show_only_unclassified",
            on_change=_load_exams, args=(project_root,),
        )
        if st.button("Load exams"):
            _load_exams(project_root)
        if st.button("Backup classification CSV"):
            try:
                backup_classification_csv(str(project_root))
                st.success("Backup completed.")
            except Exception as exc:
                st.error(str(exc))

    try:
        csv_path = _resolve_classification_path(project_root)
    except (OSError, ValueError):
        st.error("Invalid classification CSV path.")
        return
    if st.session_state.classification_path != str(csv_path):
        st.info("Load exams to begin.")
        return
    accessions = st.session_state.accessions
    if not accessions:
        st.info("No exams left in this selection.")
        return

    total = len(accessions)
    st.session_state.setdefault("density_index", st.session_state.current_index + 1)
    index = st.session_state.current_index = st.session_state.density_index - 1
    col_prev, col_next, col_jump = st.columns([1, 1, 2])
    col_prev.button("Previous", disabled=index == 0, on_click=_set_index, args=(index - 1,))
    col_next.button("Next", disabled=index + 1 >= total, on_click=_set_index, args=(index + 1,))
    col_jump.number_input(
        "Exam index", min_value=1, max_value=total, key="density_index"
    )

    accession = accessions[index]
    st.subheader(f"Exam {index + 1} of {total}")
    st.caption(f"Accession: {accession}")

    df = st.session_state.classification_df
    current_label = None
    if df is not None and accession in df.index:
        try:
            current_label = int(df.loc[accession, "Classification"])
        except Exception:
            current_label = None
    if current_label:
        st.info(f"Already labeled: {LABELS.get(current_label, str(current_label))}")

    st.caption("Press 1-4 to save the exam density or 5 to flag an issue.")
    class_cols = st.columns(5)
    for idx, label in enumerate(sorted(LABELS.keys())):
        class_cols[idx].button(
            LABELS[label], key=f"label_{label}", shortcut=str(label),
            on_click=_apply_label, args=(label, project_root),
        )

    try:
        _render_exam(archive_dir, accession)
    except (OSError, ValueError):
        st.error("Cannot read the selected study.")


def run(argv: Sequence[str] | None = None) -> int:
    _require_streamlit()
    script_path = Path(__file__).resolve()
    args = list(argv) if argv else []
    try:
        from streamlit.web import cli as stcli
    except Exception:
        try:
            from streamlit.web import bootstrap
        except Exception as exc:  # pragma: no cover - optional UI dependency
            raise ImportError(
                "Streamlit CLI is required to launch the density labeling UI."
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

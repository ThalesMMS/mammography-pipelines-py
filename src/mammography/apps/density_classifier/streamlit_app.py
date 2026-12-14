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

import os
from pathlib import Path
import sys
from typing import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover - optional UI dependency
    st = None
    _STREAMLIT_IMPORT_ERROR = exc
else:
    _STREAMLIT_IMPORT_ERROR = None

from mammography.apps.density_classifier.dicom_loader import load_view
from mammography.apps.density_classifier.utils import (
    backup_classification_csv,
    load_classifications as _load_classification_df,
    save_classification as _save_classification,
)
from mammography.utils.annotation_paths import classification_path as _resolve_classification_path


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


def _guess_project_root() -> Path:
    candidates = [Path.cwd(), Path(__file__).resolve().parent]
    for base in candidates:
        for parent in [base, *base.parents]:
            if (parent / "archive").is_dir():
                return parent
    return Path.cwd()


def _load_train_accessions(archive_dir: Path) -> list[str]:
    train_csv = archive_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"train.csv not found at {train_csv}")
    df = pd.read_csv(train_csv, dtype={"AccessionNumber": str})
    if "AccessionNumber" not in df.columns:
        raise ValueError("train.csv missing AccessionNumber column")
    index = set(df["AccessionNumber"].astype(str))
    folders = [
        name
        for name in sorted(os.listdir(archive_dir))
        if (archive_dir / name).is_dir() and name in index
    ]
    return folders


def _get_dicom_files(archive_dir: Path, accession: str) -> list[str]:
    folder = archive_dir / accession
    if not folder.is_dir():
        return []
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(".dcm")])


@lru_cache(maxsize=16)
def _load_dicom_image(path: str) -> tuple[np.ndarray | None, str | None]:
    try:
        return load_view(path), None
    except Exception as exc:
        return None, str(exc)


def _ensure_session_defaults() -> None:
    if "annotation_root" not in st.session_state:
        st.session_state.annotation_root = str(_guess_project_root())
    if "accessions" not in st.session_state:
        st.session_state.accessions = []
    if "current_index" not in st.session_state:
        st.session_state.current_index = 0
    if "classification_df" not in st.session_state:
        st.session_state.classification_df = None
    if "classification_path" not in st.session_state:
        st.session_state.classification_path = None


def _load_exams() -> None:
    project_root = Path(st.session_state.annotation_root)
    archive_dir = project_root / "archive"
    if not archive_dir.is_dir():
        st.error(f"Archive directory not found: {archive_dir}")
        return
    try:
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


def _apply_label(label: int) -> None:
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
    _save_classification(df, Path(path), accession, label)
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
        st.session_state.annotation_root = st.text_input(
            "Project root", value=st.session_state.annotation_root, key="density_root"
        )
        st.checkbox(
            "Show only unclassified", value=True, key="show_only_unclassified",
            on_change=_load_exams,
        )
        if st.button("Load exams"):
            _load_exams()
        if st.button("Backup classification CSV"):
            try:
                backup_classification_csv(st.session_state.annotation_root)
                st.success("Backup completed.")
            except Exception as exc:
                st.error(str(exc))

    project_root = Path(st.session_state.annotation_root)
    if st.session_state.classification_path != str(_resolve_classification_path(project_root)):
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

    st.caption("Press 1–4 to save the exam density or 5 to flag an issue.")
    class_cols = st.columns(5)
    for idx, label in enumerate(sorted(LABELS.keys())):
        class_cols[idx].button(
            LABELS[label], key=f"label_{label}", shortcut=str(label),
            on_click=_apply_label, args=(label,),
        )

    archive_dir = project_root / "archive"
    _render_exam(archive_dir, accession)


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

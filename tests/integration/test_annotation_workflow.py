"""Exercise the two labeling tools against one synthetic archive."""

import os
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from mammography.data.csv_loader import load_dataset_dataframe
from mammography.data.dataset import MammoDensityDataset

APPS = Path(__file__).resolve().parents[2] / "src/mammography/apps"


@pytest.fixture
def archive(tmp_path, valid_dicom_dataset, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "archive/007"
    folder.mkdir(parents=True)
    (folder.parent / "train.csv").write_text(
        "AccessionNumber,PatientID,Laterality,target\n007,TEST_PATIENT_001,L,0\n"
    )
    for name in ("cc", "mlo"):
        valid_dicom_dataset.ViewPosition = name.upper()
        valid_dicom_dataset.save_as(folder / f"{name}.dcm", enforce_file_format=True)
    return tmp_path


def open_app(script):
    app = AppTest.from_file(str(APPS / script), default_timeout=20).run()
    assert not app.exception
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    assert not app.error


def test_label_to_training(archive):
    density = open_app("density_classifier/streamlit_app.py")
    click(density, "Load exams")
    click(density, "3 - Mostly Dense")
    exams = load_dataset_dataframe(None, dataset="archive")
    assert exams.accession.tolist() == ["007"]
    assert exams.professional_label.tolist() == [3]

    roi = open_app("patch_marking/streamlit_app.py")
    click(roi, "Load studies")
    assert roi.number_input(key="roi_size").value == 448
    assert roi.number_input(key="roi_center_x").value == 64
    roi.selectbox(key="dicom_file").select("mlo.dcm").run()
    roi.number_input(key="roi_size").set_value(64).run()
    click(roi, "Save ROI")
    click(roi, "Save ROI")
    patches = load_dataset_dataframe("annotations.csv")
    assert patches.accession.tolist() == ["007", "007"]
    assert patches.professional_label.tolist() == [3, 3]
    assert patches.view.tolist() == ["MLO", "MLO"]
    assert patches.patient_id.tolist() == ["TEST_PATIENT_001"] * 2
    assert [Path(p).name for p in patches.image_path] == ["mlo.png", "mlo_1.png"]
    with Image.open(patches.image_path[0]) as image:
        assert image.size == (64, 64)
    dataset = MammoDensityDataset(patches.to_dict("records"), img_size=64, train=False)
    tensor, label, metadata, _ = dataset[0]
    assert tuple(tensor.shape) == (3, 64, 64)
    assert label == 2
    assert metadata["accession"] == "007"


def test_legacy_files_in_dashboard(archive):
    (archive / "classificacao.csv").write_text(
        "AccessionNumber,Classification,ClassificationDate\n"
    )
    (archive / "markups.csv").write_text(
        "AccessionNumber,DCM_Filename,Adjusted_ROI_Center_X,"
        "Adjusted_ROI_Center_Y,ROI_Size,Saved_PNG_Filename\n"
    )
    density = open_app("web_ui/pages/6_Density_Labeling.py")
    click(density, "Load exams")
    click(density, "2 - Mostly Fatty")
    roi = open_app("web_ui/pages/7_ROI_Annotation.py")
    click(roi, "Load studies")
    click(roi, "Save ROI")
    assert not (archive / "annotations.csv").exists()
    assert not (archive / "classification.csv").exists()
    assert load_dataset_dataframe("markups.csv").professional_label.tolist() == [2]
    click(density, "Backup classification CSV")
    click(roi, "Backup PNGs")
    assert list(archive.glob("backups/*/classificacao.csv"))
    assert list(archive.glob("png_backups/*/markups.csv"))
    assert list(archive.glob("png_backups/*/007/cc.png"))
    other = archive / "archive/007/unrelated.png"
    other.write_bytes(b"original")
    roi.checkbox[1].check().run()
    click(roi, "Cleanup PNGs")
    assert other.read_bytes() == b"original"
    assert not (archive / "archive/007/cc.png").exists()
    assert pd.read_csv("markups.csv").empty


def test_patch_path_cannot_leave_study(archive):
    pd.DataFrame([{"AccessionNumber": "007", "Classification": 1}]).to_csv(
        "classification.csv", index=False
    )
    (archive / "annotations.csv").write_text(
        "AccessionNumber,DCM_Filename,Saved_PNG_Filename\n007,cc.dcm,../other.png\n"
    )
    with pytest.raises(ValueError, match="(path|filename|directory)"):
        load_dataset_dataframe("annotations.csv")


def test_desktop_uses_same_files(archive, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    from mammography.apps.patch_marking.data_manager import DataManager
    from mammography.apps.patch_marking.ui_viewer import ImageViewerUI, plt
    from mammography.apps.density_classifier.dicom_loader import load_dicom_task
    from mammography.apps.density_classifier.utils import (
        load_classifications,
        save_classification,
    )

    labels = archive / "classificacao.csv"
    save_classification(load_classifications(labels), labels, "007", 4)
    folder = archive / "archive/007"
    buffer = {}
    load_dicom_task(sorted(folder.glob("*.dcm")), "007", buffer)
    assert buffer["007"][:, :1024].any() and buffer["007"][:, 1024:].any()
    viewer = ImageViewerUI(DataManager(str(archive / "archive")))
    try:
        viewer.roi_selector.set_center(60, 70, 128, 128)
        viewer.save_roi()
        assert load_dataset_dataframe(
            "annotations.csv"
        ).professional_label.tolist() == [4]
    finally:
        plt.close(viewer.fig)


@pytest.mark.parametrize(
    "command,package",
    [
        ("label-patches", "patch_marking"),
        ("label-density", "density_classifier"),
    ],
)
def test_desktop_cli_uses_callers_archive(archive, monkeypatch, command, package):
    from importlib import import_module
    from mammography import cli

    if command == "label-density":
        pytest.importorskip("cv2")
    entry = import_module(f"mammography.apps.{package}.main")
    roots = []
    monkeypatch.setattr(entry, "main", lambda: roots.append(Path.cwd()))
    assert cli.main([command, "--desktop"]) == 0
    assert roots == [archive]


def test_skip_flag_and_explicit_density_source(archive):
    (archive / "classification.csv").write_text(
        "AccessionNumber,Classification\n007,5\n"
    )
    (archive / "classificacao.csv").write_text(
        "AccessionNumber,Classification\n007,1\n"
    )
    assert load_dataset_dataframe(
        "classificacao.csv", "archive"
    ).professional_label.tolist() == [1]
    roi = open_app("patch_marking/streamlit_app.py")
    click(roi, "Load studies")
    click(roi, "Save ROI")
    with pytest.raises(ValueError, match="No usable ROI"):
        load_dataset_dataframe("annotations.csv")
    df = load_dataset_dataframe("annotations.csv", exclude_class_5=False)
    assert df.professional_label.tolist() == [5]


@pytest.mark.parametrize(
    "preset,filename",
    [
        ("Labeled exams", "classification.csv"),
        ("Annotated ROIs", "annotations.csv"),
    ],
)
def test_training_uses_selected_annotation_project(archive, preset, filename):
    app = AppTest.from_string("""
import streamlit as st
from mammography.apps.web_ui.pages.training.config_sections import render_data_section

st.session_state.result = render_data_section()
""")
    app.session_state.annotation_root = str(archive)
    app.run()
    app.selectbox[0].select(preset).run()
    assert not app.exception
    config = app.session_state.result
    assert config["csv"] == str(archive / filename)
    assert config["dicom_root"] == str(archive / "archive")
    assert config["split_mode"] == "patient"


@pytest.mark.parametrize(
    "script,key,load",
    [
        ("density_classifier", "density_root", "Load exams"),
        ("patch_marking", "patch_root", "Load studies"),
    ],
)
def test_server_selects_annotation_projects(archive, monkeypatch, script, key, load):
    empty = archive / "empty"
    empty.mkdir()
    monkeypatch.setenv(
        "MAMMOGRAPHY_ANNOTATION_ROOTS", os.pathsep.join(map(str, [empty, archive]))
    )
    app = open_app(f"{script}/streamlit_app.py")
    assert not app.text_input
    assert app.session_state.annotation_root == str(empty)
    app.selectbox(key=key).select(1).run()
    assert app.session_state.annotation_root == str(archive)
    click(app, load)
    assert any("007" in c.value for c in app.caption)
    app.selectbox(key=key).select(0).run()
    assert not app.exception
    assert not any("007" in c.value for c in app.caption)

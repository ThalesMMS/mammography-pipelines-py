"""Security boundaries for the annotation tools and embedding logs."""

import logging
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mammography.apps.annotation_project import select_project
from mammography.apps.density_classifier.utils import backup_classification_csv
from mammography.apps.patch_marking.utils import backup_pngs, cleanup_pngs
from mammography.models.embeddings import resnet50_extractor
from mammography.utils.annotation_paths import annotation_child, study_files


@pytest.mark.parametrize(
    "name",
    ["", ".", "..", "../x", r"..\x", "/tmp", r"C:\x", "a:b.png", "NUL.png", "x.", "x "],
)
def test_annotation_names_must_be_single_components(tmp_path, name):
    with pytest.raises(ValueError):
        annotation_child(tmp_path, name)


def test_project_selection_uses_only_server_roots(tmp_path, monkeypatch):
    allowed = [tmp_path / "a", tmp_path / "b"]
    for root in allowed:
        root.mkdir()
    monkeypatch.setenv(
        "MAMMOGRAPHY_ANNOTATION_ROOTS", os.pathsep.join(map(str, allowed))
    )

    class State(dict):
        pass

    st = SimpleNamespace(
        session_state=State(annotation_root=str(tmp_path)),
        selectbox=Mock(return_value=1),
    )
    assert select_project(st, "density_root") == allowed[1]
    assert st.session_state.annotation_root == str(allowed[1])
    assert st.selectbox.call_args.kwargs["index"] == 0


@pytest.mark.parametrize("name", ["classification.csv", "classificacao.csv"])
def test_linked_classifications_cannot_be_backed_up(tmp_path, name):
    private = tmp_path / "private"
    private.write_text("sensitive")
    (tmp_path / name).hardlink_to(private)
    with pytest.raises(ValueError):
        backup_classification_csv(str(tmp_path))
    assert not (tmp_path / "backups").exists()


def test_study_and_backup_links_are_rejected(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sample.dcm").touch()
    (archive / "007").symlink_to(outside, target_is_directory=True)
    (tmp_path / "png_backups").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        study_files(archive, "007", ".dcm")
    with pytest.raises(ValueError):
        backup_pngs(str(archive), [], str(tmp_path))
    assert [p.name for p in outside.iterdir()] == ["sample.dcm"]


def test_linked_crop_blocks_backup_and_cleanup_before_deletion(tmp_path):
    archive = tmp_path / "archive"
    folder = archive / "007"
    folder.mkdir(parents=True)
    (folder / "valid.png").touch()
    private = tmp_path / "private"
    private.write_bytes(b"secret")
    (folder / "linked.png").hardlink_to(private)
    csv = tmp_path / "annotations.csv"
    rows = "AccessionNumber,Saved_PNG_Filename\n007,valid.png\n007,linked.png\n"
    csv.write_text(rows)
    with pytest.raises(ValueError):
        cleanup_pngs(str(archive), ["007"], str(tmp_path), confirm=True)
    assert csv.read_text() == rows
    assert (folder / "valid.png").exists()
    assert (folder / "linked.png").exists()
    with pytest.raises(ValueError):
        backup_pngs(str(archive), ["007"], str(tmp_path))
    assert not list((tmp_path / "png_backups").rglob("linked.png"))


def test_embedding_logs_omit_ids_and_exception_contents(monkeypatch, caplog):
    image = SimpleNamespace(image_id="sensitive-image-123")
    extractor = Mock(
        device=torch.device("cpu"),
        config={"input_adapter": "1to3_replication"},
    )
    extractor.model.return_value = torch.ones((1, 2048))
    factory = Mock(return_value=object())
    monkeypatch.setattr(
        resnet50_extractor, "create_embedding_vector_from_extraction", factory
    )
    extract = resnet50_extractor.ResNet50Extractor.extract_embedding
    with caplog.at_level(logging.INFO, logger=resnet50_extractor.__name__):
        assert extract(extractor, image) is factory.return_value
        assert factory.call_args.kwargs["image_id"] == image.image_id
        extractor.model.side_effect = ValueError("private-path/" + image.image_id)
        assert extract(extractor, image) is None
    assert "Successfully extracted" in caplog.text
    assert "ValueError" in caplog.text
    assert "private-path" not in caplog.text
    assert image.image_id not in caplog.text

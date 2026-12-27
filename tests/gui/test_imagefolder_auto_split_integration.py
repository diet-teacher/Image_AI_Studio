"""Real CPU graduation through MainWindow; no fabricated training results."""
import hashlib
import json
from pathlib import Path
import threading

from PIL import Image
from PySide6.QtCore import Qt
import pytest
import torch

from image_ai_studio.gui.main_window import MainWindow
from image_ai_studio.inference.single_image_inference import InferenceRequest, run_single_image_inference
from image_ai_studio.model_definition.serialization import save_model_spec
from image_ai_studio.model_definition.specs import FlattenSpec, LinearSpec, ModelSpec
from image_ai_studio.training import imagefolder_workflow as workflow
from image_ai_studio.training.imagefolder_resume import load_imagefolder_resume_metadata, metadata_path_for_checkpoint


def _images(root: Path, count: int = 8) -> None:
    for name, color in (("cat", (240, 240, 240)), ("dog", (15, 15, 15))):
        folder = root / name
        folder.mkdir(parents=True)
        for index in range(count):
            Image.new("RGB", (12, 12), color).save(folder / f"{index}.png")


@pytest.fixture
def gui(tmp_path, qtbot, monkeypatch):
    rng = torch.get_rng_state()
    # Device discovery only: all training/inference below is the real CPU path.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    page = window._training_page
    window._tabs.setCurrentWidget(page)
    root = tmp_path / "classes"
    _images(root)
    model = tmp_path / "model.json"
    save_model_spec(ModelSpec(name="auto_split_cpu", input_shape=(3, 8, 8),
                             layers=[FlattenSpec(), LinearSpec(out_features=2)]), model)
    page._model_json_edit.setText(str(model))
    page._dataset_root_edit.setText(str(root))
    page._output_dir_edit.setText(str(tmp_path / "out"))
    page._device_combo.setCurrentText("cpu")
    page._export_torchscript_check.setChecked(False)
    page._epochs_spin.setValue(1)
    page._batch_size_spin.setValue(2)
    page._seed_spin.setValue(17)
    page._dataset_layout_combo.setCurrentIndex(page._dataset_layout_combo.findData("auto_split"))
    page._val_fraction_spin.setValue(0.25)
    page._test_fraction_spin.setValue(0.25)
    try:
        yield page, root
    finally:
        try:
            if page._thread is not None:
                page._on_stop_clicked()
                qtbot.waitUntil(lambda: page._thread is None, timeout=30000)
            window.close()
        finally:
            torch.set_rng_state(rng)


def _run(page, qtbot, status="Completed"):
    qtbot.mouseClick(page._start_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: page._thread is None and page._start_button.isEnabled(), timeout=30000)
    assert page._status_label.text() == status, page._error_summary_label.text()
    assert page._worker is None
    assert not page._stop_button.isEnabled()
    assert page._dataset_root_edit.isEnabled()
    assert page._dataset_layout_combo.isEnabled()


def _bundle(output: Path):
    manifest = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    expected = ["model_definition.json", "best_model_state_dict.pt", "class_mapping.json"]
    assert [entry["filename"] for entry in manifest["artifacts"]] == expected
    for entry in manifest["artifacts"]:
        raw = (output / entry["filename"]).read_bytes()
        assert entry["size_bytes"] == len(raw)
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
    mapping = json.loads((output / "class_mapping.json").read_text(encoding="utf-8"))
    assert mapping["classes"] == ["cat", "dog"]
    assert mapping["class_to_idx"] == {"cat": 0, "dog": 1}
    assert (output / "training_history.json").is_file()
    assert (output / "test_result.json").is_file()


def test_main_window_auto_split_cpu_artifacts_inference_and_repeat(gui, tmp_path, qtbot, monkeypatch):
    page, root = gui
    observed = []
    splitter = workflow.make_imagefolder_auto_split_datasets
    gui_thread = threading.get_ident()

    def observe(*args, **kwargs):
        result = splitter(*args, **kwargs)
        membership = []
        for subset in (result.train, result.val, result.test):
            membership.append([(Path(subset.dataset.samples[i][0]).relative_to(root).as_posix(),
                                subset.dataset.samples[i][1]) for i in subset.indices])
        observed.append((membership, kwargs.copy(), threading.get_ident()))
        return result

    monkeypatch.setattr(workflow, "make_imagefolder_auto_split_datasets", observe)
    assert not any((root / name).exists() for name in ("train", "val", "test"))
    for index in range(2):
        output = tmp_path / f"graduation-{index}"
        page._output_dir_edit.setText(str(output))
        _run(page, qtbot)
        assert page._global_epoch_label.text() == "1"
        assert page._progress_bar.value() == page._progress_bar.maximum()
        assert page._error_summary_label.text() == ""
        _bundle(output)
        result = run_single_image_inference(InferenceRequest(
            model_json_path=output / "model_definition.json",
            state_dict_path=output / "best_model_state_dict.pt",
            class_mapping_path=output / "class_mapping.json", image_path=root / "cat/0.png",
            device="cpu", precision="fp32"))
        assert result.predicted_class in ("cat", "dog")
        assert 0 <= result.confidence <= 1
        assert sum(result.probabilities.values()) == pytest.approx(1)
    assert len(observed) == 2  # One preparation per actual GUI run, no duplicate wiring.
    assert observed[0][0] == observed[1][0]
    for membership, kwargs, worker_thread in observed:
        assert worker_thread != gui_thread
        assert (kwargs["seed"], kwargs["val_fraction"], kwargs["test_fraction"]) == (17, .25, .25)
        groups = [set(items) for items in membership]
        assert [len(group) for group in groups] == [8, 4, 4]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert set.union(*groups) == {(f"{name}/{i}.png", label) for label, name in enumerate(("cat", "dog")) for i in range(8)}
        for group, per_class in zip(groups, (4, 2, 2)):
            assert [sum(label == target for _, label in group) for target in (0, 1)] == [per_class] * 2


@pytest.mark.parametrize("problem", ["fraction", "missing"])
def test_invalid_input_can_be_corrected_and_rerun(gui, tmp_path, qtbot, problem):
    page, root = gui
    if problem == "fraction":
        page._val_fraction_spin.setValue(.9)
    else:
        page._dataset_root_edit.setText(str(tmp_path / "missing"))
    _run(page, qtbot, "Failed")
    assert 0 < len(page._error_summary_label.text()) <= 500
    assert not (tmp_path / "out").exists()
    page._val_fraction_spin.setValue(.25)
    page._dataset_root_edit.setText(str(root))
    _run(page, qtbot)
    assert page._error_summary_label.text() == ""
    assert page._global_epoch_label.text() == "1"
    _bundle(tmp_path / "out")


def _checkpoint_first(page, tmp_path, qtbot):
    checkpoint = tmp_path / "checkpoints/first.pt"
    page._checkpoint_out_edit.setText(str(checkpoint))
    _run(page, qtbot)
    metadata = load_imagefolder_resume_metadata(metadata_path_for_checkpoint(checkpoint))
    assert (metadata.split_seed, metadata.split_val_fraction, metadata.split_test_fraction) == (17, .25, .25)
    page._resume_from_edit.setText(str(checkpoint))
    page._checkpoint_out_edit.setText(str(tmp_path / "new-checkpoint/resumed.pt"))
    page._output_dir_edit.setText(str(tmp_path / "resumed"))
    return checkpoint


def test_unchanged_auto_split_checkpoint_resumes_through_gui(gui, tmp_path, qtbot):
    page, _ = gui
    _checkpoint_first(page, tmp_path, qtbot)
    _run(page, qtbot)
    assert page._global_epoch_label.text() == "2"
    assert (tmp_path / "new-checkpoint/resumed.pt").is_file()
    _bundle(tmp_path / "resumed")


@pytest.mark.parametrize("change", ["seed", "fraction", "membership"])
def test_changed_resume_identity_rejected_before_publication(gui, tmp_path, qtbot, change):
    page, root = gui
    checkpoint = _checkpoint_first(page, tmp_path, qtbot)
    original = checkpoint.read_bytes()
    if change == "seed":
        page._seed_spin.setValue(18)
    elif change == "fraction":
        page._val_fraction_spin.setValue(.26)
    else:
        (root / "cat/0.png").rename(root / "cat/renamed.png")
    _run(page, qtbot, "Failed")
    assert "cannot resume: checkpoint metadata field" in page._error_summary_label.text()
    assert not (tmp_path / "resumed").exists()
    assert not (tmp_path / "new-checkpoint").exists()
    assert checkpoint.read_bytes() == original


def test_prepared_layout_still_trains_through_main_window(gui, tmp_path, qtbot):
    page, _ = gui
    root = tmp_path / "prepared"
    for split in ("train", "val", "test"):
        _images(root / split, count=2)
    page._dataset_layout_combo.setCurrentIndex(page._dataset_layout_combo.findData("prepared"))
    page._dataset_root_edit.setText(str(root))
    _run(page, qtbot)
    _bundle(tmp_path / "out")

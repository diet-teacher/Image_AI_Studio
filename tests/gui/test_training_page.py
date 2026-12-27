"""`TrainingPage` wiring 테스트(Phase 5C). fake backend를 주입한
`TrainingController`로 실제 학습 없이: 초기 state, widget→request 매핑,
Start/Stop lifecycle, progress/finished/failed 표시, 반복 실행만
검증한다. 실제 CPU 학습 1개는 `test_training_page_integration.py`가
따로 담당한다."""
from __future__ import annotations

import threading
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtWidgets import QFileDialog

from image_ai_studio.application.training_controller import TrainingController
from image_ai_studio.gui.training_page import TrainingPage, parse_class_weights
from image_ai_studio.training.imagefolder_workflow import ImageFolderWorkflowResult
from image_ai_studio.training.loop import TrainingHistory, TrainingProgress


def _fake_result(stop_reason: str = "completed") -> ImageFolderWorkflowResult:
    history = TrainingHistory(
        train_losses=[0.5], val_losses=[0.4], val_accuracies=[0.9],
        best_epoch=1, best_val_loss=0.4,
    )
    return ImageFolderWorkflowResult(
        history=history,
        test_loss=0.3,
        test_accuracy=0.95,
        best_model_state_dict_path="best.pt",
        training_history_path="history.json",
        class_mapping_path="class_mapping.json",
        test_result_path="test_result.json",
        checkpoint_path=None,
        checkpoint_metadata_path=None,
        torchscript_model_path=None,
        torchscript_metadata_path=None,
        stop_reason=stop_reason,
    )


def _make_progress(*, run_epoch: int, total_run_epochs: int, global_epoch: int) -> TrainingProgress:
    return TrainingProgress(
        run_epoch=run_epoch, total_run_epochs=total_run_epochs, global_epoch=global_epoch,
        train_loss=1.23, val_loss=1.45, val_accuracy=0.5, learning_rate=1e-2,
        best_epoch=1, best_val_loss=1.45, epochs_without_improvement=0,
        stopped_early=False, epoch_duration_seconds=0.5,
    )


def _start_and_wait(page: TrainingPage, controller: TrainingController, qtbot, timeout: int = 5000) -> None:
    """`page._on_start_clicked()`을 호출한 뒤 `_on_finished`/`_on_failed`
    가 실제로 GUI를 다 갱신할 때까지 polling으로 기다린다.

    `qtbot.waitSignal(page._worker.finished, ...)`처럼 signal 자체가
    fire하는 시점만 기다리는 방식은 두 가지 race가 있다: (1) fake
    backend가 즉시 반환하면 `_on_start_clicked()`가 끝나기도 전에
    worker thread가 이미 끝나버려 signal을 놓칠 수 있고, (2) 설령
    signal을 놓치지 않더라도, `worker.finished`에는 `page._on_finished`
    (GUI 갱신)와 `page._thread.quit`가 **각각 별도의 queued connection**
    으로 연결돼 있어, `qtbot.waitSignal()`이 감지하는 시점과
    `page._on_finished`이 실제로 GUI를 다 갱신한 시점이 반드시 같지
    않다(실측: `waitSignal` 반환 직후에도 `_start_button`이 아직
    비활성 상태인 경우를 재현함).

    `_finish_common()`(=`_on_finished`/`_on_failed`의 마지막 단계)이
    끝나야만 `_start_button`이 다시 활성화되므로, 이 조건으로 polling
    하면 GUI가 실제로 다 갱신된 뒤에만 반환된다(`waitUntil`은 조건이
    참이 될 때까지 Qt 이벤트를 계속 처리하므로 안전하다)."""
    page._on_start_clicked()
    qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=timeout)


def _wait_for_thread_cleanup(page: TrainingPage, qtbot, timeout: int = 5000) -> None:
    """`page._thread`가 실제로 멈추거나(`isRunning() is False`) 이미
    `deleteLater()`로 해제되어 C++ 쪽 객체에 더 이상 접근할 수 없는
    상태(`RuntimeError`)가 될 때까지 기다린다 -- Start 버튼 재활성화
    시점(`_start_and_wait`)과 실제 QThread teardown 완료 시점은 서로
    다른 queued event이므로 별도로 확인해야 한다."""

    def _cleaned_up() -> bool:
        try:
            return page._thread is None or page._thread.isRunning() is False
        except RuntimeError:
            return True

    qtbot.waitUntil(_cleaned_up, timeout=timeout)


def _fill_minimum_valid_fields(page: TrainingPage, tmp_path) -> None:
    (tmp_path / "model.json").write_text("{}")
    (tmp_path / "dataset").mkdir()
    (tmp_path / "out").mkdir()
    page._model_json_edit.setText(str(tmp_path / "model.json"))
    page._dataset_root_edit.setText(str(tmp_path / "dataset"))
    page._output_dir_edit.setText(str(tmp_path / "out"))


# -- parse_class_weights() -----------------------------------------------------


def test_parse_class_weights_empty_is_none() -> None:
    assert parse_class_weights("") is None
    assert parse_class_weights("   ") is None


def test_parse_class_weights_parses_comma_separated_floats() -> None:
    assert parse_class_weights("1.0, 2.0, 1.5") == (1.0, 2.0, 1.5)


def test_parse_class_weights_invalid_number_raises() -> None:
    with pytest.raises(ValueError, match="invalid class weights"):
        parse_class_weights("1.0, notanumber")


# -- initial state --------------------------------------------------------------


def test_initial_state(qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)

    assert page._status_label.text() == "Idle"
    assert page._start_button.isEnabled() is True
    assert page._stop_button.isEnabled() is False
    assert page._scheduler_factor_spin.isEnabled() is False  # scheduler 기본 None
    assert page._gradient_clip_spin.isEnabled() is False  # optional 기본 비활성
    assert page._export_torchscript_check.isChecked() is True  # backend 기본값과 일치


# -- set_model_json_path(): Model Designer handoff into the existing field ------


def test_set_model_json_path_updates_existing_model_json_widget(tmp_path, qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)

    page.set_model_json_path(str(tmp_path / "designed.json"))

    assert page._model_json_edit.text() == str(tmp_path / "designed.json")


def test_set_model_json_path_feeds_build_training_request(tmp_path, qtbot) -> None:
    """The value set via the CP2 setter is consumed by the *existing*
    _build_request -> build_training_request path, not a second request path."""
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    handoff = tmp_path / "from_designer.json"
    page.set_model_json_path(str(handoff))

    request = page._build_request()

    assert request.model_json_path == Path(handoff)


def test_set_model_json_path_then_manual_edit_is_authoritative(tmp_path, qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    page.set_model_json_path(str(tmp_path / "from_designer.json"))

    # A later Browse / direct typing overrides the handoff value.
    page._model_json_edit.setText(str(tmp_path / "manually_chosen.json"))
    request = page._build_request()

    assert request.model_json_path == Path(tmp_path / "manually_chosen.json")


def test_model_browse_after_handoff_is_authoritative(tmp_path, monkeypatch, qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    page.set_model_json_path(str(tmp_path / "from_designer.json"))
    browsed = tmp_path / "browse_selected.json"
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(browsed), ""))
    )

    page._on_browse_model_json()
    request = page._build_request()

    assert page._model_json_edit.text() == str(browsed)
    assert request.model_json_path == browsed


def test_set_model_json_path_does_not_start_training_or_change_lifecycle(tmp_path, qtbot) -> None:
    controller = TrainingController(backend=lambda *a, **k: _fake_result())
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)

    page.set_model_json_path(str(tmp_path / "designed.json"))

    assert controller.state == "idle"
    assert page.is_training_active() is False
    assert page._thread is None
    assert page._worker is None
    assert page._start_button.isEnabled() is True
    assert page._stop_button.isEnabled() is False
    assert page._status_label.text() == "Idle"


# -- widget -> request mapping ---------------------------------------------------


def test_basic_fields_map_to_request(tmp_path, qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    page._epochs_spin.setValue(3)
    page._batch_size_spin.setValue(16)
    page._learning_rate_spin.setValue(0.0005)
    page._optimizer_combo.setCurrentText("sgd")
    page._device_combo.setCurrentText("cpu")
    page._precision_combo.setCurrentText("fp32")

    request = page._build_request()

    assert request.training_config.epochs == 3
    assert request.training_config.batch_size == 16
    assert request.training_config.learning_rate == pytest.approx(0.0005)
    assert request.training_config.optimizer == "sgd"
    assert request.device == "cpu"
    assert request.training_config.precision == "fp32"


def test_cuda_device_selection_maps_to_request(tmp_path, qtbot) -> None:
    """Phase 5C §56: QThread+CUDA wiring 자체는 이미 Phase 5B
    (`test_qt_training_worker_integration.py`)가 검증했으므로 여기서는
    fake backend로 GUI의 device 선택이 request에 그대로 전달되는지만
    확인한다(전체 CUDA GUI 통합 반복 불필요)."""
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    if page._device_combo.findText("cuda") < 0:
        pytest.skip("no CUDA device detected on this machine")

    page._device_combo.setCurrentText("cuda")

    request = page._build_request()

    assert request.device == "cuda"


def test_advanced_fields_map_to_request(tmp_path, qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    page._gradient_clip_check.setChecked(True)
    page._gradient_clip_spin.setValue(2.5)
    page._early_stopping_check.setChecked(True)
    page._early_stopping_spin.setValue(4)
    page._checkpoint_every_check.setChecked(True)
    page._checkpoint_every_spin.setValue(2)
    page._class_weights_edit.setText("1.0, 3.0")
    page._scheduler_combo.setCurrentText("plateau")
    page._scheduler_factor_spin.setValue(0.5)
    page._scheduler_patience_spin.setValue(2)
    page._pin_memory_check.setChecked(True)
    page._non_blocking_check.setChecked(True)

    request = page._build_request()

    assert request.training_config.gradient_clip_norm == pytest.approx(2.5)
    assert request.training_config.early_stopping_patience == 4
    assert request.checkpoint_every == 2
    assert request.training_config.class_weights == (1.0, 3.0)
    assert request.training_config.lr_scheduler == "plateau"
    assert request.training_config.lr_scheduler_factor == pytest.approx(0.5)
    assert request.training_config.lr_scheduler_patience == 2
    assert request.pin_memory is True
    assert request.non_blocking is True


def test_optional_fields_disabled_map_to_none(tmp_path, qtbot) -> None:
    """checkbox가 꺼져 있으면 spin box 값이 남아 있어도 None으로
    나가야 한다(값을 0 같은 sentinel로 바꾸지 않는다는 계약)."""
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    page._gradient_clip_spin.setValue(9.9)  # 값은 채워져 있지만 checkbox는 꺼져 있음

    request = page._build_request()

    assert request.training_config.gradient_clip_norm is None
    assert request.training_config.early_stopping_patience is None
    assert request.checkpoint_every is None
    assert request.resume_from is None
    assert request.checkpoint_out is None


def test_request_construction_failure_shows_gui_failure_without_starting_controller(
    tmp_path, qtbot
) -> None:
    """§"request 조립 실패": epochs=0처럼 TrainingConfig가 거부하는
    값이면 controller.begin_run()이 아예 호출되지 않아야 한다(GUI-level
    실패와 controller state를 혼동하지 않는다)."""
    controller = TrainingController(backend=lambda *a, **k: _fake_result())
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)
    page._epochs_spin.setValue(0)  # QSpinBox 최솟값이 1이므로 강제로 우회
    page._epochs_spin.setMinimum(0)
    page._epochs_spin.setValue(0)

    page._on_start_clicked()

    assert controller.state == "idle"  # begin_run()이 호출되지 않았다
    assert page._status_label.text() == "Failed"
    assert page._error_summary_label.text() != ""


# -- Start/Running lifecycle ------------------------------------------------------


def test_start_disables_controls_and_enables_stop(tmp_path, qtbot) -> None:
    backend_started = threading.Event()
    let_backend_finish = threading.Event()

    def blocking_backend(request, *, progress_callback=None, should_stop=None):
        backend_started.set()
        assert let_backend_finish.wait(timeout=5)
        return _fake_result()

    controller = TrainingController(backend=blocking_backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    page._on_start_clicked()
    assert backend_started.wait(timeout=5)

    assert page._start_button.isEnabled() is False
    assert page._model_json_edit.isEnabled() is False
    assert page._stop_button.isEnabled() is True
    assert page._status_label.text() == "Running..."

    let_backend_finish.set()
    qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=5000)

    assert page._start_button.isEnabled() is True
    assert page._stop_button.isEnabled() is False


# -- progress display ----------------------------------------------------------


def test_progress_bar_uses_run_epoch_not_global_epoch(tmp_path, qtbot) -> None:
    """progress bar semantics: resume 상황(global_epoch=4, run_epoch=1,
    total_run_epochs=2)에서도 progress bar는 1/2를 보여줘야 한다 --
    4/2처럼 잘못된 비율을 보여주면 안 된다."""

    def one_progress_backend(request, *, progress_callback=None, should_stop=None):
        progress_callback(_make_progress(run_epoch=1, total_run_epochs=2, global_epoch=4))
        return _fake_result()

    controller = TrainingController(backend=one_progress_backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    _start_and_wait(page, controller, qtbot)

    assert page._progress_bar.maximum() == 2
    assert page._progress_bar.value() == 1
    assert page._global_epoch_label.text() == "4"
    assert page._train_loss_label.text() == "1.2300"


class _ThreadRecordingTrainingPage(TrainingPage):
    """`_on_progress`가 어느 thread에서 실제로 실행되는지 기록하는
    테스트 전용 subclass. `monkeypatch.setattr(TrainingPage, ...)`로
    class attribute를 사후에 갈아끼우는 방식은 Qt의 connect() 시점
    slot 해석에 영향을 줘 검증하려는 바로 그 thread-affinity 결과를
    바꿔버리는 것으로 실험 확인됐다 -- 실제 production과 동일하게
    class 정의 시점부터 override된 진짜 subclass를 써야 한다."""

    def __init__(self, *args, **kwargs) -> None:
        self.observed_progress_thread_ids: list[int] = []
        super().__init__(*args, **kwargs)

    def _on_progress(self, progress) -> None:
        self.observed_progress_thread_ids.append(threading.get_ident())
        super()._on_progress(progress)


def test_progress_handler_runs_on_main_qt_thread_not_worker_thread(tmp_path, qtbot) -> None:
    """Phase 5B에서 empirical하게 확인한 signal thread-affinity 함정
    (plain 함수/lambda에 connect하면 emit이 일어난 worker thread에서
    직접 실행됨, docs/phase5b_..._design.md §9)을 Phase 5C GUI에서도
    실제로 지키고 있는지 고정한다 -- `TrainingPage._on_progress`(실제
    QObject bound method)가 항상 main/GUI thread에서 실행돼야 한다."""
    main_thread_id = threading.get_ident()

    def recording_backend(request, *, progress_callback=None, should_stop=None):
        assert threading.get_ident() != main_thread_id  # backend 자신은 worker thread에서 돈다
        progress_callback(_make_progress(run_epoch=1, total_run_epochs=1, global_epoch=1))
        return _fake_result()

    controller = TrainingController(backend=recording_backend)
    page = _ThreadRecordingTrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    _start_and_wait(page, controller, qtbot)

    assert page.observed_progress_thread_ids == [main_thread_id]


# -- Stop lifecycle --------------------------------------------------------------


def test_stop_button_requests_cooperative_stop_and_shows_stopping(tmp_path, qtbot) -> None:
    backend_started = threading.Event()
    observed = {}

    def stoppable_backend(request, *, progress_callback=None, should_stop=None):
        backend_started.set()
        deadline = threading.Event()
        deadline.wait(timeout=0.2)  # cooperative stop이 반영될 짧은 여유
        observed["should_stop_value"] = should_stop()
        return _fake_result(stop_reason="user_stopped")

    controller = TrainingController(backend=stoppable_backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    page._on_start_clicked()
    assert backend_started.wait(timeout=5)

    page._on_stop_clicked()
    assert page._status_label.text() == "Stopping after current epoch..."
    assert page._stop_button.isEnabled() is False

    qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=5000)

    assert observed["should_stop_value"] is True
    assert page._status_label.text() == "Training stopped by user"


# -- finished stop_reason mapping ------------------------------------------------


@pytest.mark.parametrize(
    ("stop_reason", "expected_text"),
    [
        ("completed", "Completed"),
        ("early_stopped", "Training stopped by early stopping"),
        ("user_stopped", "Training stopped by user"),
    ],
)
def test_finished_status_text_matches_stop_reason(stop_reason, expected_text, tmp_path, qtbot) -> None:
    controller = TrainingController(backend=lambda *a, **k: _fake_result(stop_reason=stop_reason))
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    _start_and_wait(page, controller, qtbot)

    assert page._status_label.text() == expected_text
    assert page._start_button.isEnabled() is True
    assert page._stop_button.isEnabled() is False


# -- failed handler ---------------------------------------------------------------


def test_failed_backend_shows_error_and_restores_controls(tmp_path, qtbot) -> None:
    def failing_backend(request, *, progress_callback=None, should_stop=None):
        raise ValueError("bad dataset")

    controller = TrainingController(backend=failing_backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    _start_and_wait(page, controller, qtbot)

    assert page._status_label.text() == "Failed"
    assert "ValueError" in page._error_summary_label.text()
    assert "bad dataset" in page._error_summary_label.text()
    assert "Traceback" in page._details_text.toPlainText()
    assert page._start_button.isEnabled() is True
    assert page._stop_button.isEnabled() is False
    assert page._model_json_edit.isEnabled() is True


# -- repeated runs ------------------------------------------------------------------


def test_repeated_runs_on_same_page(tmp_path, qtbot) -> None:
    controller = TrainingController(backend=lambda *a, **k: _fake_result())
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    for _ in range(2):
        _start_and_wait(page, controller, qtbot)
        assert page._status_label.text() == "Completed"
        assert page._start_button.isEnabled() is True


def test_repeated_run_thread_lifecycle_stress(tmp_path, qtbot) -> None:
    """Phase 5C stabilization: 매 run마다 새 QThread+QtTrainingWorker를
    만들고 버리는 흐름을 짧은 시간 안에 여러 번 반복해 worker/thread
    deleteLater ordering 문제(관찰된 드문 native abort의 원인 후보)를
    누적 노출시킨다. fake backend가 거의 즉시 반환하므로 thread
    생성-실행-quit-deleteLater 주기가 촘촘하게 몰린다 -- 실제 학습을
    반복하지 않으므로 느리지 않다."""
    controller = TrainingController(backend=lambda *a, **k: _fake_result())
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    for _ in range(8):
        _start_and_wait(page, controller, qtbot)
        assert page._status_label.text() == "Completed"
        assert page._start_button.isEnabled() is True

    # Start 버튼 재활성화(위 loop)는 이전 QThread의 실제 teardown과는
    # 별개의 queued event다 -- 마지막 run의 thread가 실제로 멈추거나
    # 정리됐는지까지 확인해야 이 stress test가 deleteLater ordering을
    # 끝까지 검증한 것이 된다.
    _wait_for_thread_cleanup(page, qtbot)


def _fill_auto_split_inputs(page, tmp_path):
    from PIL import Image
    from image_ai_studio.model_definition.serialization import save_model_spec
    from image_ai_studio.model_definition.specs import FlattenSpec, LinearSpec, ModelSpec

    save_model_spec(ModelSpec(name="auto_gui", input_shape=(3, 8, 8),
                             layers=[FlattenSpec(), LinearSpec(out_features=2)]), tmp_path / "model.json")
    for name in ("cat", "dog"):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        for i in range(8):
            Image.new("RGB", (8, 8), (i * 20, 0, 0)).save(folder / f"{i}.png")
    page._model_json_edit.setText(str(tmp_path / "model.json"))
    page._dataset_root_edit.setText(str(tmp_path / "data"))
    page._output_dir_edit.setText(str(tmp_path / "out"))
    page._dataset_layout_combo.setCurrentIndex(1)
    page._val_fraction_spin.setValue(0.25)
    page._test_fraction_spin.setValue(0.25)
    page._seed_spin.setValue(83)


def test_auto_split_controls_map_through_builder_and_mode_switch(qtbot) -> None:
    page = TrainingPage(controller=TrainingController(backend=lambda *a, **k: _fake_result()))
    qtbot.addWidget(page)
    assert page._build_request().dataset_layout == "prepared"
    assert not page._val_fraction_spin.isEnabled()
    assert not page._test_fraction_spin.isEnabled()
    for _ in range(3):
        page._dataset_layout_combo.setCurrentIndex(1)
        page._val_fraction_spin.setValue(0.3)
        page._test_fraction_spin.setValue(0.15)
        page._seed_spin.setValue(83)
        request = page._build_request()
        assert (request.dataset_layout, request.val_fraction, request.test_fraction, request.seed) == (
            "auto_split", 0.3, 0.15, 83,
        )
        assert page._val_fraction_spin.isEnabled() and page._test_fraction_spin.isEnabled()
        page._dataset_layout_combo.setCurrentIndex(0)
        assert page._build_request().dataset_layout == "prepared"
        assert not page._val_fraction_spin.isEnabled() and not page._test_fraction_spin.isEnabled()


@pytest.mark.parametrize("problem", ["fraction", "missing_root"])
def test_auto_split_validation_failure_then_recovers(tmp_path, qtbot, problem) -> None:
    from image_ai_studio.training.imagefolder_workflow import prepare_training_dataset
    seen = []

    def backend(request, **kwargs):
        prepare_training_dataset(request)
        seen.append(request)
        return _fake_result()

    controller = TrainingController(backend=backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_auto_split_inputs(page, tmp_path)
    if problem == "fraction":
        page._val_fraction_spin.setValue(0.8)
    else:
        page._dataset_root_edit.setText(str(tmp_path / "missing"))
    page._on_start_clicked()
    if problem == "fraction":
        assert page._thread is None and page._worker is None
        assert controller.state == "idle"
    else:
        qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=5000)
        _wait_for_thread_cleanup(page, qtbot)
        assert controller.state == "failed"
        assert page._thread is None and page._worker is None
    assert seen == []
    assert page._status_label.text() == "Failed"
    assert page._error_summary_label.text()
    assert page._dataset_layout_combo.isEnabled() and page._val_fraction_spin.isEnabled()
    assert not (tmp_path / "out").exists()
    page._val_fraction_spin.setValue(0.25)
    page._dataset_root_edit.setText(str(tmp_path / "data"))
    for _ in range(2):
        _start_and_wait(page, controller, qtbot)
        _wait_for_thread_cleanup(page, qtbot)
        assert page._status_label.text() == "Completed"
        assert page._error_summary_label.text() == ""
    assert len(seen) == 2
    assert all((r.dataset_layout, r.seed, r.val_fraction, r.test_fraction) ==
               ("auto_split", 83, 0.25, 0.25) for r in seen)


@pytest.mark.parametrize("outcome", ["success", "failure", "stop", "close"])
def test_auto_split_controls_restore_after_terminal_cleanup(tmp_path, qtbot, outcome) -> None:
    entered = threading.Event()
    release = threading.Event()
    observed = []

    def backend(request, *, progress_callback=None, should_stop=None):
        entered.set()
        assert release.wait(timeout=5)
        observed.append(should_stop())
        if outcome == "failure" and len(observed) == 1:
            raise ValueError("fixture backend failure")
        return _fake_result("user_stopped" if should_stop() else "completed")

    controller = TrainingController(backend=backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_auto_split_inputs(page, tmp_path)
    closes = []
    page.close_requested.connect(lambda: closes.append(True))
    page._on_start_clicked()
    try:
        qtbot.waitUntil(entered.is_set, timeout=5000)
        for widget in (page._dataset_layout_combo, page._val_fraction_spin,
                       page._test_fraction_spin, page._seed_spin, page._start_button):
            assert not widget.isEnabled()
        if outcome == "stop":
            page._on_stop_clicked()
        elif outcome == "close":
            page.request_stop_and_close()
            assert closes == []
    finally:
        release.set()
        qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=5000)
        _wait_for_thread_cleanup(page, qtbot)
    assert observed == [outcome in ("stop", "close")]
    assert closes == ([True] if outcome == "close" else [])
    assert page._dataset_layout_combo.isEnabled()
    assert page._val_fraction_spin.isEnabled() and page._test_fraction_spin.isEnabled()
    assert not page._stop_button.isEnabled()
    assert not controller.is_running
    page._dataset_layout_combo.setCurrentIndex(0)
    assert not page._val_fraction_spin.isEnabled() and not page._test_fraction_spin.isEnabled()
    _start_and_wait(page, controller, qtbot)
    _wait_for_thread_cleanup(page, qtbot)
    assert observed[-1] is False
    assert page._status_label.text() == "Completed"
    assert not page._val_fraction_spin.isEnabled() and not page._test_fraction_spin.isEnabled()
    assert closes == ([True] if outcome == "close" else [])


def test_auto_split_gui_request_reaches_real_workflow_splitter(tmp_path, qtbot, monkeypatch) -> None:
    from image_ai_studio.training import imagefolder_workflow as workflow

    page = TrainingPage()
    qtbot.addWidget(page)
    _fill_auto_split_inputs(page, tmp_path)
    seen = []
    original = workflow.make_imagefolder_auto_split_datasets

    def capture(*args, **kwargs):
        seen.append(kwargs.copy())
        return original(*args, **kwargs)

    class ReachedTraining(Exception):
        pass

    def stop_at_training(*args, **kwargs):
        raise ReachedTraining("real workflow reached training after split")

    monkeypatch.setattr(workflow, "make_imagefolder_auto_split_datasets", capture)
    monkeypatch.setattr(workflow, "run_training", stop_at_training)
    _start_and_wait(page, page._controller, qtbot)
    _wait_for_thread_cleanup(page, qtbot)
    assert "ReachedTraining" in page._error_summary_label.text()
    assert len(seen) == 1  # Only the worker prepares the dataset.
    assert all(entry == dict(root=tmp_path / "data", val_fraction=0.25,
                             test_fraction=0.25, seed=83) for entry in seen)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("action", ["stop", "close", "error"])
def test_async_dataset_preparation_gate_lifecycle(tmp_path, qtbot, monkeypatch, action) -> None:
    from PySide6.QtCore import QTimer
    from image_ai_studio.training import imagefolder_workflow as workflow

    entered, release = threading.Event(), threading.Event()
    main_ident = threading.get_ident()
    calls = []
    original = workflow.prepare_training_dataset

    def gated(request):
        calls.append(threading.get_ident())
        assert calls[-1] != main_ident
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=10), "test gate not released"
            if action == "error":
                raise ValueError("dataset preparation error " + "x" * 6000)
        return original(request)

    monkeypatch.setattr(workflow, "prepare_training_dataset", gated)
    cleanup_running = []

    class ObservedPage(TrainingPage):
        def _on_thread_finished(self):
            cleanup_running.append(self._thread.isRunning())
            super()._on_thread_finished()

    page = ObservedPage()
    qtbot.addWidget(page)
    _fill_auto_split_inputs(page, tmp_path)
    page._epochs_spin.setValue(1)
    page._batch_size_spin.setValue(2)
    page._export_torchscript_check.setChecked(False)
    page._checkpoint_out_edit.setText(str(tmp_path / "checkpoints" / "run.pt"))
    closed = []
    page.close_requested.connect(lambda: closed.append((page._thread, page.is_training_active())))

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled/invalid preparation reached training or publication")

    with monkeypatch.context() as guard:
        guard.setattr(workflow, "build_model", forbidden)
        guard.setattr(workflow, "run_training", forbidden)
        guard.setattr(workflow, "write_manifest", forbidden)
        page._on_start_clicked()
        try:
            qtbot.waitUntil(entered.is_set, timeout=5000)
            assert page.is_training_active()
            assert page._controller.state == "running"
            assert page._status_label.text() == "Running..."
            assert not page._start_button.isEnabled()
            assert not page._dataset_layout_combo.isEnabled()
            assert not page._val_fraction_spin.isEnabled()
            assert not page._test_fraction_spin.isEnabled()
            assert page._stop_button.isEnabled()
            queued = []
            QTimer.singleShot(0, lambda: queued.append(True))
            qtbot.waitUntil(lambda: bool(queued), timeout=1000)
            assert not release.is_set()  # Event processing did not unblock the worker.
            thread = page._thread
            page._on_start_clicked()  # Reentrant Start must not replace the live worker.
            assert page._thread is thread and len(calls) == 1
            if action == "stop":
                page._on_stop_clicked()
            elif action == "close":
                page.request_stop_and_close()
                page.request_stop_and_close()
                assert closed == [] and thread.isRunning()
            if action != "error":
                assert page._controller.state == "stopping"
                assert page._controller._stop_event.is_set()
        finally:
            release.set()
            qtbot.waitUntil(lambda: page._thread is None, timeout=5000)
        assert len(calls) == 1
        assert page._worker is None and not page.is_training_active()
        assert cleanup_running == [False]
        assert page._start_button.isEnabled() and page._val_fraction_spin.isEnabled()
        assert not (tmp_path / "out").exists()
        assert not (tmp_path / "checkpoints").exists()
        if action == "error":
            assert page._status_label.text() == "Failed"
            assert "dataset preparation error" in page._error_summary_label.text()
            assert len(page._error_summary_label.text()) <= 500
            assert len(page._details_text.toPlainText()) <= 4000
        else:
            assert page._status_label.text() == "Training stopped by user"
            assert page._controller.state == "finished"
        assert closed == ([(None, False)] if action == "close" else [])
    # Same page/controller: a fresh token, one new scan, real CPU training/publication.
    _start_and_wait(page, page._controller, qtbot)
    _wait_for_thread_cleanup(page, qtbot)
    assert len(calls) == 2
    assert cleanup_running == [False, False]
    assert page._status_label.text() == "Completed"
    assert page._error_summary_label.text() == ""
    assert not page._controller._stop_event.is_set()
    assert (tmp_path / "out" / "artifact_manifest.json").exists()
    assert (tmp_path / "checkpoints" / "run.pt").exists()
    assert closed == ([(None, False)] if action == "close" else [])


def test_stop_before_worker_begin_preserves_reserved_token(tmp_path, qtbot, monkeypatch) -> None:
    from image_ai_studio.training import imagefolder_workflow as workflow

    entered, release = threading.Event(), threading.Event()

    class GatedController(TrainingController):
        def begin_run(self):
            entered.set()
            assert release.wait(timeout=10)
            super().begin_run()

    def forbidden(*args, **kwargs):
        raise AssertionError("stopped startup must not prepare or train")

    monkeypatch.setattr(workflow, "prepare_training_dataset", forbidden)
    controller = GatedController()
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_auto_split_inputs(page, tmp_path)
    page._on_start_clicked()
    try:
        qtbot.waitUntil(entered.is_set, timeout=5000)
        token = controller._stop_event
        page._on_stop_clicked()
        assert token.is_set()
    finally:
        release.set()
        qtbot.waitUntil(lambda: page._thread is None, timeout=5000)
    assert controller._stop_event is token and token.is_set()
    assert page._status_label.text() == "Training stopped by user"
    assert not (tmp_path / "out").exists()


# -- worker QObject destruction (GUI worker lifecycle stabilization) ------------


def _record_worker_destruction(worker) -> list[int]:
    """`destroyed`를 plain 함수에 연결하면 C++ worker를 실제로 삭제하는
    thread에서 직접 실행되므로, 그 thread id를 기록한다. 관측용 연결은
    이것 하나뿐이고 worker 참조를 붙잡지 않는다."""
    deleted_in: list[int] = []
    worker.destroyed.connect(lambda *_: deleted_in.append(threading.get_ident()))
    return deleted_in


@pytest.mark.parametrize("outcome", ["success", "failure", "stop"])
def test_worker_qobject_destroyed_on_gui_thread_after_terminal_outcome(outcome, tmp_path, qtbot) -> None:
    started, release = threading.Event(), threading.Event()

    def backend(request, *, progress_callback=None, should_stop=None):
        started.set()
        assert release.wait(timeout=5)
        if outcome == "failure":
            raise ValueError("bad dataset")
        return _fake_result(stop_reason="user_stopped" if should_stop() else "completed")

    controller = TrainingController(backend=backend)
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    page._on_start_clicked()
    worker = page._worker  # 테스트가 Python 참조를 계속 쥔다
    deleted_in = _record_worker_destruction(worker)
    assert started.wait(timeout=5)
    if outcome == "stop":
        page._on_stop_clicked()
    release.set()

    # 페이지가 참조를 놓는 것과 별개로 C++ QObject가 실제로 파괴되어야 하며,
    # 삭제는 worker thread가 아니라 GUI thread에서 일어나야 한다.
    qtbot.waitUntil(lambda: deleted_in != [], timeout=5000)
    assert deleted_in == [threading.get_ident()]
    assert not shiboken6.isValid(worker)
    assert page._worker is None and page._thread is None
    expected = {"success": "Completed", "failure": "Failed", "stop": "Training stopped by user"}
    assert page._status_label.text() == expected[outcome]
    assert page._start_button.isEnabled() is True


def test_repeated_runs_destroy_every_worker_on_gui_thread(tmp_path, qtbot) -> None:
    controller = TrainingController(backend=lambda *a, **k: _fake_result())
    page = TrainingPage(controller=controller)
    qtbot.addWidget(page)
    _fill_minimum_valid_fields(page, tmp_path)

    records = []
    for _ in range(5):
        page._on_start_clicked()
        records.append(_record_worker_destruction(page._worker))
        qtbot.waitUntil(lambda: page._start_button.isEnabled(), timeout=5000)
        assert page._status_label.text() == "Completed"

    qtbot.waitUntil(lambda: all(records), timeout=5000)
    assert records == [[threading.get_ident()]] * 5
    assert page._worker is None and page._thread is None

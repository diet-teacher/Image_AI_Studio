"""training/imagefolder_workflow.py 테스트 (Phase 4H).

`tmp_path` + PIL fixture(기존 test_imagefolder_resume.py 패턴 재사용)로
완전히 오프라인 검증한다. C++ runner는 이 모듈이 아예 import하지 않으므로
monkeypatch가 필요 없다.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from image_ai_studio.model_definition.builder import build_model
from image_ai_studio.model_definition.serialization import load_model_spec, save_model_spec
from image_ai_studio.model_definition.specs import (
    BatchNorm2dSpec,
    Conv2dSpec,
    DropoutSpec,
    FlattenSpec,
    LinearSpec,
    ModelSpec,
    ReLUSpec,
)
from image_ai_studio.parity.compare_outputs import CPU_FP32_ATOL, CPU_FP32_RTOL, compare_outputs
from image_ai_studio.training.artifact_manifest import (
    ARTIFACT_MANIFEST_FILENAME,
    verify_manifest,
)
from image_ai_studio.training.checkpoint import load_state_dict, load_training_checkpoint
from image_ai_studio.training.config import TrainingConfig
from image_ai_studio.training.imagefolder_resume import (
    load_imagefolder_resume_metadata,
    metadata_path_for_checkpoint,
)
from image_ai_studio.training.imagefolder_workflow import (
    ImageFolderWorkflowRequest,
    ImageFolderWorkflowResult,
    _MODEL_DEFINITION_FILENAME,
    _capture_cuda_rng_state,
    _cuda_deterministic_context,
    _is_cuda_device,
    _is_in_place_resume,
    _normalized_path,
    _restore_cuda_rng_state,
    _validate_checkpoint_every,
    _validate_checkpoint_output_paths,
    _validate_device,
    _validate_precision_device_compatibility,
    run_imagefolder_training_workflow,
)
from image_ai_studio.training import artifact_io, imagefolder_workflow
from image_ai_studio.training.loop import TrainingHistory, evaluate_classification_metrics, run_training
from image_ai_studio.training.torchvision_dataset import load_class_mapping, make_imagefolder_datasets

INPUT_SHAPE = (3, 8, 8)
SEED = 20260803


def _make_split(root: Path, split: str, count_per_class: int = 4) -> None:
    for class_name, base_color in (("cat", (250, 250, 250)), ("dog", (5, 5, 5))):
        class_dir = root / split / class_name
        class_dir.mkdir(parents=True)
        for i in range(count_per_class):
            Image.new("RGB", (20, 20), color=base_color).save(class_dir / f"{i}.png")


def _make_standard_dataset(root: Path, count_per_class: int = 4) -> None:
    for split in ("train", "val", "test"):
        _make_split(root, split, count_per_class)


def _spec(name: str = "imagefolder_workflow_test_model") -> ModelSpec:
    return ModelSpec(
        name=name,
        input_shape=INPUT_SHAPE,
        layers=[
            FlattenSpec(),
            LinearSpec(out_features=16),
            ReLUSpec(),
            DropoutSpec(p=0.3),
            LinearSpec(out_features=2),
        ],
    )


def _write_model_json(tmp_path: Path, spec: ModelSpec) -> Path:
    path = tmp_path / "model.json"
    save_model_spec(spec, path)
    return path


def _make_loaders(root: Path, batch_size: int, seed: int):
    splits = make_imagefolder_datasets(INPUT_SHAPE, root)
    generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        splits.train, batch_size=batch_size, shuffle=True, generator=generator, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(splits.val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# -- fresh training ---------------------------------------------------------


def test_fresh_training_creates_expected_artifacts_and_result(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=2, batch_size=4, learning_rate=1e-2),
        output_dir=output_dir,
        seed=SEED,
    )
    result = run_imagefolder_training_workflow(request)

    assert result.best_model_state_dict_path == output_dir / "best_model_state_dict.pt"
    assert result.training_history_path == output_dir / "training_history.json"
    assert result.class_mapping_path == output_dir / "class_mapping.json"
    assert result.test_result_path == output_dir / "test_result.json"
    assert result.torchscript_model_path == output_dir / "model.ts"
    assert result.torchscript_metadata_path == output_dir / "model_metadata.json"
    assert result.checkpoint_path is None
    assert result.checkpoint_metadata_path is None

    for path in (
        result.best_model_state_dict_path,
        result.training_history_path,
        result.class_mapping_path,
        result.test_result_path,
        result.torchscript_model_path,
        result.torchscript_metadata_path,
    ):
        assert path.exists()

    assert len(result.history.train_losses) == 2
    assert isinstance(result.test_loss, float)
    assert isinstance(result.test_accuracy, float)
    # Phase 4V: 정상 완료 시 ImageFolderWorkflowResult.stop_reason forwarding.
    assert result.stop_reason == "completed"


def test_phase_4v_observability_fields_do_not_leak_into_artifact_schema(tmp_path: Path) -> None:
    """docs/phase4v_progress_runtime_observability_design.md §15 artifact
    schema regression: Phase 4V가 추가한 두 관찰값
    (epoch_duration_seconds/stop_reason)은 TrainingProgress/TrainingResult
    에만 존재하는 순수 runtime 값이고, TrainingHistory에는 추가되지
    않았다 -- training_history.json과 checkpoint payload의 "history"
    서브딕트 양쪽 다 기존 key 집합 그대로여야 하고, checkpoint payload에
    새 top-level key("stop_reason"/"epoch_duration_seconds")가 생기지도
    않아야 한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )

    history_json = json.loads((tmp_path / "out" / "training_history.json").read_text())
    expected_history_keys = {
        "train_losses", "val_losses", "val_accuracies",
        "best_epoch", "best_val_loss", "stopped_early", "stopped_by_user",
    }
    assert set(history_json.keys()) == expected_history_keys

    payload = load_training_checkpoint(checkpoint_path)
    assert "stop_reason" not in payload
    assert "epoch_duration_seconds" not in payload
    assert set(payload["history"].keys()) == expected_history_keys


def test_output_dir_reuse_overwrites_fixed_filenames(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"

    def _run(epochs: int):
        request = ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=epochs, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            seed=SEED,
        )
        return run_imagefolder_training_workflow(request)

    result_first = _run(epochs=1)
    result_second = _run(epochs=3)

    # 같은 output_dir, 같은 고정 파일명 -- 두 번째 실행 내용으로 덮어써진다.
    assert result_first.training_history_path == result_second.training_history_path
    history_on_disk = json.loads(result_second.training_history_path.read_text())
    assert len(history_on_disk["train_losses"]) == 3


# -- checkpoint: current model, not best model -------------------------------


def test_checkpoint_stores_current_model_not_best_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """checkpoint의 model_state_dict가 (a) 동일 설정의 순수 run_training()
    호출이 만든 마지막 epoch model과 정확히 일치하고, (b) best epoch가
    마지막 epoch가 아닌 경우 best_state_dict와는 달라야 한다는 것을
    실제 테스트로 고정한다. ImageFolderWorkflowResult는 경로/지표만
    반환하므로(설계 유지), 별도의 기준(run_training() 직접 호출) 실행과
    비교하는 방식으로 검증한다."""
    _make_standard_dataset(tmp_path)
    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config = TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2)

    # val_loss가 epoch 2에서 최소가 되고 epoch 3에서 다시 나빠지도록
    # 강제해, best_epoch(2) != 마지막 epoch(3)인 상황을 만든다.
    val_sequence_for_reference = iter([(1.0, 1.0), (0.5, 1.0), (0.8, 1.0)])
    val_sequence_for_workflow = iter([(1.0, 1.0), (0.5, 1.0), (0.8, 1.0)])

    # (a) 기준: run_training()을 직접 호출한 마지막 epoch model.
    monkeypatch.setattr(
        "image_ai_studio.training.loop.evaluate",
        lambda model, loader, device="cpu", non_blocking=False: next(val_sequence_for_reference),
    )
    # 워크플로우의 fresh 경로는 set_seed()를 한 번만 호출한다(모델 생성 직전,
    # run_training() 직전에 다시 하지 않음) -- 기준 실행도 정확히 같은
    # 순서를 따라야 RNG 소비 지점이 일치한다.
    torch.manual_seed(SEED)
    reference_model = build_model(spec)
    train_loader, val_loader = _make_loaders(tmp_path, batch_size=4, seed=SEED)
    reference_result = run_training(reference_model, train_loader, val_loader, config)
    assert reference_result.history.best_epoch == 2  # 기대한 시나리오가 실제로 만들어졌는지 확인
    reference_state = {name: tensor.clone() for name, tensor in reference_model.state_dict().items()}

    # (b) workflow: 같은 seed/설정, checkpoint_out 지정.
    monkeypatch.setattr(
        "image_ai_studio.training.loop.evaluate",
        lambda model, loader, device="cpu", non_blocking=False: next(val_sequence_for_workflow),
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=config,
        output_dir=tmp_path / "out",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    result = run_imagefolder_training_workflow(request)
    assert result.history.best_epoch == 2

    payload = load_training_checkpoint(checkpoint_path)
    for name, expected_tensor in reference_state.items():
        assert torch.equal(payload["model_state_dict"][name], expected_tensor), name

    differs = any(
        not torch.equal(payload["model_state_dict"][name], payload["best_state_dict"][name])
        for name in payload["model_state_dict"]
    )
    assert differs, "best epoch(2)와 마지막 epoch(3)가 다른데 model/best state_dict가 동일함"


# -- best model 평가 / test_result.json --------------------------------------


def test_best_model_evaluation_and_test_result_json(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )
    result = run_imagefolder_training_workflow(request)

    best_model = build_model(_spec()).eval()
    load_state_dict(best_model, result.best_model_state_dict_path)
    from image_ai_studio.training.loop import evaluate
    from image_ai_studio.training.torchvision_dataset import make_imagefolder_datasets as _make

    splits = _make(INPUT_SHAPE, tmp_path)
    test_loader = torch.utils.data.DataLoader(splits.test, batch_size=4, shuffle=False)
    expected_loss, expected_accuracy = evaluate(best_model, test_loader, device="cpu")

    assert result.test_loss == pytest.approx(expected_loss)
    assert result.test_accuracy == pytest.approx(expected_accuracy)

    on_disk = json.loads(result.test_result_path.read_text())
    assert on_disk["test_loss"] == result.test_loss
    assert on_disk["test_accuracy"] == result.test_accuracy


# -- classification metrics / test_result.json 확장 (Phase 4O) ---------------


def test_production_result_has_classification_metrics(tmp_path: Path) -> None:
    """run_imagefolder_training_workflow()가 정상 완료한 production 결과는
    test_metrics가 항상 실제 ClassificationMetrics다(None이 아니다) --
    dataclass의 default=None은 constructor 하위호환 전용이라는 계약을
    실제 production 경로로 확인한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )
    result = run_imagefolder_training_workflow(request)

    assert result.test_metrics is not None
    num_classes = 2  # _spec()의 마지막 LinearSpec(out_features=2), cat/dog
    assert len(result.test_metrics.confusion_matrix) == num_classes
    assert all(len(row) == num_classes for row in result.test_metrics.confusion_matrix)
    assert len(result.test_metrics.per_class_recall) == num_classes
    assert isinstance(result.test_metrics.macro_precision, float)
    assert isinstance(result.test_metrics.macro_recall, float)
    assert isinstance(result.test_metrics.macro_f1, float)

    # test_result.json도 기존 top-level key(test_loss/test_accuracy)는 유지한
    # 채 nested classification_metrics를 추가로 담아야 한다(additive).
    on_disk = json.loads(result.test_result_path.read_text())
    assert on_disk["test_loss"] == result.test_loss
    assert on_disk["test_accuracy"] == result.test_accuracy
    assert on_disk["classification_metrics"]["confusion_matrix"] == result.test_metrics.confusion_matrix
    assert on_disk["classification_metrics"]["per_class_recall"] == pytest.approx(
        result.test_metrics.per_class_recall
    )
    assert on_disk["classification_metrics"]["macro_precision"] == pytest.approx(
        result.test_metrics.macro_precision
    )
    assert on_disk["classification_metrics"]["macro_recall"] == pytest.approx(result.test_metrics.macro_recall)
    assert on_disk["classification_metrics"]["macro_f1"] == pytest.approx(result.test_metrics.macro_f1)

    # confusion matrix는 JSON에서도 정수로 남아야 한다(부동소수로 뭉개지지 않음).
    for row in on_disk["classification_metrics"]["confusion_matrix"]:
        for value in row:
            assert isinstance(value, int)


def test_classification_metrics_class_index_order_matches_class_mapping(tmp_path: Path) -> None:
    """confusion_matrix/per_class_recall의 class index 순서가 실제로
    class_mapping.json의 classes 순서와 일치하는지를, class별 test sample
    개수를 서로 다르게 만들어 관찰 가능한 방식으로 검증한다(shape만 보고
    order가 맞다고 주장하지 않는다). test split의 class별 sample 수를
    cat=6, dog=2로 비대칭으로 만들면, confusion matrix의 row별 합(=해당
    true class의 test sample 수)이 어느 class_mapping index가 cat/dog인지를
    직접 드러낸다."""
    for split, count_per_class in (("train", 4), ("val", 4)):
        _make_split(tmp_path, split, count_per_class)
    # test split만 cat/dog 개수를 다르게 만든다.
    cat_dir = tmp_path / "test" / "cat"
    dog_dir = tmp_path / "test" / "dog"
    cat_dir.mkdir(parents=True)
    dog_dir.mkdir(parents=True)
    for i in range(6):
        Image.new("RGB", (20, 20), color=(250, 250, 250)).save(cat_dir / f"{i}.png")
    for i in range(2):
        Image.new("RGB", (20, 20), color=(5, 5, 5)).save(dog_dir / f"{i}.png")

    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )
    result = run_imagefolder_training_workflow(request)

    class_mapping = json.loads(result.class_mapping_path.read_text())
    assert class_mapping["classes"] == ["cat", "dog"]  # ImageFolder는 알파벳순 정렬
    cat_idx = class_mapping["class_to_idx"]["cat"]
    dog_idx = class_mapping["class_to_idx"]["dog"]

    cm = result.test_metrics.confusion_matrix
    cat_row_support = sum(cm[cat_idx])
    dog_row_support = sum(cm[dog_idx])

    assert cat_row_support == 6
    assert dog_row_support == 2


def test_imagefolder_workflow_result_constructor_backward_compatible() -> None:
    """test_metrics 없이 ImageFolderWorkflowResult(...)를 직접 생성하던
    기존 코드(테스트의 manual/fake constructor 호출)가 이번 Phase 이후에도
    그대로 성공하고, 그 경우 test_metrics는 backward-compat 전용 기본값
    None이어야 한다."""
    result = ImageFolderWorkflowResult(
        history=TrainingHistory(),
        test_loss=0.5,
        test_accuracy=0.9,
        best_model_state_dict_path=Path("best.pt"),
        training_history_path=Path("history.json"),
        class_mapping_path=Path("class_mapping.json"),
        test_result_path=Path("test_result.json"),
        checkpoint_path=None,
        checkpoint_metadata_path=None,
        torchscript_model_path=None,
        torchscript_metadata_path=None,
    )
    assert result.test_metrics is None


# -- resume exactness ---------------------------------------------------------


def test_resume_matches_continuous_run_exactly(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config_kwargs = dict(
        batch_size=4,
        learning_rate=1e-2,
        optimizer="sgd",
        momentum=0.9,
        lr_scheduler="plateau",
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=1,
    )

    result_a = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=4, **config_kwargs),
            output_dir=tmp_path / "a",
            export_torchscript=False,
            seed=SEED,
        )
    )

    checkpoint_path = tmp_path / "checkpoint.pt"
    result_b1 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b1",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )
    result_b2 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b2",
            resume_from=checkpoint_path,
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )

    assert len(result_b2.history.train_losses) == 4  # 2(b1) + 2(b2) = 연속 4와 동일 길이
    assert result_b2.history.train_losses == result_a.history.train_losses
    assert result_b2.history.val_losses == result_a.history.val_losses
    assert result_b2.history.val_accuracies == result_a.history.val_accuracies
    assert result_b2.history.best_epoch == result_a.history.best_epoch
    assert result_b2.history.best_val_loss == result_a.history.best_val_loss
    assert result_b2.test_loss == result_a.test_loss
    assert result_b2.test_accuracy == result_a.test_accuracy

    model_a = build_model(spec)
    load_state_dict(model_a, result_a.best_model_state_dict_path)
    model_b2 = build_model(spec)
    load_state_dict(model_b2, result_b2.best_model_state_dict_path)
    for name, tensor in model_a.state_dict().items():
        assert torch.equal(tensor, model_b2.state_dict()[name])

    del result_b1  # 배선 확인용으로만 필요, 값 자체는 비교 대상 아님


def test_resume_succeeds_from_checkpoint_file_missing_weight_decay(tmp_path: Path) -> None:
    """Phase 4L hotfix 회귀: Phase 4L 이전 형식(checkpoint 파일의
    training_config에 weight_decay 키가 없음)을 실제 checkpoint 파일에서
    흉내내, production resume 경로 전체
    (run_imagefolder_training_workflow -> _prepare_resume() ->
    load_training_checkpoint() -> require_compatible_resume_config())를
    통해 정상적으로 resume되는지 확인한다. 이 회귀는 가짜 dict가 아니라
    실제 저장된 checkpoint 파일을 수정해야만 재현됐다(load_training_checkpoint()
    가 require_compatible_resume_config()보다 먼저 실행되기 때문)."""
    _make_standard_dataset(tmp_path)
    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)
    checkpoint_path = tmp_path / "checkpoint.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2, weight_decay=0.0),
            output_dir=tmp_path / "a",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )

    payload = torch.load(checkpoint_path, weights_only=True)
    del payload["training_config"]["weight_decay"]
    torch.save(payload, checkpoint_path)

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2, weight_decay=0.0),
            output_dir=tmp_path / "b",
            resume_from=checkpoint_path,
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )

    assert len(result.history.train_losses) == 2  # 1(fresh) + 1(resume)


def test_resume_rejects_dataset_mismatch(tmp_path: Path) -> None:
    saved_root = tmp_path / "saved"
    current_root = tmp_path / "current"
    _make_standard_dataset(saved_root)
    _make_standard_dataset(current_root)
    (current_root / "train" / "cat" / "0.png").rename(current_root / "train" / "cat" / "renamed.png")

    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config = TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2)
    checkpoint_path = tmp_path / "checkpoint.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=saved_root,
            training_config=config,
            output_dir=tmp_path / "o1",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
        )
    )

    with pytest.raises(ValueError):
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path,
                dataset_root=current_root,
                training_config=config,
                output_dir=tmp_path / "o2",
                resume_from=checkpoint_path,
                export_torchscript=False,
                seed=SEED,
            )
        )


# -- TorchScript export -------------------------------------------------------


def test_export_torchscript_false_produces_no_torchscript_files(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    assert result.torchscript_model_path is None
    assert result.torchscript_metadata_path is None
    assert not (output_dir / "model.ts").exists()
    assert not (output_dir / "model_metadata.json").exists()


def test_torchscript_export_output_matches_best_model(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            export_torchscript=True,
            seed=SEED,
        )
    )

    best_model = build_model(spec).eval()
    load_state_dict(best_model, result.best_model_state_dict_path)

    torch.manual_seed(SEED)
    example_input = torch.randn(1, *INPUT_SHAPE)

    traced = torch.jit.load(str(result.torchscript_model_path)).eval()
    with torch.inference_mode():
        reference_output = best_model(example_input)
        traced_output = traced(example_input)

    parity = compare_outputs(reference_output, traced_output, rtol=CPU_FP32_RTOL, atol=CPU_FP32_ATOL)
    assert parity.allclose, parity.to_dict()


def test_disabling_export_removes_stale_torchscript_artifacts_but_keeps_other_files(
    tmp_path: Path,
) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    user_file = output_dir / "user_notes.txt"
    user_file.write_text("keep me")

    result_first = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=True,
            seed=SEED,
        )
    )
    assert result_first.torchscript_model_path.exists()
    assert result_first.torchscript_metadata_path.exists()

    result_second = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    assert result_second.torchscript_model_path is None
    assert result_second.torchscript_metadata_path is None
    assert not (output_dir / "model.ts").exists()
    assert not (output_dir / "model_metadata.json").exists()
    assert user_file.exists()
    assert user_file.read_text() == "keep me"


# -- Phase 4I: progress_callback / should_stop forwarding --------------------


def test_workflow_forwards_progress_callback_to_run_training(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )

    progresses: list = []
    result = run_imagefolder_training_workflow(request, progress_callback=progresses.append)

    assert len(progresses) == 3 == len(result.history.train_losses)
    assert [p.global_epoch for p in progresses] == [1, 2, 3]


def test_workflow_forwards_label_smoothing_to_criterion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 4N: TrainingConfig.label_smoothing이 production 경로
    (ImageFolderWorkflowRequest -> run_imagefolder_training_workflow() ->
    run_training() -> _build_criterion())를 통해 실제로 전달되는지 확인한다.
    새 E2E 스크립트 대신 기존 통합 테스트 파일의 monkeypatch/spy 패턴을
    그대로 재사용한다(이미지 데이터셋 학습 자체를 새로 검증할 필요는 없음
    -- 그건 다른 기존 테스트가 담당)."""
    calls: list[float] = []
    from image_ai_studio.training.loop import _build_criterion as real_build_criterion

    def spy_build_criterion(config: TrainingConfig, device: str = "cpu"):
        calls.append(config.label_smoothing)
        return real_build_criterion(config, device=device)

    monkeypatch.setattr("image_ai_studio.training.loop._build_criterion", spy_build_criterion)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2, label_smoothing=0.3),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )

    run_imagefolder_training_workflow(request)

    assert calls == [0.3]


def test_workflow_trains_successfully_with_matching_class_weights_length(tmp_path: Path) -> None:
    """dataset class 수(cat/dog=2)와 class_weights 길이가 일치하면 정상
    학습된다(Phase 4P)."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(
            epochs=1, batch_size=4, learning_rate=1e-2, class_weights=(1.0, 2.0)
        ),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )

    result = run_imagefolder_training_workflow(request)

    assert len(result.history.train_losses) == 1


def test_workflow_rejects_class_weights_length_mismatch_before_training_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dataset은 class 2개(cat/dog)인데 class_weights가 1개뿐이면, 실제
    학습(run_training)이 시작되기 전에 명확한 에러로 거부돼야 한다.
    run_training()을 monkeypatch해 절대 호출되지 않음을 직접 증명한다 --
    "에러가 난다"는 것만으로는 그 에러가 학습을 실제로 시작한 뒤(예: 첫
    optimizer step 도중 PyTorch RuntimeError)에 난 것인지, 시작 전
    조기 검증에서 난 것인지 구분되지 않는다."""
    called = {"value": False}

    def fail_if_called(*args, **kwargs):
        called["value"] = True
        raise AssertionError("run_training() must not be called when class_weights length mismatches")

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.run_training", fail_if_called)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(
            epochs=1, batch_size=4, learning_rate=1e-2, class_weights=(1.0,)
        ),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )

    with pytest.raises(ValueError, match="class_weights"):
        run_imagefolder_training_workflow(request)

    assert called["value"] is False


def test_workflow_forwards_should_stop_and_stops_training_early(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=5, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
    )

    stop_flag = {"value": False}

    def callback(progress) -> None:
        if progress.run_epoch == 2:
            stop_flag["value"] = True

    result = run_imagefolder_training_workflow(
        request, progress_callback=callback, should_stop=lambda: stop_flag["value"]
    )

    assert len(result.history.train_losses) == 2
    assert result.history.stopped_by_user is True


def test_workflow_user_stopped_run_produces_full_artifact_set(tmp_path: Path) -> None:
    """stopped_by_user=True로 끝난 학습도 정상 완료와 동일한 아티팩트
    파이프라인을 전부 거쳐야 한다 -- 별도 분기 없음
    (docs/phase4i_training_progress_and_stop_design.md §10)."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"
    checkpoint_path = tmp_path / "checkpoint.pt"
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=5, batch_size=4, learning_rate=1e-2),
        output_dir=output_dir,
        checkpoint_out=checkpoint_path,
        export_torchscript=True,
        seed=SEED,
    )

    result = run_imagefolder_training_workflow(request, should_stop=lambda: True)

    assert len(result.history.train_losses) == 1
    assert result.history.stopped_by_user is True
    # Phase 4V: ImageFolderWorkflowResult.stop_reason이 run_training()의
    # authoritative 판정을 그대로 forwarding하는지 확인한다.
    assert result.stop_reason == "user_stopped"
    for path in (
        result.best_model_state_dict_path,
        result.training_history_path,
        result.class_mapping_path,
        result.test_result_path,
        result.checkpoint_path,
        result.checkpoint_metadata_path,
        result.torchscript_model_path,
        result.torchscript_metadata_path,
    ):
        assert path is not None
        assert path.exists()

    payload = load_training_checkpoint(checkpoint_path)
    assert payload["history"]["stopped_by_user"] is True


def test_workflow_user_stopped_checkpoint_is_resumable(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    first_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=5, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out1",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    first = run_imagefolder_training_workflow(first_request, should_stop=lambda: True)
    assert len(first.history.train_losses) == 1
    assert first.history.stopped_by_user is True

    second_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=2, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out2",
        resume_from=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    second = run_imagefolder_training_workflow(second_request)

    assert len(second.history.train_losses) == 3
    assert second.history.stopped_by_user is False


# -- Phase 4J: checkpoint_every validation -------------------------------------


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_validate_checkpoint_every_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError):
        _validate_checkpoint_every(value)


def test_validate_checkpoint_every_accepts_none_and_positive_int() -> None:
    _validate_checkpoint_every(None)
    _validate_checkpoint_every(1)
    _validate_checkpoint_every(5)


def test_workflow_checkpoint_every_without_checkpoint_out_raises(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=2, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
        checkpoint_every=1,
    )
    with pytest.raises(ValueError, match="checkpoint_every"):
        run_imagefolder_training_workflow(request)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_workflow_checkpoint_every_invalid_value_raises(tmp_path: Path, value: object) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=2, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=tmp_path / "checkpoint.pt",
        export_torchscript=False,
        seed=SEED,
        checkpoint_every=value,
    )
    with pytest.raises(ValueError):
        run_imagefolder_training_workflow(request)


# -- Phase 4J: checkpoint_every cadence (global epoch 기준) --------------------


def _spy_save_training_checkpoint(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """save_training_checkpoint 호출마다 그 시점의 global epoch(=
    training_result.history의 길이)을 기록하는 spy를 설치한다."""
    import image_ai_studio.training.imagefolder_workflow as workflow_module

    recorded: list[int] = []
    original = workflow_module.save_training_checkpoint

    def spy(*args, **kwargs):
        training_result = kwargs["training_result"]
        recorded.append(len(training_result.history.train_losses))
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow_module, "save_training_checkpoint", spy)
    return recorded


def test_workflow_checkpoint_every_none_saves_only_once_at_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    recorded = _spy_save_training_checkpoint(monkeypatch)

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=tmp_path / "checkpoint.pt",
        export_torchscript=False,
        seed=SEED,
    )
    run_imagefolder_training_workflow(request)

    assert recorded == [3]


def test_workflow_checkpoint_every_fresh_records_scheduled_and_final_global_epochs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fresh 5 epoch, checkpoint_every=2 -> scheduled 저장이 global epoch
    2, 4에서, 최종 저장이 5에서 발생해야 한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    recorded = _spy_save_training_checkpoint(monkeypatch)

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=5, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=tmp_path / "checkpoint.pt",
        export_torchscript=False,
        seed=SEED,
        checkpoint_every=2,
    )
    run_imagefolder_training_workflow(request)

    assert recorded == [2, 4, 5]


def test_workflow_checkpoint_every_in_place_resume_uses_global_epoch_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """기존 global epoch 7에서 checkpoint_every=5로 3 epoch를 추가하면,
    scheduled 저장과 최종 저장이 둘 다 global epoch 10에서 발생해야
    한다(cadence가 hook 호출 횟수가 아니라 global epoch 기준임을
    증명) -- 총 2번 호출."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    seed_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=7, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "seed_out",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    seeded = run_imagefolder_training_workflow(seed_request)
    assert len(seeded.history.train_losses) == 7

    recorded = _spy_save_training_checkpoint(monkeypatch)
    resume_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "resume_out",
        resume_from=checkpoint_path,
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
        checkpoint_every=5,
    )
    result = run_imagefolder_training_workflow(resume_request)

    assert len(result.history.train_losses) == 10
    assert recorded == [10, 10]


# -- Phase 4J: 출력 경로 재사용 정책 --------------------------------------------


def test_fresh_training_rejects_existing_checkpoint_out(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    first_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "o1",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    run_imagefolder_training_workflow(first_request)
    original_bytes = checkpoint_path.read_bytes()

    second_request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "o2",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    with pytest.raises(ValueError, match="already exists"):
        run_imagefolder_training_workflow(second_request)

    assert checkpoint_path.read_bytes() == original_bytes


def test_fresh_training_rejects_existing_metadata_sidecar_only(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"
    sidecar_path = metadata_path_for_checkpoint(checkpoint_path)
    sidecar_path.write_text('{"stale": true}', encoding="utf-8")
    original_bytes = sidecar_path.read_bytes()

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    with pytest.raises(ValueError, match="already exists"):
        run_imagefolder_training_workflow(request)

    assert sidecar_path.read_bytes() == original_bytes
    assert not checkpoint_path.exists()


def test_fresh_training_completely_new_path_saves_metadata_before_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"
    sidecar_path = metadata_path_for_checkpoint(checkpoint_path)

    import image_ai_studio.training.imagefolder_workflow as workflow_module

    original_save_checkpoint = workflow_module.save_training_checkpoint
    metadata_existed_before_checkpoint_save = {"value": None}

    def spy_save_checkpoint(*args, **kwargs):
        metadata_existed_before_checkpoint_save["value"] = sidecar_path.exists()
        return original_save_checkpoint(*args, **kwargs)

    monkeypatch.setattr(workflow_module, "save_training_checkpoint", spy_save_checkpoint)

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    run_imagefolder_training_workflow(request)

    assert metadata_existed_before_checkpoint_save["value"] is True
    assert checkpoint_path.exists()
    assert sidecar_path.exists()


def test_resume_to_different_output_rejects_existing_checkpoint_at_output(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    resume_source = tmp_path / "source.pt"
    other_output = tmp_path / "other.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o1", checkpoint_out=resume_source,
            export_torchscript=False, seed=SEED,
        )
    )
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o2", checkpoint_out=other_output,
            export_torchscript=False, seed=SEED,
        )
    )
    resume_source_bytes_before = resume_source.read_bytes()

    with pytest.raises(ValueError, match="already exists"):
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path, dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=tmp_path / "o3", resume_from=resume_source, checkpoint_out=other_output,
                export_torchscript=False, seed=SEED,
            )
        )

    assert resume_source.read_bytes() == resume_source_bytes_before


def test_resume_to_different_output_rejects_existing_metadata_sidecar_only(tmp_path: Path) -> None:
    """`resume_from != checkpoint_out`이고 출력 경로에 checkpoint(.pt)는
    없지만 metadata sidecar만 남아 있는 경우도 §6-5 정책에 따라
    학습을 시작하기 전에 거부돼야 한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    resume_source = tmp_path / "source.pt"
    other_output = tmp_path / "other.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o1", checkpoint_out=resume_source,
            export_torchscript=False, seed=SEED,
        )
    )
    resume_source_bytes_before = resume_source.read_bytes()
    resume_source_metadata_bytes_before = metadata_path_for_checkpoint(resume_source).read_bytes()

    other_sidecar = metadata_path_for_checkpoint(other_output)
    other_sidecar.write_text('{"stale": true}', encoding="utf-8")
    other_sidecar_bytes_before = other_sidecar.read_bytes()
    assert not other_output.exists()

    with pytest.raises(ValueError, match="already exists"):
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path, dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=tmp_path / "o2", resume_from=resume_source, checkpoint_out=other_output,
                export_torchscript=False, seed=SEED,
            )
        )

    # 학습이 시작되기도 전에 거부되므로 output checkpoint는 생성되지 않고,
    # source(resume_from)/other 경로의 sidecar 둘 다 전혀 바뀌지 않는다.
    assert not other_output.exists()
    assert other_sidecar.read_bytes() == other_sidecar_bytes_before
    assert resume_source.read_bytes() == resume_source_bytes_before
    assert metadata_path_for_checkpoint(resume_source).read_bytes() == resume_source_metadata_bytes_before


def test_resume_to_different_new_output_succeeds_and_metadata_matches_source(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    resume_source = tmp_path / "source.pt"
    new_output = tmp_path / "new_output.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o1", checkpoint_out=resume_source,
            export_torchscript=False, seed=SEED,
        )
    )
    source_metadata = load_imagefolder_resume_metadata(metadata_path_for_checkpoint(resume_source))

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o2", resume_from=resume_source, checkpoint_out=new_output,
            export_torchscript=False, seed=SEED,
        )
    )

    assert result.checkpoint_path == new_output
    assert new_output.exists()
    new_output_metadata = load_imagefolder_resume_metadata(metadata_path_for_checkpoint(new_output))
    assert new_output_metadata == source_metadata


def test_normalized_path_recognizes_relative_and_absolute_as_same_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    absolute = tmp_path / "checkpoint.pt"
    relative = Path("checkpoint.pt")

    assert _normalized_path(absolute) == _normalized_path(relative)


def test_is_in_place_resume_true_only_when_paths_match(tmp_path: Path) -> None:
    a = tmp_path / "a.pt"
    b = tmp_path / "b.pt"
    request_same = ImageFolderWorkflowRequest(
        model_json_path=tmp_path / "m.json", dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path, resume_from=a, checkpoint_out=a,
    )
    request_different = ImageFolderWorkflowRequest(
        model_json_path=tmp_path / "m.json", dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path, resume_from=a, checkpoint_out=b,
    )
    request_fresh = ImageFolderWorkflowRequest(
        model_json_path=tmp_path / "m.json", dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path, checkpoint_out=a,
    )

    assert _is_in_place_resume(request_same) is True
    assert _is_in_place_resume(request_different) is False
    assert _is_in_place_resume(request_fresh) is False


def test_validate_checkpoint_output_paths_allows_in_place_resume_without_checking_existence(
    tmp_path: Path,
) -> None:
    """resume_from == checkpoint_out면 파일이 이미 존재해도(당연히 존재해야
    하므로) 이 검증은 그냥 통과해야 한다 -- 실제 검증은 _prepare_resume()이
    담당."""
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"not a real checkpoint")
    request = ImageFolderWorkflowRequest(
        model_json_path=tmp_path / "m.json", dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path, resume_from=path, checkpoint_out=path,
    )
    _validate_checkpoint_output_paths(request)  # raise 없이 통과해야 함


def test_metadata_write_success_checkpoint_save_failure_leaves_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """완전히 새 출력 경로에서 metadata 저장은 성공하고 그 직후
    checkpoint 저장이 실패하면, 디스크에는 metadata만 남고 checkpoint는
    생기지 않아야 한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"
    sidecar_path = metadata_path_for_checkpoint(checkpoint_path)

    import image_ai_studio.training.imagefolder_workflow as workflow_module

    def failing_save_checkpoint(*args, **kwargs):
        raise RuntimeError("simulated disk failure")

    monkeypatch.setattr(workflow_module, "save_training_checkpoint", failing_save_checkpoint)

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=checkpoint_path,
        export_torchscript=False,
        seed=SEED,
    )
    with pytest.raises(RuntimeError, match="simulated disk failure"):
        run_imagefolder_training_workflow(request)

    assert sidecar_path.exists()
    assert not checkpoint_path.exists()


def test_resume_from_metadata_only_state_fails_with_clear_missing_checkpoint_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """위 상태(metadata만 있고 checkpoint 없음)에서 그 경로로 resume을
    시도하면 load_training_checkpoint()가 존재 확인 없이 곧바로
    torch.load()를 호출하므로 FileNotFoundError로 명확히 실패해야 한다
    (test_train_imagefolder_cli.py의
    test_resume_with_metadata_but_missing_checkpoint_file_fails_cleanly와
    동일한 근거)."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    import image_ai_studio.training.imagefolder_workflow as workflow_module

    def failing_save_checkpoint(*args, **kwargs):
        raise RuntimeError("simulated disk failure")

    # save_training_checkpoint 실패 patch는 "metadata만 남기고 checkpoint
    # 없음" 상태를 만드는 이 블록 안에서만 적용한다 -- 그 상태를 만든 뒤
    # 이어지는 resume 시도는 patch가 걸리지 않은 원래 동작(실제
    # load_training_checkpoint())으로 검증해야 하므로 monkeypatch.undo()
    # 대신 범위가 명확한 context manager를 쓴다.
    with monkeypatch.context() as m:
        m.setattr(workflow_module, "save_training_checkpoint", failing_save_checkpoint)
        with pytest.raises(RuntimeError, match="simulated disk failure"):
            run_imagefolder_training_workflow(
                ImageFolderWorkflowRequest(
                    model_json_path=model_json_path, dataset_root=tmp_path,
                    training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                    output_dir=tmp_path / "out", checkpoint_out=checkpoint_path,
                    export_torchscript=False, seed=SEED,
                )
            )

    assert metadata_path_for_checkpoint(checkpoint_path).exists()
    assert not checkpoint_path.exists()

    with pytest.raises(FileNotFoundError, match=r"checkpoint\.pt"):
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path, dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=tmp_path / "out2", resume_from=checkpoint_path,
                export_torchscript=False, seed=SEED,
            )
        )


# -- Phase 4J: metadata_ready 공유(최대 한 번만 준비) --------------------------


def _spy_save_metadata(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    import image_ai_studio.training.imagefolder_workflow as workflow_module

    calls: list[None] = []
    original = workflow_module.save_imagefolder_resume_metadata

    def spy(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow_module, "save_imagefolder_resume_metadata", spy)
    return calls


def test_fresh_checkpoint_every_one_writes_metadata_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fresh 5 epoch, checkpoint_every=1 -> scheduled 저장 5번 + 최종
    저장 1번 = 6번의 checkpoint 저장 기회가 있지만, metadata는 정확히
    1번만 저장돼야 한다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    metadata_calls = _spy_save_metadata(monkeypatch)
    checkpoint_calls = _spy_save_training_checkpoint(monkeypatch)

    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=5, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        checkpoint_out=tmp_path / "checkpoint.pt",
        export_torchscript=False,
        seed=SEED,
        checkpoint_every=1,
    )
    run_imagefolder_training_workflow(request)

    assert len(checkpoint_calls) == 6
    assert len(metadata_calls) == 1


def test_in_place_resume_never_rewrites_metadata_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"
    sidecar_path = metadata_path_for_checkpoint(checkpoint_path)

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o1", checkpoint_out=checkpoint_path,
            export_torchscript=False, seed=SEED,
        )
    )
    content_before = sidecar_path.read_bytes()

    metadata_calls = _spy_save_metadata(monkeypatch)
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path, dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "o2", resume_from=checkpoint_path, checkpoint_out=checkpoint_path,
            export_torchscript=False, seed=SEED, checkpoint_every=1,
        )
    )

    # save_imagefolder_resume_metadata()가 한 번도 호출되지 않았다는 사실
    # 자체가 "재작성되지 않음"을 직접 증명한다 -- 파일시스템 timestamp
    # 정밀도 차이로 flaky해질 수 있는 mtime 비교에는 의존하지 않는다.
    assert len(metadata_calls) == 0
    assert sidecar_path.read_bytes() == content_before


# -- Phase 4Q: runtime training device exposure -------------------------------


def test_workflow_request_device_defaults_to_cpu() -> None:
    request = ImageFolderWorkflowRequest(
        model_json_path=Path("model.json"),
        dataset_root=Path("dataset"),
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=Path("out"),
    )
    assert request.device == "cpu"


def test_validate_device_accepts_cpu() -> None:
    _validate_device("cpu")  # raise 없이 통과해야 함


@pytest.mark.parametrize(
    "value",
    [
        "gpu", "CUDA", "CPU", "mps", "xpu", "hip", "cuda:", "cuda:-1", "cuda:00", "cuda: 0", "", 123, None,
        "cpu\n", "cuda\n", "cuda:0\n",
    ],
)
def test_validate_device_rejects_invalid_syntax(value: object) -> None:
    """공식 지원 syntax는 cpu/cuda/cuda:N뿐이다 -- 대소문자 변형, 다른
    backend(mps/xpu/hip), zero-padding/음수 index, 빈 문자열, 문자열이
    아닌 타입 전부 거부한다. "cpu\\n" 등 trailing newline 케이스는 정규식이
    `match()`가 아니라 `fullmatch()`를 쓴다는 계약을 직접 고정한다 --
    Python `re`의 `$`는 문자열 끝뿐 아니라 trailing newline 직전에도
    매치될 수 있어(`match()`로는 "cpu\\n"가 통과함을 실측 확인),
    `fullmatch()`가 아니면 이 케이스가 조용히 통과해버린다."""
    with pytest.raises(ValueError, match="device"):
        _validate_device(value)


def test_validate_device_rejects_cuda_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA가 사용 불가능하면 CPU로 조용히 대체하지 않고 명확히 거부한다."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="cuda"):
        _validate_device("cuda")
    with pytest.raises(ValueError, match="cuda"):
        _validate_device("cuda:0")


def test_validate_device_accepts_plain_cuda_and_valid_index_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    _validate_device("cuda")  # raise 없이 통과해야 함 (PyTorch default CUDA device 의미)
    _validate_device("cuda:0")  # raise 없이 통과해야 함
    _validate_device("cuda:1")  # raise 없이 통과해야 함


def test_validate_device_rejects_out_of_range_cuda_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """`.to(device)`까지 내려가면 저수준 AcceleratorError가 나는 것을
    직접 실측했다 -- 여기서 조기에 명확한 ValueError로 거부한다."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    with pytest.raises(ValueError, match="out of range"):
        _validate_device("cuda:1")


def test_workflow_rejects_invalid_device_before_training_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """device가 유효하지 않으면 run_training()이 호출되지 않았음을
    monkeypatch로 직접 증명하며, 학습 시작 전에 조기 거부돼야 한다
    (Phase 4P의 class_weights 길이 mismatch 조기 검증과 동일한 패턴)."""
    called = {"value": False}

    def fail_if_called(*args, **kwargs):
        called["value"] = True
        raise AssertionError("run_training() must not be called when device is invalid")

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.run_training", fail_if_called)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
        device="not-a-real-device",
    )

    with pytest.raises(ValueError, match="device"):
        run_imagefolder_training_workflow(request)

    assert called["value"] is False


def test_workflow_forwards_device_to_run_training_and_moves_model_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """request.device가 실제로 run_training()의 device kwarg로 전달되고,
    run_training()에 넘어가는 model이 이미 그 device 위에 있는지(즉
    model.to(device)가 run_training() 호출보다 먼저 일어났는지) 직접
    고정한다. GPU가 없는 CI에서도 "cpu" 경로로 이 wiring 전체를 실측할
    수 있다(optional CUDA smoke test가 실제 device 이동 자체를 커버한다)."""
    captured: dict = {}
    real_run_training = run_training

    def spy_run_training(model, train_loader, val_loader, config, device="cpu", **kwargs):
        captured["device_kwarg"] = device
        captured["model_device"] = next(model.parameters()).device
        return real_run_training(model, train_loader, val_loader, config, device=device, **kwargs)

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.run_training", spy_run_training)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
        device="cpu",
    )

    run_imagefolder_training_workflow(request)

    assert captured["device_kwarg"] == "cpu"
    assert captured["model_device"] == torch.device("cpu")


def test_workflow_final_evaluation_explicitly_uses_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """workflow의 최종 detailed evaluation 호출
    (evaluate_classification_metrics)이 request.device를 그대로 전달하지
    않고 명시적으로 device="cpu"를 쓴다는 계약을 고정한다(Phase 4Q는
    training device exposure이지 evaluation device exposure가 아니다).
    이 테스트는 request.device="cpu"인 경우만 다룬다 -- CUDA training
    뒤 최종 test/export 전체 경로가 실제로 CPU에서 정상 완료되는지는
    별도의 optional CUDA smoke test
    (test_workflow_cuda_training_completes_with_cpu_final_test_and_export)
    가 담당한다."""
    captured: dict = {}
    real_evaluate_classification_metrics = evaluate_classification_metrics

    def spy_evaluate(*args, **kwargs):
        captured["device_kwarg"] = kwargs.get("device")
        return real_evaluate_classification_metrics(*args, **kwargs)

    monkeypatch.setattr(
        "image_ai_studio.training.imagefolder_workflow.evaluate_classification_metrics", spy_evaluate
    )

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
        device="cpu",
    )

    run_imagefolder_training_workflow(request)

    assert captured["device_kwarg"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_training_completes_with_cpu_final_test_and_export(tmp_path: Path) -> None:
    """optional CUDA smoke test(Phase 4Q) -- 실제 CUDA가 있는 로컬 환경에서만
    실행된다(GPU 없는 CI에서는 자동 skip). 작은 ImageFolder fixture로
    device="cuda" 학습이 성공하고, 최종 test 평가와 TorchScript export까지
    (CPU best_model 기반으로) 정상 완료되는지 한 번에 확인한다 -- generic
    CUDA smoke + export boundary를 이 테스트 하나로 충분히 커버하므로
    중복 GPU 테스트를 추가하지 않는다."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(
            epochs=1, batch_size=4, learning_rate=1e-2, class_weights=(1.0, 2.0)
        ),
        output_dir=tmp_path / "out",
        export_torchscript=True,
        seed=SEED,
        device="cuda",
    )

    result = run_imagefolder_training_workflow(request)

    assert len(result.history.train_losses) == 1
    assert result.test_metrics is not None
    assert result.torchscript_model_path is not None
    assert result.torchscript_model_path.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_resume_from_cpu_checkpoint_on_cuda_completes(tmp_path: Path) -> None:
    """optional CUDA resume smoke test(Phase 4Q) -- CPU에서 1 epoch 학습한
    checkpoint를 CUDA에서 resume했을 때 에러 없이 완료되는지만 확인한다
    (portability smoke). bitwise exact equality는 주장하지 않으므로
    assert하지 않는다 -- CUDA→CPU 대칭 테스트는 추가하지 않는다(한 방향
    portability smoke로 충분하다는 판단)."""
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "cpu_run",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
            device="cpu",
        )
    )

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "cuda_resume",
            resume_from=checkpoint_path,
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    assert len(result.history.train_losses) == 2


# -- Phase 4U: pin_memory/non_blocking request defaults + CPU effective behavior --


def test_workflow_request_pin_memory_and_non_blocking_default_to_false() -> None:
    request = ImageFolderWorkflowRequest(
        model_json_path=Path("model.json"),
        dataset_root=Path("dataset"),
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
        output_dir=Path("out"),
    )
    assert request.pin_memory is False
    assert request.non_blocking is False


@pytest.mark.parametrize(
    ("device", "expected"),
    [("cpu", False), ("cuda", True), ("cuda:0", True), ("cuda:12", True)],
)
def test_is_cuda_device_predicate(device: str, expected: bool) -> None:
    """`_is_cuda_device()`가 `loop.py`의 `_build_precision_execution()`과
    동일한 판별 기준(`device == "cuda" or device.startswith("cuda:")`)을
    쓰는지 직접 고정한다 -- 이 값이 effective pin_memory/non_blocking
    계산의 유일한 분기점이다."""
    assert _is_cuda_device(device) is expected


def test_workflow_cpu_device_forces_effective_pin_memory_and_non_blocking_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§4 CPU/CUDA effective option contract 핵심 regression: request가
    `device="cpu"`이면서 `pin_memory=True`/`non_blocking=True`를 요청해도,
    실제 train/val/test DataLoader에 넘어가는 `pin_memory` kwarg와
    `run_training()`에 넘어가는 `non_blocking` kwarg는 항상 `False`여야
    한다. `DataLoader`/`run_training()` 생성자를 monkeypatch해 실제로
    전달되는 kwarg를 직접 가로챈다 -- production에 이 값을 노출하는
    새 API를 추가하지 않는다. 동시에 CPU pin_memory=True로 인한 PyTorch
    accelerator 경고가 전혀 발생하지 않는지도 함께 확인한다(§4, effective
    값을 미리 걸러 DataLoader에 True를 넘기지 않으므로 애초에 경고가
    발생할 수 없다는 계약)."""
    real_data_loader = DataLoader
    captured_loader_kwargs: list[dict] = []

    def spying_data_loader(dataset, **kwargs):
        captured_loader_kwargs.append(dict(kwargs))
        return real_data_loader(dataset, **kwargs)

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.DataLoader", spying_data_loader)

    real_run_training = run_training
    captured_run_training_kwargs: dict = {}

    def spying_run_training(model, train_loader, val_loader, config, device="cpu", **kwargs):
        captured_run_training_kwargs.update(kwargs)
        return real_run_training(model, train_loader, val_loader, config, device=device, **kwargs)

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.run_training", spying_run_training)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path,
                dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=tmp_path / "out",
                export_torchscript=False,
                seed=SEED,
                device="cpu",
                pin_memory=True,
                non_blocking=True,
            )
        )

    assert len(captured_loader_kwargs) == 3, "workflow must construct exactly train/val/test DataLoaders"
    train_kwargs, val_kwargs, test_kwargs = captured_loader_kwargs
    assert train_kwargs.get("pin_memory", False) is False
    assert val_kwargs.get("pin_memory", False) is False
    assert test_kwargs.get("pin_memory", False) is False

    assert captured_run_training_kwargs.get("non_blocking") is False

    accelerator_warnings = [w for w in caught if "accelerator" in str(w.message).lower()]
    assert accelerator_warnings == [], (
        f"device='cpu' + pin_memory=True request must not trigger PyTorch accelerator "
        f"warnings: {accelerator_warnings}"
    )


def test_workflow_train_and_val_loader_receive_same_effective_pin_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§5 train/val loader 둘 다 같은 effective_pin_memory를 받아야 한다는
    wiring 계약을 CPU에서 직접 고정한다(둘 다 False인 케이스). CUDA에서
    둘 다 실제로 pinned tensor를 만드는지는 별도의 CUDA-only smoke test
    (test_workflow_cuda_pin_memory_train_and_val_loader_tensors_are_pinned)
    가 담당한다."""
    real_data_loader = DataLoader
    captured_loader_kwargs: list[dict] = []

    def spying_data_loader(dataset, **kwargs):
        captured_loader_kwargs.append(dict(kwargs))
        return real_data_loader(dataset, **kwargs)

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.DataLoader", spying_data_loader)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            export_torchscript=False,
            seed=SEED,
            device="cpu",
        )
    )

    train_kwargs, val_kwargs, _test_kwargs = captured_loader_kwargs
    assert train_kwargs.get("pin_memory", False) == val_kwargs.get("pin_memory", False)


# -- Phase 4R: same-device CUDA exact resume -----------------------------------


def _conv_bn_dropout_spec(name: str = "conv_bn_dropout_test_model") -> ModelSpec:
    """Conv2d+BatchNorm2d+Dropout fixture(Phase 4R). Dropout-only MLP
    fixture(위 _spec())로는 CUDA convolution backward의 비결정성을
    검증할 수 없다 -- 조사 라운드에서 실측한 대로 Conv2d/BatchNorm이
    있어야 deterministic algorithm 적용 여부가 실제로 결과에 영향을
    준다."""
    return ModelSpec(
        name=name,
        input_shape=INPUT_SHAPE,
        layers=[
            Conv2dSpec(out_channels=4, kernel_size=3, stride=1, padding=1),
            BatchNorm2dSpec(),
            ReLUSpec(),
            FlattenSpec(),
            DropoutSpec(p=0.3),
            LinearSpec(out_features=2),
        ],
    )


def _assert_deep_equal(a: object, b: object, path: str = "value") -> None:
    """optimizer/scheduler state_dict처럼 텐서와 스칼라가 섞인 중첩
    dict/list를 재귀적으로 정확히 비교하는 테스트 전용 헬퍼(test_loop.py
    의 동일 이름 helper와 같은 목적, 이 파일에서 독립적으로 재사용)."""
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), f"tensor mismatch at {path}"
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), f"dict keys mismatch at {path}: {a.keys()} != {b.keys()}"
        for key in a:
            _assert_deep_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"length mismatch at {path}"
        for index, (x, y) in enumerate(zip(a, b)):
            _assert_deep_equal(x, y, f"{path}[{index}]")
    else:
        assert a == b, f"value mismatch at {path}: {a!r} != {b!r}"


def test_cuda_deterministic_context_disabled_does_not_touch_global_state() -> None:
    """enabled=False(CPU training)면 4개 process-global deterministic
    상태(algorithms enabled/warn_only/cudnn.deterministic/cudnn.benchmark)
    를 전혀 읽거나 쓰지 않는다 -- sentinel 값을 그대로 유지해야 한다."""
    original_algorithms = torch.are_deterministic_algorithms_enabled()
    original_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original_cudnn_deterministic = torch.backends.cudnn.deterministic
    original_cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True  # non-default sentinel

        with _cuda_deterministic_context(enabled=False):
            assert torch.are_deterministic_algorithms_enabled() is False
            assert torch.is_deterministic_algorithms_warn_only_enabled() is True
            assert torch.backends.cudnn.deterministic is False
            assert torch.backends.cudnn.benchmark is True

        assert torch.are_deterministic_algorithms_enabled() is False
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True
    finally:
        # 테스트 자신이 sentinel로 바꾼 값을 원래 프로세스 상태로 복원해
        # 다른 테스트를 오염시키지 않는다(production contract가 아니라
        # 순수 테스트 isolation 책임).
        torch.use_deterministic_algorithms(original_algorithms, warn_only=original_warn_only)
        torch.backends.cudnn.deterministic = original_cudnn_deterministic
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


def test_cuda_deterministic_context_restores_state_on_normal_exit() -> None:
    """enabled=True로 정상 종료하면 진입 전 sentinel 값(warn_only 포함
    4개 process-global 상태)이 정확히 복원돼야 한다. context 내부에서는
    warn_only=False가 강제 적용되지만, 종료 후에는 진입 전 warn_only=True
    로 되돌아와야 한다(context의 내부 정책과 caller 상태 복원은 별개).
    deterministic 관련 flag들은 CUDA 하드웨어 없이도 설정/조회 가능하므로
    GPU 없는 CI에서도 이 테스트를 실행할 수 있다."""
    original_algorithms = torch.are_deterministic_algorithms_enabled()
    original_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original_cudnn_deterministic = torch.backends.cudnn.deterministic
    original_cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True  # non-default sentinel

        with _cuda_deterministic_context(enabled=True):
            assert torch.are_deterministic_algorithms_enabled() is True
            assert torch.is_deterministic_algorithms_warn_only_enabled() is False
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False

        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True
    finally:
        torch.use_deterministic_algorithms(original_algorithms, warn_only=original_warn_only)
        torch.backends.cudnn.deterministic = original_cudnn_deterministic
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


def test_cuda_deterministic_context_restores_state_on_exception() -> None:
    """context 안에서 예외가 나도(OOM/unsupported deterministic op 등을
    흉내낸 임의의 RuntimeError) finally가 warn_only를 포함한 4개
    process-global 상태를 정확히 복원해야 한다 -- caller의 전역 상태가
    오염되면 안 된다."""
    original_algorithms = torch.are_deterministic_algorithms_enabled()
    original_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original_cudnn_deterministic = torch.backends.cudnn.deterministic
    original_cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True  # non-default sentinel

        with pytest.raises(RuntimeError, match="simulated failure"):
            with _cuda_deterministic_context(enabled=True):
                assert torch.are_deterministic_algorithms_enabled() is True
                assert torch.is_deterministic_algorithms_warn_only_enabled() is False
                raise RuntimeError("simulated failure mid-training")

        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cudnn.benchmark is True
    finally:
        torch.use_deterministic_algorithms(original_algorithms, warn_only=original_warn_only)
        torch.backends.cudnn.deterministic = original_cudnn_deterministic
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


def test_capture_and_restore_cuda_rng_state_are_noop_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """device="cpu"면 _capture_cuda_rng_state()/_restore_cuda_rng_state()
    가 torch.cuda.get_rng_state()/set_rng_state()를 절대 호출하지 않는다
    -- 호출되면 실패하도록 monkeypatch해 직접 증명한다."""

    def fail_if_called(*args, **kwargs):
        raise AssertionError("torch.cuda.*_rng_state must not be called for device='cpu'")

    monkeypatch.setattr(torch.cuda, "get_rng_state", fail_if_called)
    monkeypatch.setattr(torch.cuda, "set_rng_state", fail_if_called)

    assert _capture_cuda_rng_state("cpu") is None
    _restore_cuda_rng_state(None, "cpu")  # raise 없이 통과해야 함
    _restore_cuda_rng_state(torch.tensor([1, 2, 3], dtype=torch.uint8), "cpu")  # state가 있어도 device="cpu"면 무시


def test_workflow_cpu_path_never_calls_cuda_rng_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """production CPU workflow(fresh + resume) 전체 경로에서
    torch.cuda.get_rng_state()/set_rng_state()가 한 번도 호출되지 않음을
    monkeypatch로 직접 증명한다."""

    def fail_if_called(*args, **kwargs):
        raise AssertionError("torch.cuda.*_rng_state must not be called on the CPU workflow path")

    monkeypatch.setattr(torch.cuda, "get_rng_state", fail_if_called)
    monkeypatch.setattr(torch.cuda, "set_rng_state", fail_if_called)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    checkpoint_path = tmp_path / "checkpoint.pt"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "fresh",
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
            device="cpu",
        )
    )
    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "resume",
            resume_from=checkpoint_path,
            checkpoint_out=checkpoint_path,
            export_torchscript=False,
            seed=SEED,
            device="cpu",
        )
    )

    assert len(result.history.train_losses) == 2


def test_workflow_cpu_training_does_not_alter_deterministic_global_state(tmp_path: Path) -> None:
    """production CPU workflow 실행 전후로 deterministic 관련 4개
    process-global 상태(algorithms enabled/warn_only/cudnn.deterministic/
    cudnn.benchmark)가 완전히 그대로여야 한다 -- CPU 경로는 Phase 4R의
    scoped context를 아예 활성화하지 않으므로 이 값들을 건드릴 이유가
    없다."""
    original_algorithms = torch.are_deterministic_algorithms_enabled()
    original_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original_cudnn_deterministic = torch.backends.cudnn.deterministic
    original_cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True  # non-default sentinel 조합

        _make_standard_dataset(tmp_path)
        model_json_path = _write_model_json(tmp_path, _spec())
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path,
                dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=tmp_path / "out",
                export_torchscript=False,
                seed=SEED,
                device="cpu",
            )
        )

        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is True
    finally:
        torch.use_deterministic_algorithms(original_algorithms, warn_only=original_warn_only)
        torch.backends.cudnn.deterministic = original_cudnn_deterministic
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_same_device_exact_resume_conv_bn_dropout(tmp_path: Path) -> None:
    """Phase 4R 핵심 regression. ImageFolder production workflow의 실제
    checkpoint 경로(run_imagefolder_training_workflow() + checkpoint_out)
    를 그대로 사용해 continuous CUDA 5 epoch와 split(3+2) CUDA resume이
    same physical CUDA device 기준 bitwise exact함을 증명한다.
    Conv2d+BatchNorm2d+Dropout fixture로 CUDA RNG 소비 경로(Dropout)와
    deterministic algorithm이 필요한 경로(Conv/BatchNorm)를 함께
    검증한다."""
    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config_kwargs = dict(
        batch_size=4, learning_rate=1e-2, optimizer="sgd", momentum=0.9,
        lr_scheduler="plateau", lr_scheduler_factor=0.5, lr_scheduler_patience=1,
    )

    checkpoint_a = tmp_path / "a_checkpoint.pt"
    result_a = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=5, **config_kwargs),
            output_dir=tmp_path / "a",
            checkpoint_out=checkpoint_a,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    checkpoint_b = tmp_path / "b_checkpoint.pt"
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, **config_kwargs),
            output_dir=tmp_path / "b1",
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )
    result_b2 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b2",
            resume_from=checkpoint_b,
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    assert len(result_b2.history.train_losses) == 5
    assert result_b2.history.train_losses == result_a.history.train_losses
    assert result_b2.history.val_losses == result_a.history.val_losses
    assert result_b2.history.val_accuracies == result_a.history.val_accuracies
    assert result_b2.history.best_epoch == result_a.history.best_epoch
    assert result_b2.history.best_val_loss == result_a.history.best_val_loss
    assert result_b2.history.stopped_early == result_a.history.stopped_early

    payload_a = load_training_checkpoint(checkpoint_a)
    payload_b = load_training_checkpoint(checkpoint_b)

    for name, tensor in payload_a["model_state_dict"].items():
        assert torch.equal(tensor, payload_b["model_state_dict"][name]), f"model param mismatch: {name}"

    # BatchNorm의 running_mean/running_var/num_batches_tracked도 state_dict()에
    # 포함되므로 위 루프에서 이미 커버되지만, 실제로 존재하는지와 명시적으로
    # 다시 한번 강한 계약으로 고정한다.
    bn_buffer_keys = [
        key for key in payload_a["model_state_dict"]
        if "running_mean" in key or "running_var" in key or "num_batches_tracked" in key
    ]
    assert len(bn_buffer_keys) > 0, "fixture must actually contain BatchNorm buffers"
    for key in bn_buffer_keys:
        assert torch.equal(payload_a["model_state_dict"][key], payload_b["model_state_dict"][key])

    for name, tensor in payload_a["best_state_dict"].items():
        assert torch.equal(tensor, payload_b["best_state_dict"][name]), f"best_state_dict mismatch: {name}"

    _assert_deep_equal(payload_a["optimizer_state_dict"], payload_b["optimizer_state_dict"])
    _assert_deep_equal(payload_a["scheduler_state_dict"], payload_b["scheduler_state_dict"])

    # Phase 4R의 강한 regression contract: 두 checkpoint의 최종 CUDA RNG
    # state 자체도 정확히 일치해야 한다(둘 다 seed부터 동일한 RNG 소비
    # 순서를 거쳤다면 자연히 같아야 함). production result에는 RNG state를
    # 노출하지 않으므로 checkpoint를 다시 load해서만 비교한다.
    assert payload_a["cuda_rng_state"] is not None
    assert payload_b["cuda_rng_state"] is not None
    assert torch.equal(payload_a["cuda_rng_state"], payload_b["cuda_rng_state"])


# -- Phase 4S/4T: CUDA FP16/BF16 AMP training -------------------------------------


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_validate_precision_device_compatibility_rejects_cpu(precision: str) -> None:
    with pytest.raises(ValueError, match="precision"):
        _validate_precision_device_compatibility(precision, "cpu")


@pytest.mark.parametrize(
    ("precision", "device"),
    [
        ("fp32", "cpu"), ("fp32", "cuda"),
        ("fp16", "cuda"), ("fp16", "cuda:0"),
        ("bf16", "cuda"), ("bf16", "cuda:0"),
    ],
)
def test_validate_precision_device_compatibility_accepts_valid_combinations(
    precision: str, device: str
) -> None:
    _validate_precision_device_compatibility(precision, device)  # raise 없이 통과해야 함


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_workflow_rejects_cpu_amp_precision_before_training_starts(
    precision: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """device="cpu"+precision="fp16"/"bf16" 조합은 run_training()이
    호출되기 전에 조기 거부돼야 한다(_validate_device()와 동일한
    "학습 시작 전 명확한 에러" 패턴)."""
    called = {"value": False}

    def fail_if_called(*args, **kwargs):
        called["value"] = True
        raise AssertionError(f"run_training() must not be called for device='cpu'+precision={precision!r}")

    monkeypatch.setattr("image_ai_studio.training.imagefolder_workflow.run_training", fail_if_called)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    request = ImageFolderWorkflowRequest(
        model_json_path=model_json_path,
        dataset_root=tmp_path,
        training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2, precision=precision),
        output_dir=tmp_path / "out",
        export_torchscript=False,
        seed=SEED,
        device="cpu",
    )

    with pytest.raises(ValueError, match="precision"):
        run_imagefolder_training_workflow(request)

    assert called["value"] is False


def test_workflow_cpu_fp32_path_never_calls_amp_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """production CPU workflow(precision="fp32" 기본값) 전체 경로에서
    torch.amp.autocast/torch.amp.GradScaler가 한 번도 호출되지 않음을
    monkeypatch로 직접 증명한다 -- Phase 4A~4R CPU/FP32 회귀 방지의 핵심
    계약."""

    def fail_if_called(*args, **kwargs):
        raise AssertionError("torch.amp API must not be called on the CPU FP32 workflow path")

    monkeypatch.setattr("torch.amp.autocast", fail_if_called)
    monkeypatch.setattr("torch.amp.GradScaler", fail_if_called)

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            export_torchscript=False,
            seed=SEED,
            device="cpu",
        )
    )

    assert len(result.history.train_losses) == 1


def _fast_growth_precision_execution(config: TrainingConfig, device: str):
    """optional CUDA exact-resume test 전용 precision execution builder
    (T1 monkeypatch 방식) -- production `_build_precision_execution()`
    과 동일한 의미의 **explicit** 조건 분기를 쓰되(fp32 -> (None, None),
    fp16+CUDA -> (float16, fast GradScaler), bf16+CUDA -> (bfloat16,
    None), 그 외 precision -> 거부, non-CUDA -> 거부) FP16의
    `growth_interval`을 작게 줘서 몇 step 안에 `scale`/`_growth_tracker`
    가 실제로 바뀌게 한다(조사 라운드 실측 근거). production
    `TrainingConfig`/CLI에는 이 tuning parameter를 노출하지 않는다 --
    이 값은 이 테스트 파일에만 존재한다. 이 helper는 이 파일의 optional
    CUDA exact-resume fixture 전용이라(항상 device="cuda"로만 호출됨)
    production의 device 문자열 파싱을 그대로 재사용하지 않고 최소한의
    동일 조건만 복제한다. Phase 4T에서 production 함수가
    `_build_grad_scaler()`(단일 GradScaler 반환)에서
    `_build_precision_execution()`(tuple 반환)으로 재설계됐으므로 이
    helper도 같은 tuple 형태로 다시 작성했다. `GradScaler`에는 `device`
    문자열이 아니라 항상 `"cuda"`(device type)만 전달한다 -- production
    과 동일한 이유(GradScaler의 공식 contract는 device type만 받고,
    scale tensor의 실제 ordinal 배치는 loss tensor의 device로 정해져
    ordinal을 전달해도 기능적 이득이 없음). precision dispatch도
    production과 동일하게 "fp16이 아니면 무조건 bf16"이라는 implicit
    fallback을 쓰지 않고, fp32/fp16/bf16을 각각 명시적으로 분기한
    뒤 그 외 값은 명확히 거부한다 -- 이 helper의 docstring이 주장하는
    "production과 동일한 의미의 조건 분기"가 실제 코드와 정확히
    일치하도록 한다."""
    if config.precision == "fp32":
        return None, None
    if config.precision not in ("fp16", "bf16"):
        raise ValueError(f"unsupported precision: {config.precision!r}")
    if not (device == "cuda" or device.startswith("cuda:")):
        raise ValueError(f"precision={config.precision!r} requires a CUDA device, but device={device!r}")
    if config.precision == "fp16":
        return torch.float16, torch.amp.GradScaler("cuda", growth_interval=2, init_scale=1024.0)
    return torch.bfloat16, None  # config.precision == "bf16"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_amp_fp16_same_device_exact_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 4S 핵심 regression. Phase 4R의 Conv2d+BatchNorm2d+Dropout
    fixture와 production checkpoint 경로(run_imagefolder_training_workflow()
    + checkpoint_out)를 그대로 재사용해, precision="fp16" AMP +
    gradient_clip_norm이 함께 걸린 continuous CUDA 5 epoch와 split(3+2)
    CUDA resume이 same physical CUDA device 기준 bitwise exact함을
    증명한다. `_build_precision_execution()`을 growth_interval=2로
    monkeypatch해 GradScaler state(scale/_growth_tracker)가 checkpoint
    저장 전에 실제로 변하도록 강제한다(조사 라운드의 positive control과
    동일한 근거 -- state가 우연히 초기값과 같아 차이가 드러나지 않는
    상황을 피한다)."""
    monkeypatch.setattr(
        "image_ai_studio.training.loop._build_precision_execution", _fast_growth_precision_execution
    )

    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config_kwargs = dict(
        batch_size=4, learning_rate=1e-2, optimizer="sgd", momentum=0.9,
        lr_scheduler="plateau", lr_scheduler_factor=0.5, lr_scheduler_patience=1,
        gradient_clip_norm=1.0, precision="fp16",
    )

    checkpoint_a = tmp_path / "a_checkpoint.pt"
    result_a = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=5, **config_kwargs),
            output_dir=tmp_path / "a",
            checkpoint_out=checkpoint_a,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    checkpoint_b = tmp_path / "b_checkpoint.pt"
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, **config_kwargs),
            output_dir=tmp_path / "b1",
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )
    result_b2 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b2",
            resume_from=checkpoint_b,
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    assert len(result_b2.history.train_losses) == 5
    assert result_b2.history.train_losses == result_a.history.train_losses
    assert result_b2.history.val_losses == result_a.history.val_losses
    assert result_b2.history.val_accuracies == result_a.history.val_accuracies
    assert result_b2.history.best_epoch == result_a.history.best_epoch
    assert result_b2.history.best_val_loss == result_a.history.best_val_loss
    assert result_b2.history.stopped_early == result_a.history.stopped_early

    payload_a = load_training_checkpoint(checkpoint_a)
    payload_b = load_training_checkpoint(checkpoint_b)

    for name, tensor in payload_a["model_state_dict"].items():
        assert torch.equal(tensor, payload_b["model_state_dict"][name]), f"model param mismatch: {name}"

    bn_buffer_keys = [
        key for key in payload_a["model_state_dict"]
        if "running_mean" in key or "running_var" in key or "num_batches_tracked" in key
    ]
    assert len(bn_buffer_keys) > 0, "fixture must actually contain BatchNorm buffers"
    for key in bn_buffer_keys:
        assert torch.equal(payload_a["model_state_dict"][key], payload_b["model_state_dict"][key])

    for name, tensor in payload_a["best_state_dict"].items():
        assert torch.equal(tensor, payload_b["best_state_dict"][name]), f"best_state_dict mismatch: {name}"

    _assert_deep_equal(payload_a["optimizer_state_dict"], payload_b["optimizer_state_dict"])
    _assert_deep_equal(payload_a["scheduler_state_dict"], payload_b["scheduler_state_dict"])

    assert payload_a["cuda_rng_state"] is not None
    assert payload_b["cuda_rng_state"] is not None
    assert torch.equal(payload_a["cuda_rng_state"], payload_b["cuda_rng_state"])

    # Phase 4S 핵심 계약: GradScaler state 자체도 정확히 일치해야 한다 --
    # growth_interval=2로 강제했으므로 scale/_growth_tracker가 초기값에서
    # 실제로 변한 뒤의 상태를 비교한다(우연한 일치가 아님을 보장).
    assert payload_a["scaler_state_dict"] is not None
    assert payload_b["scaler_state_dict"] is not None
    assert payload_a["scaler_state_dict"] != {
        "scale": 1024.0, "growth_factor": 2.0, "backoff_factor": 0.5,
        "growth_interval": 2, "_growth_tracker": 0,
    }, "fixture must actually change scaler state before checkpointing"
    _assert_deep_equal(payload_a["scaler_state_dict"], payload_b["scaler_state_dict"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_bf16_one_epoch_completes_with_clipping(tmp_path: Path) -> None:
    """optional CUDA smoke test(Phase 4T) -- precision="bf16"+
    gradient_clip_norm이 함께 걸린 production ImageFolder workflow가
    한 epoch 정상 완료되는지 확인한다(GradScaler 없이 FP32와 동일한
    순서로 backward->clip->step이 실행되는 실제 경로)."""
    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(
                epochs=1, batch_size=4, learning_rate=1e-2, gradient_clip_norm=1.0, precision="bf16"
            ),
            output_dir=tmp_path / "out",
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    assert len(result.history.train_losses) == 1
    assert math.isfinite(result.history.train_losses[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_bf16_same_device_exact_resume(tmp_path: Path) -> None:
    """Phase 4T 핵심 regression. Phase 4R/4S와 동일한 Conv2d+BatchNorm2d+
    Dropout fixture와 production checkpoint 경로를 그대로 재사용해,
    precision="bf16"(GradScaler 없음) + gradient_clip_norm이 함께 걸린
    continuous CUDA 5 epoch와 split(3+2) CUDA resume이 same physical
    CUDA device 기준 bitwise exact함을 증명한다. BF16은 GradScaler를
    쓰지 않으므로 checkpoint의 scaler_state_dict는 항상 None이어야
    하고(새 checkpoint state가 전혀 필요 없음), 그 상태로도 exact-resume
    이 성립함을 조사 라운드 실측과 동일하게 production 경로에서
    재확인한다."""
    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config_kwargs = dict(
        batch_size=4, learning_rate=1e-2, optimizer="sgd", momentum=0.9,
        lr_scheduler="plateau", lr_scheduler_factor=0.5, lr_scheduler_patience=1,
        gradient_clip_norm=1.0, precision="bf16",
    )

    checkpoint_a = tmp_path / "a_checkpoint.pt"
    result_a = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=5, **config_kwargs),
            output_dir=tmp_path / "a",
            checkpoint_out=checkpoint_a,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    checkpoint_b = tmp_path / "b_checkpoint.pt"
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, **config_kwargs),
            output_dir=tmp_path / "b1",
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )
    result_b2 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b2",
            resume_from=checkpoint_b,
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
        )
    )

    assert len(result_b2.history.train_losses) == 5
    assert result_b2.history.train_losses == result_a.history.train_losses
    assert result_b2.history.val_losses == result_a.history.val_losses
    assert result_b2.history.val_accuracies == result_a.history.val_accuracies
    assert result_b2.history.best_epoch == result_a.history.best_epoch
    assert result_b2.history.best_val_loss == result_a.history.best_val_loss
    assert result_b2.history.stopped_early == result_a.history.stopped_early

    payload_a = load_training_checkpoint(checkpoint_a)
    payload_b = load_training_checkpoint(checkpoint_b)

    for name, tensor in payload_a["model_state_dict"].items():
        assert torch.equal(tensor, payload_b["model_state_dict"][name]), f"model param mismatch: {name}"

    bn_buffer_keys = [
        key for key in payload_a["model_state_dict"]
        if "running_mean" in key or "running_var" in key or "num_batches_tracked" in key
    ]
    assert len(bn_buffer_keys) > 0, "fixture must actually contain BatchNorm buffers"
    for key in bn_buffer_keys:
        assert torch.equal(payload_a["model_state_dict"][key], payload_b["model_state_dict"][key])

    for name, tensor in payload_a["best_state_dict"].items():
        assert torch.equal(tensor, payload_b["best_state_dict"][name]), f"best_state_dict mismatch: {name}"

    _assert_deep_equal(payload_a["optimizer_state_dict"], payload_b["optimizer_state_dict"])
    _assert_deep_equal(payload_a["scheduler_state_dict"], payload_b["scheduler_state_dict"])

    assert payload_a["cuda_rng_state"] is not None
    assert payload_b["cuda_rng_state"] is not None
    assert torch.equal(payload_a["cuda_rng_state"], payload_b["cuda_rng_state"])

    # Phase 4T 핵심 계약: BF16은 GradScaler를 쓰지 않으므로 checkpoint의
    # scaler_state_dict는 항상 None이다 -- 새 checkpoint execution-state가
    # 전혀 필요 없다는 조사 라운드 결론을 production 경로에서 재확인한다.
    assert payload_a["scaler_state_dict"] is None
    assert payload_b["scaler_state_dict"] is None


# -- Phase 4U: pin_memory/non_blocking (CUDA H2D transfer optimization) -----


class _PinRecordingLoaderProxy:
    """`DataLoader`를 감싸 소비되는 매 배치의 `is_pinned()`를 `sink`에
    기록만 하고 그대로 넘겨주는 얇은 iteration proxy(Phase 4U). loader를
    두 번 순회(먼저 검사용으로 한 번, production 코드가 다시 한 번)하면
    `shuffle=True`+`generator=` 조합에서 매 `iter()` 호출마다 permutation이
    새로 뽑히므로(train_one_epoch()가 실제로 학습에 쓰는 순서가 이
    proxy의 검사 때문에 달라짐), 반드시 단 한 번의 순회 안에서 가로채야
    한다."""

    def __init__(self, loader: DataLoader, sink: list[bool]) -> None:
        self._loader = loader
        self._sink = sink

    def __iter__(self):
        for images, labels in self._loader:
            self._sink.append(images.is_pinned())
            self._sink.append(labels.is_pinned())
            yield images, labels

    def __getattr__(self, name):
        return getattr(self._loader, name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_pin_memory_train_and_val_loader_tensors_are_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA smoke(Phase 4U): pin_memory=True인 production workflow의 train/
    val DataLoader 둘 다 실제로 pinned host tensor를 내보내는지 직접
    확인한다(§5 train/val loader 둘 다 effective_pin_memory 적용). production
    API를 새로 추가하지 않고, `train_one_epoch()`/`evaluate()`가 받는
    `loader` 인자를 `_PinRecordingLoaderProxy`로 감싸 실제 학습/검증에
    쓰이는 바로 그 순회 안에서 `tensor.is_pinned()`를 기록한다(도구를
    위해 production code를 바꾸지 않고, loader를 이중으로 순회해 generator
    소비 순서를 어긋나게 만들지도 않는다)."""
    import image_ai_studio.training.loop as loop_module

    train_pinned: list[bool] = []
    val_pinned: list[bool] = []
    original_train_one_epoch = loop_module.train_one_epoch
    original_evaluate = loop_module.evaluate

    def spying_train_one_epoch(model, loader, optimizer, **kwargs):
        return original_train_one_epoch(model, _PinRecordingLoaderProxy(loader, train_pinned), optimizer, **kwargs)

    def spying_evaluate(model, loader, **kwargs):
        return original_evaluate(model, _PinRecordingLoaderProxy(loader, val_pinned), **kwargs)

    monkeypatch.setattr(loop_module, "train_one_epoch", spying_train_one_epoch)
    monkeypatch.setattr(loop_module, "evaluate", spying_evaluate)

    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            export_torchscript=False,
            seed=SEED,
            device="cuda",
            pin_memory=True,
        )
    )

    assert len(train_pinned) > 0, "fixture must actually iterate at least one train batch"
    assert all(train_pinned), "pin_memory=True must produce pinned host tensors for every train batch"
    assert len(val_pinned) > 0, "fixture must actually iterate at least one val batch"
    assert all(val_pinned), "pin_memory=True must produce pinned host tensors for every val batch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_pin_memory_and_non_blocking_one_epoch_completes(tmp_path: Path) -> None:
    """CUDA smoke(Phase 4U): pin_memory=True + non_blocking=True + FP32
    production workflow가 한 epoch 정상 완료되는지 확인한다(precision-
    independent optimization이므로 FP16/BF16으로 동일 smoke를 반복하지
    않는다 -- 사전 조사에서 이미 precision과 독립임을 확인했다)."""
    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)

    result = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=tmp_path / "out",
            export_torchscript=False,
            seed=SEED,
            device="cuda",
            pin_memory=True,
            non_blocking=True,
        )
    )

    assert len(result.history.train_losses) == 1
    assert math.isfinite(result.history.train_losses[0])
    assert math.isfinite(result.history.val_losses[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_workflow_cuda_pin_memory_non_blocking_resume_boundary_option_change_exact_resume(
    tmp_path: Path,
) -> None:
    """Phase 4U 핵심 regression 이자 README/design doc §8의 공식 contract를
    직접 고정한다: pin_memory/non_blocking은 checkpoint execution state가
    아니므로, **resume 경계에서 값이 바뀌어도** bitwise exact-resume이
    유지되어야 한다(단순히 "같은 값을 유지하면 exact"보다 강한 계약).

    continuous 5 epoch와 split(3+2) 첫 3 epoch는 둘 다
    pin_memory=False/non_blocking=False(Phase 4T까지의 baseline 경로)로
    실행하고, resume 2 epoch만 pin_memory=True/non_blocking=True로 바꾼다
    -- checkpoint 저장 시점과 다른 옵션으로 resume해도, 두 run이 여전히
    physical CUDA device 기준 bitwise exact해야 한다는 것이 이 테스트의
    핵심 주장이다. precision은 기본값 fp32로 둔다(사전 조사에서
    pin_memory/non_blocking이 precision과 독립적임을 확인했으므로 대표
    케이스로 충분하다). `loader_generator_state`까지 비교하는 것은 이
    옵션들이 checkpoint schema를 전혀 바꾸지 않고도 exact-resume을
    유지한다는 핵심 결론을 production 경로에서 직접 고정하기 위해서다."""
    _make_standard_dataset(tmp_path, count_per_class=8)
    spec = _conv_bn_dropout_spec()
    model_json_path = _write_model_json(tmp_path, spec)
    config_kwargs = dict(
        batch_size=4, learning_rate=1e-2, optimizer="sgd", momentum=0.9,
        lr_scheduler="plateau", lr_scheduler_factor=0.5, lr_scheduler_patience=1,
    )

    checkpoint_a = tmp_path / "a_checkpoint.pt"
    result_a = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=5, **config_kwargs),
            output_dir=tmp_path / "a",
            checkpoint_out=checkpoint_a,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
            pin_memory=False,
            non_blocking=False,
        )
    )

    checkpoint_b = tmp_path / "b_checkpoint.pt"
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=3, **config_kwargs),
            output_dir=tmp_path / "b1",
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
            pin_memory=False,
            non_blocking=False,
        )
    )
    result_b2 = run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=2, **config_kwargs),
            output_dir=tmp_path / "b2",
            resume_from=checkpoint_b,
            checkpoint_out=checkpoint_b,
            export_torchscript=False,
            seed=SEED,
            device="cuda",
            # 핵심 계약: checkpoint 저장 당시(False/False)와 다른 값으로
            # resume한다. pin_memory/non_blocking은 loader generator를
            # 전혀 소비하지 않는 순수 host-memory 전송 최적화이므로
            # (checkpoint execution state가 아니므로), 이 변경이
            # exact-resume을 깨지 않아야 한다.
            pin_memory=True,
            non_blocking=True,
        )
    )

    assert len(result_b2.history.train_losses) == 5
    assert result_b2.history.train_losses == result_a.history.train_losses
    assert result_b2.history.val_losses == result_a.history.val_losses
    assert result_b2.history.val_accuracies == result_a.history.val_accuracies
    assert result_b2.history.best_epoch == result_a.history.best_epoch
    assert result_b2.history.best_val_loss == result_a.history.best_val_loss
    assert result_b2.history.stopped_early == result_a.history.stopped_early

    payload_a = load_training_checkpoint(checkpoint_a)
    payload_b = load_training_checkpoint(checkpoint_b)

    for name, tensor in payload_a["model_state_dict"].items():
        assert torch.equal(tensor, payload_b["model_state_dict"][name]), f"model param mismatch: {name}"

    bn_buffer_keys = [
        key for key in payload_a["model_state_dict"]
        if "running_mean" in key or "running_var" in key or "num_batches_tracked" in key
    ]
    assert len(bn_buffer_keys) > 0, "fixture must actually contain BatchNorm buffers"
    for key in bn_buffer_keys:
        assert torch.equal(payload_a["model_state_dict"][key], payload_b["model_state_dict"][key])

    for name, tensor in payload_a["best_state_dict"].items():
        assert torch.equal(tensor, payload_b["best_state_dict"][name]), f"best_state_dict mismatch: {name}"

    _assert_deep_equal(payload_a["optimizer_state_dict"], payload_b["optimizer_state_dict"])
    _assert_deep_equal(payload_a["scheduler_state_dict"], payload_b["scheduler_state_dict"])

    assert payload_a["cuda_rng_state"] is not None
    assert payload_b["cuda_rng_state"] is not None
    assert torch.equal(payload_a["cuda_rng_state"], payload_b["cuda_rng_state"])

    # Phase 4U 핵심 계약: checkpoint schema를 전혀 바꾸지 않았으므로, 이미
    # 존재하는 loader_generator_state만으로도 exact-resume이 성립해야 한다.
    assert torch.equal(payload_a["loader_generator_state"], payload_b["loader_generator_state"])

    # pin_memory/non_blocking은 checkpoint execution-state가 아니므로
    # (docs/phase4u_cuda_h2d_transfer_optimization_design.md §7/§8),
    # scaler_state_dict는 FP32 기본값 그대로 항상 None이다.
    assert payload_a["scaler_state_dict"] is None
    assert payload_b["scaler_state_dict"] is None


# -- Phase 7 checkpoint 1: portable model_definition.json artifact -----------


def test_workflow_saves_model_definition_json_at_canonical_path(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    assert _MODEL_DEFINITION_FILENAME == "model_definition.json"
    model_definition_path = output_dir / _MODEL_DEFINITION_FILENAME
    assert model_definition_path.exists()


def test_model_definition_json_round_trips_regardless_of_source_formatting_and_filename(
    tmp_path: Path,
) -> None:
    """원본 --model-json 파일이 save_model_spec()이 생성하는 표준
    포맷팅과 다르거나(공백 없는 압축 JSON) 파일명이 고정 산출물 이름과
    달라도, output_dir/model_definition.json은 실제로 검증/학습에 쓰인
    ModelSpec과 의미적으로 동일해야 한다(바이트 단위 비교가 아니라
    load_model_spec()으로 다시 읽은 ModelSpec 객체 비교)."""
    _make_standard_dataset(tmp_path)
    spec = _spec(name="compact_source_model")
    from image_ai_studio.model_definition.serialization import model_spec_to_dict

    compact_path = tmp_path / "not_model_definition.json"
    compact_path.write_text(json.dumps(model_spec_to_dict(spec)), encoding="utf-8")  # no indent, 다른 파일명
    output_dir = tmp_path / "out"

    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=compact_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    round_tripped = load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME)
    assert round_tripped == spec


def test_model_definition_json_replaced_by_later_run_with_different_spec(tmp_path: Path) -> None:
    """같은 output_dir을 재사용하는 두 번째 실행은 model_definition.json을
    (첫 실행의 spec이 아니라) 두 번째 실행에서 실제로 검증/학습에 쓰인
    spec으로 결정적으로 교체해야 한다."""
    _make_standard_dataset(tmp_path)
    output_dir = tmp_path / "out"

    first_spec = _spec(name="first_model")
    first_model_json_path = _write_model_json(tmp_path / "first", first_spec)
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=first_model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    second_spec = ModelSpec(
        name="second_model",
        input_shape=INPUT_SHAPE,
        layers=[
            FlattenSpec(),
            LinearSpec(out_features=32),
            ReLUSpec(),
            LinearSpec(out_features=2),
        ],
    )
    second_model_json_path = _write_model_json(tmp_path / "second", second_spec)
    run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=second_model_json_path,
            dataset_root=tmp_path,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )

    round_tripped = load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME)
    assert round_tripped == second_spec
    assert round_tripped != first_spec
    # 재사용된 output_dir의 다른 고정 산출물은 여전히 존재해야 한다(삭제되지 않음).
    assert (output_dir / "best_model_state_dict.pt").exists()
    assert (output_dir / "class_mapping.json").exists()


def test_model_definition_json_write_failure_propagates_and_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model_definition.json 저장이 실패하면(OSError 등) 그 예외가 그대로
    전파돼야 한다 -- 다른 산출물 저장과 동일한 fail-fast 계약이며, 이
    실패를 감싸거나 조용히 무시하지 않는다."""
    import image_ai_studio.training.imagefolder_workflow as workflow_module

    _make_standard_dataset(tmp_path)
    model_json_path = _write_model_json(tmp_path, _spec())
    output_dir = tmp_path / "out"

    def raise_oserror(model_spec, path):
        raise OSError(f"simulated write failure for {path}")

    monkeypatch.setattr(workflow_module, "save_model_spec", raise_oserror)

    with pytest.raises(OSError, match="simulated write failure"):
        run_imagefolder_training_workflow(
            ImageFolderWorkflowRequest(
                model_json_path=model_json_path,
                dataset_root=tmp_path,
                training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
                output_dir=output_dir,
                export_torchscript=False,
                seed=SEED,
            )
        )

    # 학습 자체가 시작되기 전에 실패해야 한다 -- best_model_state_dict.pt 등
    # 이후 단계의 산출물이 전혀 생성되지 않았어야 한다.
    assert not (output_dir / "best_model_state_dict.pt").exists()
    assert not (output_dir / "training_history.json").exists()


# -- Phase 8 checkpoint 3: per-file 원자적 게시 (portable artifacts) ----------
#
# CP1은 training/artifact_io.py에 원자적 primitive(atomic_write_text /
# atomic_torch_save)를, CP2는 save_model_spec() / save_class_mapping() /
# save_state_dict()의 게시 단계를 그 primitive로 옮겼다. 아래 테스트는
# 커밋된 real CPU ImageFolder 워크플로우가 실제로 세 산출물
# (model_definition.json / class_mapping.json / best_model_state_dict.pt)을
# 각자 canonical 경로에 개별적으로 원자적으로 게시한다는 것과, 그것이 세
# 파일에 걸친 트랜잭션이 아니라는 것(한 게시 실패 시 먼저 게시된 형제는
# 롤백되지 않음)을 고정한다. docs/phase8_atomic_training_artifacts.md 참고.

_PHASE8_CP3 = pytest.mark.phase8_cp3_atomic_bundle_workflow_graduation

_CANONICAL_ATOMIC_ARTIFACTS = (
    "model_definition.json",
    "class_mapping.json",
    "best_model_state_dict.pt",
)


def _second_spec() -> ModelSpec:
    """첫 실행과 확실히 다른 spec -- model_definition.json 교체 여부를
    ModelSpec 객체 동등성으로 관찰하기 위함."""
    return ModelSpec(
        name="phase8_cp3_second_model",
        input_shape=INPUT_SHAPE,
        layers=[FlattenSpec(), LinearSpec(out_features=32), ReLUSpec(), LinearSpec(out_features=2)],
    )


def _make_two_class_dataset(root: Path, class_names: tuple[str, str]) -> None:
    """cat/dog 고정(_make_standard_dataset) 대신 임의의 두 class 이름으로
    train/val/test 3-split 데이터셋을 만든다 -- 반복 실행 간
    class_mapping.json이 실제로 교체되는지를 관찰하기 위함. 두 class라
    _spec()/_second_spec()의 최종 LinearSpec(out_features=2)와 그대로
    호환된다."""
    for split in ("train", "val", "test"):
        for class_name, base_color in zip(class_names, ((250, 250, 250), (5, 5, 5))):
            class_dir = root / split / class_name
            class_dir.mkdir(parents=True)
            for i in range(4):
                Image.new("RGB", (20, 20), color=base_color).save(class_dir / f"{i}.png")


def _helper_temp_files(output_dir: Path) -> list[str]:
    """artifact_io._publish_atomically()가 만드는 helper 임시 파일
    (.{name}.XXXX.tmp)의 이름 목록. 성공 게시 뒤에는 임시 파일이 목적지로
    교체되어 남지 않고, 게시 실패 시에도 정상 정리 경로에서는(unlink이
    성공하면) 남지 않는다 -- 정리 자체는 best-effort다(unlink이 실패하면
    임시 파일이 남을 수 있으나 원래 예외를 가리지는 않는다)."""
    return sorted(
        p.name for p in output_dir.iterdir() if p.name.startswith(".") and p.name.endswith(".tmp")
    )


def _run_once(model_json_path: Path, dataset_root: Path, output_dir: Path) -> ImageFolderWorkflowResult:
    return run_imagefolder_training_workflow(
        ImageFolderWorkflowRequest(
            model_json_path=model_json_path,
            dataset_root=dataset_root,
            training_config=TrainingConfig(epochs=1, batch_size=4, learning_rate=1e-2),
            output_dir=output_dir,
            export_torchscript=False,
            seed=SEED,
        )
    )


@_PHASE8_CP3
def test_successful_run_publishes_loadable_canonical_artifacts_via_atomic_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """정상 실행은 model_definition.json / class_mapping.json /
    best_model_state_dict.pt 세 개를 canonical 경로에 게시하고, 셋 다
    artifact_io._publish_atomically()(= CP2 writer)를 거치며, 저장 뒤
    established load_* 경로로 다시 읽힌다. 성공 게시 뒤 output_dir에는
    helper 임시 파일이 남지 않는다."""
    _make_standard_dataset(tmp_path)
    spec = _spec()
    model_json_path = _write_model_json(tmp_path, spec)
    output_dir = tmp_path / "out"

    published: list[str] = []
    real_publish = artifact_io._publish_atomically

    def spy_publish(path, serialize):
        published.append(Path(path).name)
        return real_publish(path, serialize)

    monkeypatch.setattr(artifact_io, "_publish_atomically", spy_publish)

    result = _run_once(model_json_path, tmp_path, output_dir)

    # 셋 다 원자적 primitive를 거쳤다.
    assert set(_CANONICAL_ATOMIC_ARTIFACTS) <= set(published)
    assert published[-1] == ARTIFACT_MANIFEST_FILENAME

    # 셋 다 canonical 경로에 존재하고 established load 경로로 읽힌다.
    assert result.class_mapping_path == output_dir / "class_mapping.json"
    assert result.best_model_state_dict_path == output_dir / "best_model_state_dict.pt"
    assert load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME) == spec
    assert load_class_mapping(result.class_mapping_path)["classes"] == ["cat", "dog"]
    load_state_dict(build_model(spec), result.best_model_state_dict_path)  # torch.load 경로
    verify_manifest(output_dir)

    assert _helper_temp_files(output_dir) == []


@_PHASE8_CP3
def test_repeated_successful_runs_publish_latest_and_leave_no_helper_temp_files(tmp_path: Path) -> None:
    """같은 output_dir 재사용 -- 두 번째 성공 실행이 최신 유효 산출물을
    게시하고(model_definition.json은 두 번째 spec으로, class_mapping.json은
    두 번째 실행의 class 매핑으로 원자적으로 교체), output_dir에 helper 소유
    임시 파일이 남지 않는다. 두 실행은 서로 다른 valid class 이름을 쓰는
    별개 데이터셋을 학습해, 최종 class_mapping.json이 두 번째 실행의
    매핑과 정확히 일치하고 stale한 첫 실행 매핑일 수는 없음을 관찰한다."""
    output_dir = tmp_path / "out"

    first_root = tmp_path / "first_ds"
    _make_two_class_dataset(first_root, ("ant", "bee"))
    first_spec = _spec(name="phase8_cp3_first_model")
    _run_once(_write_model_json(tmp_path / "first", first_spec), first_root, output_dir)
    first_mapping = json.loads((output_dir / "class_mapping.json").read_text())
    assert first_mapping["classes"] == ["ant", "bee"]

    second_root = tmp_path / "second_ds"
    _make_two_class_dataset(second_root, ("cat", "dog"))
    second_spec = _second_spec()
    result = _run_once(_write_model_json(tmp_path / "second", second_spec), second_root, output_dir)

    assert load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME) == second_spec
    load_state_dict(build_model(second_spec), result.best_model_state_dict_path)

    # class_mapping.json은 두 번째 실행의 매핑으로 원자적으로 교체됐다 --
    # 첫 실행의 stale한 ant/bee 매핑이 아니라 두 번째 실행과 정확히 일치.
    final_mapping = json.loads(result.class_mapping_path.read_text())
    assert final_mapping == {"classes": ["cat", "dog"], "class_to_idx": {"cat": 0, "dog": 1}}
    assert load_class_mapping(result.class_mapping_path)["classes"] == ["cat", "dog"]
    assert final_mapping != first_mapping
    assert "ant" not in final_mapping["class_to_idx"] and "bee" not in final_mapping["class_to_idx"]

    assert _helper_temp_files(output_dir) == []


@_PHASE8_CP3
def test_failed_model_definition_publication_preserves_previous_bytes_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model_definition.json 게시의 os.replace가 실패하면: 그 목적지
    파일의 기존 바이트가 그대로 보존되고, 원래 OSError가 재시도/폴백
    없이 전파되며, helper 임시 파일이 남지 않는다. (이 테스트는 다른 두
    산출물이 트랜잭션처럼 롤백된다고 주장하지 않는다 -- 여기서는
    model_definition.json이 첫 게시라 형제가 아직 재게시되지 않았을 뿐이다.)"""
    _make_standard_dataset(tmp_path)
    output_dir = tmp_path / "out"

    first_spec = _spec(name="phase8_cp3_preserved_model")
    _run_once(_write_model_json(tmp_path / "first", first_spec), tmp_path, output_dir)
    model_def_path = output_dir / _MODEL_DEFINITION_FILENAME
    preserved_bytes = model_def_path.read_bytes()

    # 두 번째 model.json은 monkeypatch를 걸기 전에 만들어 둔다 -- _write_model_json
    # 자체가 save_model_spec()(= atomic_write_text -> os.replace)를 쓰므로,
    # patch 이후에 부르면 워크플로우가 아니라 이 fixture 준비 단계에서 터진다.
    second_json = _write_model_json(tmp_path / "second", _second_spec())

    def failing_replace(*args: object, **kwargs: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(artifact_io.os, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        _run_once(second_json, tmp_path, output_dir)

    assert model_def_path.read_bytes() == preserved_bytes
    assert load_model_spec(model_def_path) == first_spec
    assert _helper_temp_files(output_dir) == []


@_PHASE8_CP3
def test_failed_state_dict_publication_preserves_that_file_but_not_siblings_as_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """best_model_state_dict.pt 게시(torch.save 직렬화)가 실패하면: 그
    파일만 이전 실행의 바이트를 유지하고 원래 RuntimeError가 전파된다.
    이 테스트는 그 실행에서 **먼저** 게시된 model_definition.json이 새
    내용을 담은 채 남는다는 것을 확인한다 -- 세 파일이 트랜잭션으로 함께
    롤백된다고 주장하지 않는다(docs/phase8_atomic_training_artifacts.md §4-2)."""
    _make_standard_dataset(tmp_path)
    output_dir = tmp_path / "out"

    first_spec = _spec(name="phase8_cp3_first_model")
    _run_once(_write_model_json(tmp_path / "first", first_spec), tmp_path, output_dir)
    state_dict_path = output_dir / "best_model_state_dict.pt"
    preserved_state_dict_bytes = state_dict_path.read_bytes()

    second_spec = _second_spec()
    second_json = _write_model_json(tmp_path / "second", second_spec)

    def failing_torch_save(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated state_dict serialization failure")

    # export_torchscript=False + checkpoint_out 없음이라, 워크플로우에서
    # artifact_io.torch.save를 실제로 호출하는 지점은 save_state_dict()뿐이다.
    monkeypatch.setattr(artifact_io.torch, "save", failing_torch_save)

    with pytest.raises(RuntimeError, match="simulated state_dict serialization failure"):
        _run_once(second_json, tmp_path, output_dir)

    # 실패한 파일: 이전 실행의 바이트를 그대로 유지.
    assert state_dict_path.read_bytes() == preserved_state_dict_bytes

    # 먼저 게시된 형제: 트랜잭션 롤백 없음 -- 새 실행의 내용으로 이미 게시됨.
    assert load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME) == second_spec

    # The old manifest was invalidated before the first canonical replacement,
    # so it cannot falsely attest this intentionally mixed, failed-run bundle.
    assert not (output_dir / ARTIFACT_MANIFEST_FILENAME).exists()

    assert _helper_temp_files(output_dir) == []


def test_manifest_publication_failure_is_visible_and_leaves_no_stale_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed final manifest publication is not hidden or rolled back.

    Canonical artifacts remain per-file atomic, but an older valid manifest is
    removed before replacement and is never restored after this failure.
    """
    output_dir = tmp_path / "out"
    first_root = tmp_path / "first_ds"
    _make_two_class_dataset(first_root, ("ant", "bee"))
    _run_once(_write_model_json(tmp_path / "first", _spec(name="first")), first_root, output_dir)
    assert (output_dir / ARTIFACT_MANIFEST_FILENAME).is_file()

    second_root = tmp_path / "second_ds"
    _make_two_class_dataset(second_root, ("cat", "dog"))
    second_spec = _second_spec()

    def fail_manifest(_bundle_dir: Path) -> Path:
        raise OSError("simulated manifest publication failure")

    monkeypatch.setattr(imagefolder_workflow, "write_manifest", fail_manifest)
    with pytest.raises(OSError, match="simulated manifest publication failure"):
        _run_once(_write_model_json(tmp_path / "second", second_spec), second_root, output_dir)

    assert not (output_dir / ARTIFACT_MANIFEST_FILENAME).exists()
    assert load_model_spec(output_dir / _MODEL_DEFINITION_FILENAME) == second_spec
    assert load_class_mapping(output_dir / "class_mapping.json")["classes"] == ["cat", "dog"]
    load_state_dict(build_model(second_spec), output_dir / "best_model_state_dict.pt")
    assert _helper_temp_files(output_dir) == []


def test_manifest_invalidation_failure_prevents_any_canonical_replacement(
    tmp_path: Path
) -> None:
    """An unremovable manifest-shaped directory fails before artifact writes."""
    _make_standard_dataset(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    manifest_path = output_dir / ARTIFACT_MANIFEST_FILENAME
    manifest_path.mkdir()
    sentinel = b"old model bytes"
    (output_dir / _MODEL_DEFINITION_FILENAME).write_bytes(sentinel)

    with pytest.raises(OSError):
        _run_once(_write_model_json(tmp_path / "model", _spec()), tmp_path, output_dir)

    assert manifest_path.is_dir()
    assert (output_dir / _MODEL_DEFINITION_FILENAME).read_bytes() == sentinel


def _auto_split_request(tmp_path: Path, *, count: int = 8) -> ImageFolderWorkflowRequest:
    root = tmp_path / "class_root"
    _make_split(root, "", count_per_class=count)
    return ImageFolderWorkflowRequest(
        model_json_path=_write_model_json(tmp_path, _spec()), dataset_root=root,
        output_dir=tmp_path / "out", checkpoint_out=tmp_path / "checkpoints" / "run.pt",
        training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=0.01),
        export_torchscript=False, dataset_layout="auto_split",
        val_fraction=0.25, test_fraction=0.25, seed=SEED,
    )


def test_auto_split_real_workflow_resume_matches_continuous(tmp_path: Path) -> None:
    from dataclasses import replace

    request = _auto_split_request(tmp_path)
    first = run_imagefolder_training_workflow(request)
    metadata = load_imagefolder_resume_metadata(first.checkpoint_metadata_path)
    assert (metadata.train_size, metadata.val_size, metadata.test_size) == (8, 4, 4)
    assert (metadata.split_seed, metadata.split_val_fraction, metadata.split_test_fraction) == (SEED, 0.25, 0.25)
    verify_manifest(request.output_dir)
    resumed = run_imagefolder_training_workflow(replace(
        request, resume_from=request.checkpoint_out,
        output_dir=tmp_path / "resumed", checkpoint_out=tmp_path / "resumed.pt",
    ))
    continuous = run_imagefolder_training_workflow(replace(
        request, training_config=TrainingConfig(epochs=2, batch_size=2, learning_rate=0.01),
        output_dir=tmp_path / "continuous", checkpoint_out=tmp_path / "continuous.pt",
    ))
    assert resumed.history.train_losses == continuous.history.train_losses
    assert resumed.history.val_losses == continuous.history.val_losses
    a = load_training_checkpoint(resumed.checkpoint_path)
    b = load_training_checkpoint(continuous.checkpoint_path)
    assert all(torch.equal(a["model_state_dict"][key], b["model_state_dict"][key]) for key in a["model_state_dict"])
    verify_manifest(resumed.best_model_state_dict_path.parent)


@pytest.mark.parametrize("change", ["seed", "val_fraction", "test_fraction", "membership"])
def test_auto_split_resume_rejects_changed_identity_before_publication(tmp_path: Path, change: str) -> None:
    from dataclasses import replace

    request = _auto_split_request(tmp_path)
    run_imagefolder_training_workflow(request)
    kwargs = {"resume_from": request.checkpoint_out, "checkpoint_out": tmp_path / "new" / "run.pt",
              "output_dir": tmp_path / "new_out"}
    if change == "membership":
        old = request.dataset_root / "cat" / "0.png"
        old.rename(old.with_name("renamed.png"))
    else:
        kwargs[change] = SEED + 1 if change == "seed" else 0.26
    checkpoint_bytes = request.checkpoint_out.read_bytes()
    with pytest.raises(ValueError, match="cannot resume: checkpoint metadata field"):
        run_imagefolder_training_workflow(replace(request, **kwargs))
    assert not kwargs["output_dir"].exists()
    assert not kwargs["checkpoint_out"].parent.exists()
    assert request.checkpoint_out.read_bytes() == checkpoint_bytes


@pytest.mark.parametrize("problem", ["fraction", "seed", "small_class", "missing", "layout"])
def test_auto_split_validation_does_not_publish_or_train(tmp_path: Path, monkeypatch, problem: str) -> None:
    request = _auto_split_request(tmp_path, count=2 if problem == "small_class" else 8)
    if problem == "fraction":
        request.val_fraction = 0.9
    elif problem == "seed":
        request.seed = False
    elif problem == "missing":
        request.dataset_root = tmp_path / "missing"
    elif problem == "layout":
        request.dataset_layout = "automatic_typo"
    request.output_dir.mkdir()
    sentinel = request.output_dir / ARTIFACT_MANIFEST_FILENAME
    sentinel.write_bytes(b"previous bundle attestation")

    def forbidden_training(*args, **kwargs):
        pytest.fail("invalid split reached training")

    monkeypatch.setattr(imagefolder_workflow, "run_training", forbidden_training)
    with pytest.raises(ValueError):
        run_imagefolder_training_workflow(request)
    assert list(request.output_dir.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"previous bundle attestation"
    assert not request.checkpoint_out.parent.exists()


def test_prepared_layout_ignores_inactive_split_controls(tmp_path: Path, monkeypatch) -> None:
    _make_standard_dataset(tmp_path / "prepared")
    request = ImageFolderWorkflowRequest(
        model_json_path=_write_model_json(tmp_path, _spec()), dataset_root=tmp_path / "prepared",
        output_dir=tmp_path / "out", training_config=TrainingConfig(epochs=1, batch_size=2, learning_rate=0.01),
        export_torchscript=False, val_fraction=0.9, test_fraction=0.9,
    )

    def forbidden_auto(*args, **kwargs):
        pytest.fail("prepared default called auto splitter")

    monkeypatch.setattr(imagefolder_workflow, "make_imagefolder_auto_split_datasets", forbidden_auto)
    result = run_imagefolder_training_workflow(request)
    assert result.stop_reason == "completed"
    verify_manifest(request.output_dir)

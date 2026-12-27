"""training/torchvision_dataset.py의 ImageFolder(Phase 4D) 부분 테스트.

CIFAR-10과 달리 다운로드가 필요 없으므로, tmp_path에 PIL로 작은
train/val/test ImageFolder 구조를 직접 만들어 완전히 오프라인으로
검증한다 (네트워크 접근 없음).
"""
from __future__ import annotations

import inspect
import json
import math
import random
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from image_ai_studio.training.torchvision_dataset import (
    ImageFolderAutoSplit,
    load_class_mapping,
    make_imagefolder_auto_split_datasets,
    make_imagefolder_datasets,
    require_matching_num_classes,
    save_class_mapping,
)


def _make_split(root: Path, split: str, class_to_images: dict[str, int]) -> None:
    """root/split/<class>/*.png 구조를 만든다. class_to_images는
    클래스별로 만들 이미지 개수."""
    for class_name, count in class_to_images.items():
        class_dir = root / split / class_name
        class_dir.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (20, 20), color=(10 * i, 20, 30)).save(class_dir / f"{i}.png")


def _make_standard_dataset(root: Path) -> None:
    """train/val/test 전부 cat/dog 두 클래스로 동일하게 구성."""
    for split in ("train", "val", "test"):
        _make_split(root, split, {"cat": 2, "dog": 2})


def _make_class_root(root: Path, class_to_images: dict[str, int]) -> None:
    """root/<class_name>/*.png 구조를 만든다 (단일 class-root 레이아웃 --
    make_imagefolder_auto_split_datasets()가 다루는 구조로,
    root/train|val|test/<class_name>/*.png의 prepared 레이아웃과는
    완전히 다르다)."""
    for class_name, count in class_to_images.items():
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (20, 20), color=(10 * i, 20, 30)).save(class_dir / f"{i}.png")


# -- 1. 정상 ImageFolder 3 split 로딩 -----------------------------------------


def test_make_imagefolder_datasets_loads_all_three_splits(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)

    assert len(splits.train) == 4
    assert len(splits.val) == 4
    assert len(splits.test) == 4


# -- 2. class_to_idx 동일 -----------------------------------------------------


def test_make_imagefolder_datasets_returns_consistent_class_mapping(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)

    assert splits.classes == ["cat", "dog"]
    assert splits.class_to_idx == {"cat": 0, "dog": 1}


def test_make_imagefolder_datasets_returns_independent_copies_of_class_metadata(tmp_path: Path) -> None:
    """splits.classes/class_to_idx는 splits.train.classes/class_to_idx와
    값은 같지만 별개 객체여야 한다 -- 호출자가 splits.classes를 그
    자리에서 수정해도 splits.train(ImageFolder 인스턴스)의 내부
    metadata가 함께 바뀌면 안 된다."""
    _make_standard_dataset(tmp_path)

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)
    splits.classes.append("mutated")
    splits.class_to_idx["mutated"] = 99

    assert splits.train.classes == ["cat", "dog"]
    assert splits.train.class_to_idx == {"cat": 0, "dog": 1}


# -- 3. 클래스 불일치 시 실패 (val에 없는 클래스가 test에 있는 경우) -----------


def test_make_imagefolder_datasets_rejects_class_set_mismatch(tmp_path: Path) -> None:
    _make_split(tmp_path, "train", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "val", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "test", {"cat": 2})  # dog 누락

    with pytest.raises(ValueError, match="class mismatch"):
        make_imagefolder_datasets((3, 8, 8), tmp_path)


# -- 4. val 클래스 누락 시 실패 ------------------------------------------------


def test_make_imagefolder_datasets_rejects_missing_class_in_val(tmp_path: Path) -> None:
    _make_split(tmp_path, "train", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "val", {"cat": 2})  # dog 누락
    _make_split(tmp_path, "test", {"cat": 2, "dog": 2})

    with pytest.raises(ValueError, match=r"missing in 'val'.*dog"):
        make_imagefolder_datasets((3, 8, 8), tmp_path)


# -- 5. test 클래스 추가 시 실패 -----------------------------------------------


def test_make_imagefolder_datasets_rejects_extra_class_in_test(tmp_path: Path) -> None:
    _make_split(tmp_path, "train", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "val", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "test", {"cat": 2, "dog": 2, "bird": 2})  # bird 추가

    with pytest.raises(ValueError, match=r"extra in 'test'.*bird"):
        make_imagefolder_datasets((3, 8, 8), tmp_path)


# -- 6. ModelSpec output class 수 mismatch 검증 --------------------------------


def test_require_matching_num_classes_passes_when_equal() -> None:
    require_matching_num_classes(2, (2,))  # raise 없이 통과해야 함


def test_require_matching_num_classes_rejects_mismatched_count() -> None:
    with pytest.raises(ValueError, match=r"dataset has 2 classes but model output shape is \(10,\)"):
        require_matching_num_classes(2, (10,))


def test_require_matching_num_classes_rejects_non_1d_shape() -> None:
    with pytest.raises(ValueError, match="model output shape"):
        require_matching_num_classes(2, (2, 1, 1))


# -- 7. RGB input_shape 계약 --------------------------------------------------


def test_make_imagefolder_datasets_rejects_non_rgb_input_shape(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)

    with pytest.raises(ValueError, match="3-channel"):
        make_imagefolder_datasets((1, 8, 8), tmp_path)


def test_make_imagefolder_datasets_converts_non_rgb_source_images_to_3_channels(tmp_path: Path) -> None:
    """`_require_rgb_input_shape`는 ModelSpec.input_shape 계약만 검사한다
    (3채널이 아니면 거부) -- 원본 이미지 파일 자체의 PIL 모드는 검사하지
    않는다. 대신 torchvision.datasets.ImageFolder의 기본 loader(pil_loader)가
    모든 이미지를 `img.convert("RGB")`로 읽으므로, grayscale("L")/
    palette("P")/alpha("RGBA") 이미지를 넣어도 실제로는 항상 3채널
    텐서가 나온다. 이 동작은 이 프로젝트가 구현한 것이 아니라
    torchvision의 기본 동작이며, 이 테스트는 그 실제 계약을 고정한다."""
    for split in ("train", "val", "test"):
        class_dir = tmp_path / split / "cat"
        class_dir.mkdir(parents=True)
        Image.new("L", (20, 20), color=128).save(class_dir / "gray.png")
        Image.new("RGBA", (20, 20), color=(10, 20, 30, 255)).save(class_dir / "rgba.png")
        Image.new("P", (20, 20), color=1).save(class_dir / "palette.png")

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)

    for i in range(len(splits.train)):
        image, _ = splits.train[i]
        assert image.shape == (3, 8, 8)


# -- 8. transform 결과 shape/dtype --------------------------------------------


def test_make_imagefolder_datasets_applies_transform_shape_and_dtype(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)
    image, label = splits.train[0]

    assert image.shape == (3, 8, 8)
    assert image.dtype == torch.float32
    assert label in (0, 1)


# -- 9. dataset root/train/val/test 폴더 누락 시 명확한 에러 -------------------


def test_make_imagefolder_datasets_rejects_missing_split_directory(tmp_path: Path) -> None:
    _make_split(tmp_path, "train", {"cat": 2, "dog": 2})
    _make_split(tmp_path, "val", {"cat": 2, "dog": 2})
    # test/ 폴더 자체가 없음

    with pytest.raises(ValueError, match=r"missing required split directories.*test"):
        make_imagefolder_datasets((3, 8, 8), tmp_path)


def test_make_imagefolder_datasets_rejects_completely_missing_root(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"

    with pytest.raises(ValueError, match="missing required split directories"):
        make_imagefolder_datasets((3, 8, 8), missing_root)


# -- class mapping JSON 저장/로드 ----------------------------------------------


def test_save_and_load_class_mapping_round_trip(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)
    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)

    mapping_path = tmp_path / "classes.json"
    save_class_mapping(splits.classes, splits.class_to_idx, mapping_path)
    loaded = load_class_mapping(mapping_path)

    assert loaded["classes"] == splits.classes
    assert loaded["class_to_idx"] == splits.class_to_idx


def test_load_class_mapping_rejects_duplicate_class_names_without_class_to_idx(tmp_path: Path) -> None:
    """Phase 6B 마무리 라운드: `class_to_idx`가 없는 mapping은 기존
    검증(순서 일치 확인)이 아예 실행되지 않아 중복 class name을 걸러낼
    수 없었던 gap을 고정한다. inference가 `{class_name: probability}`
    dict를 만들 때 중복 이름이 있으면 앞선 확률이 조용히 덮어써지므로,
    artifact load 경계(`load_class_mapping()`)에서 이를 거부해야 한다."""
    mapping_path = tmp_path / "classes.json"
    mapping_path.write_text('{"classes": ["cat", "cat"]}', encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_class_mapping(mapping_path)


# -- 10. 네트워크 접근 없음 ----------------------------------------------------
#
# 위 테스트는 전부 tmp_path에 직접 만든 PNG 픽스처만 사용하고
# torchvision.datasets.CIFAR10을 전혀 참조하지 않는다 -- 이 파일이
# import하는 것은 make_imagefolder_datasets/require_matching_num_classes/
# save_class_mapping/load_class_mapping뿐이며, 이 중 어느 것도 네트워크
# 접근이 필요한 코드 경로를 갖지 않는다.


# -- Phase 8 checkpoint 2: atomic portable artifact writer migration --------
#
# save_class_mapping()은 이제 내부 원자적 primitive(training/artifact_io.py의
# atomic_write_text)를 통해 게시한다. 저장하는 결정론적 JSON payload/파일
# 이름/덮어쓰기 동작/서명/ordering, 그리고 load_class_mapping()의 검증
# 계약은 그대로여야 하고, 직렬화나 os.replace가 게시 이전에 실패하면 기존
# 파일이 바이트 단위로 보존되고 원래 예외가 그대로 전파되며 helper 임시
# 파일도 남지 않아야 한다. 전부 CPU 전용이며 tmp_path에 직접 만든
# 리스트/딕셔너리만 쓴다 -- 실제 학습/CUDA/네트워크/모델 서비스 호출 없음.

_CLASSES = ["airplane", "bird", "cat"]
_CLASS_TO_IDX = {"airplane": 0, "bird": 1, "cat": 2}


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_writes_same_deterministic_json_payload(tmp_path: Path) -> None:
    path = tmp_path / "classes.json"
    save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)

    expected = json.dumps(
        {"classes": _CLASSES, "class_to_idx": _CLASS_TO_IDX}, indent=2
    )
    assert path.read_bytes() == expected.encode("utf-8")
    assert list(tmp_path.iterdir()) == [path]  # helper 임시 파일 미잔존


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_round_trips_through_load_class_mapping(tmp_path: Path) -> None:
    path = tmp_path / "classes.json"
    save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)

    loaded = load_class_mapping(path)
    assert loaded["classes"] == _CLASSES
    assert loaded["class_to_idx"] == _CLASS_TO_IDX


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_preserves_class_order_for_loader_validation(tmp_path: Path) -> None:
    """save_class_mapping은 넘어온 리스트 순서를 그대로 직렬화하고,
    load_class_mapping의 order-consistency 검증은 그 순서를 그대로
    통과시킨다(migration으로 ordering 계약이 바뀌지 않음)."""
    classes = ["zebra", "ant", "moose"]
    class_to_idx = {"zebra": 0, "ant": 1, "moose": 2}
    path = tmp_path / "classes.json"
    save_class_mapping(classes, class_to_idx, path)

    assert json.loads(path.read_text(encoding="utf-8"))["classes"] == classes
    assert load_class_mapping(path)["class_to_idx"] == class_to_idx


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_repeated_write_replaces_with_latest_payload(tmp_path: Path) -> None:
    path = tmp_path / "classes.json"
    save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)

    newer_classes = ["dog", "frog"]
    newer_map = {"dog": 0, "frog": 1}
    save_class_mapping(newer_classes, newer_map, path)

    loaded = load_class_mapping(path)
    assert loaded["classes"] == newer_classes
    assert loaded["class_to_idx"] == newer_map
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_preserves_existing_file_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "classes.json"
    save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)
    original_bytes = path.read_bytes()

    def failing_replace(*args: object, **kwargs: object) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr("image_ai_studio.training.artifact_io.os.replace", failing_replace)

    with pytest.raises(OSError, match="cross-device link"):
        save_class_mapping(["new"], {"new": 0}, path)

    assert path.read_bytes() == original_bytes  # byte-for-byte 보존
    assert list(tmp_path.iterdir()) == [path]  # helper 임시 파일 미잔존
    assert load_class_mapping(path)["classes"] == _CLASSES


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_preserves_existing_file_on_serialization_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "classes.json"
    save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)
    original_bytes = path.read_bytes()

    def failing_dumps(*args: object, **kwargs: object) -> str:
        raise RuntimeError("serialization boom")

    monkeypatch.setattr(
        "image_ai_studio.training.torchvision_dataset.json.dumps", failing_dumps
    )

    with pytest.raises(RuntimeError, match="serialization boom"):
        save_class_mapping(["new"], {"new": 0}, path)

    assert path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_serialization_failure_without_existing_dest_leaves_dir_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "classes.json"

    def failing_replace(*args: object, **kwargs: object) -> None:
        raise OSError("nope")

    monkeypatch.setattr("image_ai_studio.training.artifact_io.os.replace", failing_replace)

    with pytest.raises(OSError, match="nope"):
        save_class_mapping(_CLASSES, _CLASS_TO_IDX, path)

    assert list(tmp_path.iterdir()) == []  # partial/temp 파일 미잔존


@pytest.mark.phase8_cp2_atomic_portable_artifact_writers
def test_save_class_mapping_signature_is_unchanged() -> None:
    params = list(inspect.signature(save_class_mapping).parameters)
    assert params == ["classes", "class_to_idx", "path"]


# -- Phase 16 CP1: make_imagefolder_auto_split_datasets() ---------------------
#
# 위 테스트들과 달리 이 구간은 root/<class_name>/*.png 형태의 단일
# class-root 레이아웃(_make_class_root)만 쓴다. make_imagefolder_datasets()
# (prepared train/val/test 레이아웃)의 기존 동작/테스트는 전혀 건드리지
# 않는다 -- 위 테스트들이 여전히 그대로 통과하는 것 자체가 "prepared
# 경로가 byte-for-byte 그대로"라는 계약의 증거다.

AUTO_SPLIT_INPUT_SHAPE = (3, 8, 8)


def _all_split_paths(split: Subset) -> list[str]:
    base = split.dataset
    root = Path(base.root)
    return sorted(Path(base.samples[i][0]).relative_to(root).as_posix() for i in split.indices)


def _class_counts(split: Subset) -> dict[str, int]:
    base = split.dataset
    idx_to_class = {index: name for name, index in base.class_to_idx.items()}
    counts: dict[str, int] = {}
    for i in split.indices:
        class_name = idx_to_class[base.samples[i][1]]
        counts[class_name] = counts.get(class_name, 0) + 1
    return counts


# -- determinism / disjointness / completeness --------------------------------


def test_make_imagefolder_auto_split_datasets_is_deterministic_for_same_inputs(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    splits_a = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=42
    )
    splits_b = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=42
    )

    assert _all_split_paths(splits_a.train) == _all_split_paths(splits_b.train)
    assert _all_split_paths(splits_a.val) == _all_split_paths(splits_b.val)
    assert _all_split_paths(splits_a.test) == _all_split_paths(splits_b.test)
    assert list(splits_a.train.indices) == list(splits_b.train.indices)
    assert list(splits_a.val.indices) == list(splits_b.val.indices)
    assert list(splits_a.test.indices) == list(splits_b.test.indices)


def test_make_imagefolder_auto_split_datasets_splits_are_disjoint_and_complete(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 9, "bird": 11})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.25, test_fraction=0.25, seed=7
    )

    train_set = set(splits.train.indices)
    val_set = set(splits.val.indices)
    test_set = set(splits.test.indices)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    total_samples = len(splits.train.dataset.samples)
    assert train_set | val_set | test_set == set(range(total_samples))
    assert len(train_set) + len(val_set) + len(test_set) == total_samples


def test_make_imagefolder_auto_split_datasets_is_class_stratified(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 20})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=1
    )

    train_counts = _class_counts(splits.train)
    val_counts = _class_counts(splits.val)
    test_counts = _class_counts(splits.test)

    # val/test per class = floor(n * fraction), remainder -> train
    assert val_counts == {"cat": 2, "dog": 4}
    assert test_counts == {"cat": 2, "dog": 4}
    assert train_counts == {"cat": 6, "dog": 12}


def test_make_imagefolder_auto_split_datasets_same_classes_and_mapping_across_splits(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=1
    )

    assert splits.classes == ["cat", "dog"]
    assert splits.class_to_idx == {"cat": 0, "dog": 1}
    assert splits.train.dataset is splits.val.dataset is splits.test.dataset


def test_make_imagefolder_auto_split_datasets_different_seeds_change_membership_not_counts(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    splits_a = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=1
    )
    splits_b = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=2
    )

    assert len(splits_a.train) == len(splits_b.train)
    assert len(splits_a.val) == len(splits_b.val)
    assert len(splits_a.test) == len(splits_b.test)
    assert _class_counts(splits_a.train) == _class_counts(splits_b.train)
    assert _class_counts(splits_a.val) == _class_counts(splits_b.val)
    assert _class_counts(splits_a.test) == _class_counts(splits_b.test)

    assert _all_split_paths(splits_a.train) != _all_split_paths(splits_b.train)


# -- rounding / boundary counts ------------------------------------------------


def test_make_imagefolder_auto_split_datasets_minimum_size_boundary(tmp_path: Path) -> None:
    """세 값 (val, test, train) 각각 최소 1개씩 나올 수 있는 딱 그
    경계값(n=3, floor(3*0.34)=1)에서 정확히 1/1/1로 나뉘어야 한다. 0.34를
    쓰는 이유: 1/3처럼 부동소수점 표현이 근사되는 값 대신, floor 경계가
    명확한 값으로 테스트를 부동소수점 반올림 우연에 의존하지 않게 한다."""
    _make_class_root(tmp_path, {"cat": 3})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.34, test_fraction=0.34, seed=0
    )

    assert len(splits.train) == 1
    assert len(splits.val) == 1
    assert len(splits.test) == 1


def test_make_imagefolder_auto_split_datasets_uneven_count_floors_val_and_test(tmp_path: Path) -> None:
    """n=7, val_fraction=0.3 -> floor(7*0.3)=2, test_fraction=0.3 ->
    floor(7*0.3)=2, train은 나머지 3."""
    _make_class_root(tmp_path, {"cat": 7})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.3, test_fraction=0.3, seed=0
    )

    assert len(splits.val) == 2
    assert len(splits.test) == 2
    assert len(splits.train) == 3


# -- invalid fractions ----------------------------------------------------------


@pytest.mark.parametrize(
    ("val_fraction", "test_fraction"),
    [
        (True, 0.2),  # bool
        (0.2, False),  # bool
        (math.nan, 0.2),
        (0.2, math.inf),
        (0.0, 0.2),  # val_fraction out of (0, 1)
        (1.0, 0.1),
        (0.2, 0.0),
        (0.2, 1.0),
        (-0.1, 0.2),
        (0.2, -0.1),
        (0.5, 0.5),  # sum == 1.0, no train share
        (0.7, 0.5),  # sum > 1.0
    ],
)
def test_make_imagefolder_auto_split_datasets_rejects_invalid_fractions(
    tmp_path: Path, val_fraction: object, test_fraction: object
) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    with pytest.raises(ValueError):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=val_fraction, test_fraction=test_fraction, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_bool_seed(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    with pytest.raises(ValueError, match="seed"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=True
        )


def test_make_imagefolder_auto_split_datasets_rejects_non_int_seed(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    with pytest.raises(ValueError, match="seed"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=1.5
        )


# -- too-small classes ----------------------------------------------------------


def test_make_imagefolder_auto_split_datasets_rejects_class_too_small_for_all_splits(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 2, "dog": 10})  # cat: n=2 -> val/test/train 중 하나는 0개

    with pytest.raises(ValueError, match="cat"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.34, test_fraction=0.34, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_empty_class_directory(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10})
    (tmp_path / "dog").mkdir()  # 빈 디렉터리

    with pytest.raises(ValueError, match="empty"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_accepts_images_in_nested_class_subdirectories(tmp_path: Path) -> None:
    """클래스 디렉터리 바로 아래가 아니라 하위 폴더 안에만 이미지가 있는
    레이아웃(root/cat/nested/deeper/*.png)도 정상적으로 discover되어야
    한다 -- torchvision ImageFolder 자체가 os.walk(followlinks=True)로
    재귀 탐색하므로, 이 API의 사전 검증(_require_valid_class_root)도
    직계 자식만 보고 이런 정상 레이아웃을 잘못 "빈 클래스"로 거부하면
    안 된다(회귀 테스트)."""
    for class_name, count in {"cat": 6, "dog": 6}.items():
        nested_dir = tmp_path / class_name / "nested" / "deeper"
        nested_dir.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (20, 20), color=(10 * i, 20, 30)).save(nested_dir / f"{i}.png")

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
    )

    assert len(splits.train) + len(splits.val) + len(splits.test) == 12
    assert splits.classes == ["cat", "dog"]


def test_make_imagefolder_auto_split_datasets_rejects_class_directory_with_only_empty_nested_subdirectory(
    tmp_path: Path,
) -> None:
    """하위 폴더는 있지만 그 안에도 파일이 전혀 없으면 여전히 빈 클래스로
    거부해야 한다 -- 재귀 검사로 바뀌었다고 해서 "파일이 어딘가 있어야
    한다"는 계약 자체가 느슨해지면 안 된다."""
    _make_class_root(tmp_path, {"cat": 10})
    (tmp_path / "dog" / "nested").mkdir(parents=True)  # 재귀적으로도 파일 없음

    with pytest.raises(ValueError, match="empty"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_no_class_subdirectories(tmp_path: Path) -> None:
    (tmp_path / "stray.png").write_bytes(b"not a real image")

    with pytest.raises(ValueError, match="class subdirector"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_missing_root(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"

    with pytest.raises(ValueError, match="does not exist"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, missing_root, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_file_as_root(tmp_path: Path) -> None:
    file_root = tmp_path / "not_a_dir.txt"
    file_root.write_text("nope", encoding="utf-8")

    with pytest.raises(ValueError, match="not a directory"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, file_root, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_unsupported_root_type(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="root"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, 12345, val_fraction=0.2, test_fraction=0.2, seed=0  # type: ignore[arg-type]
        )


def test_make_imagefolder_auto_split_datasets_rejects_non_rgb_input_shape(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    with pytest.raises(ValueError, match="3-channel"):
        make_imagefolder_auto_split_datasets(
            (1, 8, 8), tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
        )


# -- symlink rejection (플랫폼이 symlink를 지원하지 않으면 skip) ----------------


def _try_symlink(link: Path, target: Path) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        return False
    return True


def test_make_imagefolder_auto_split_datasets_rejects_symlinked_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real_root"
    _make_class_root(real_root, {"cat": 10, "dog": 10})
    symlink_root = tmp_path / "symlink_root"

    if not _try_symlink(symlink_root, real_root):
        pytest.skip("symlinks are not supported on this platform/permission level")

    with pytest.raises(ValueError, match="symlink"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, symlink_root, val_fraction=0.2, test_fraction=0.2, seed=0
        )


def test_make_imagefolder_auto_split_datasets_rejects_symlinked_class_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    real_class_dir = tmp_path / "real_dog"
    _make_class_root(root, {"cat": 10})
    _make_class_root(tmp_path, {"real_dog": 10})
    symlinked_class_dir = root / "dog"

    if not _try_symlink(symlinked_class_dir, real_class_dir):
        pytest.skip("symlinks are not supported on this platform/permission level")

    with pytest.raises(ValueError, match="symlink"):
        make_imagefolder_auto_split_datasets(
            AUTO_SPLIT_INPUT_SHAPE, root, val_fraction=0.2, test_fraction=0.2, seed=0
        )


# -- global RNG isolation --------------------------------------------------------


def test_make_imagefolder_auto_split_datasets_does_not_mutate_global_torch_rng_state(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    torch.manual_seed(1234)
    state_before = torch.get_rng_state().clone()

    make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=999
    )

    state_after = torch.get_rng_state()
    assert torch.equal(state_before, state_after)


def test_make_imagefolder_auto_split_datasets_does_not_consume_global_python_random_state(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    random.seed(1234)
    state_before = random.getstate()

    make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=999
    )

    state_after = random.getstate()
    assert state_before == state_after


def test_make_imagefolder_auto_split_datasets_ignores_global_torch_seed(tmp_path: Path) -> None:
    """전역 torch.manual_seed()를 다르게 걸어도(전역 RNG를 실제로
    소비/참조하지 않으므로) 같은 함수 seed 인자는 항상 같은 membership을
    낸다."""
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    torch.manual_seed(1)
    splits_a = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=999
    )
    torch.manual_seed(99999)
    splits_b = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=999
    )

    assert _all_split_paths(splits_a.train) == _all_split_paths(splits_b.train)


# -- DataLoader compatibility ----------------------------------------------------


def test_make_imagefolder_auto_split_datasets_works_with_dataloader(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=0
    )

    loader = DataLoader(splits.train, batch_size=2, shuffle=True)
    seen = 0
    for images, labels in loader:
        assert images.shape[1:] == (3, 8, 8)
        assert images.dtype == torch.float32
        seen += images.shape[0]
        assert all(label in (0, 1) for label in labels.tolist())
    assert seen == len(splits.train)


# -- return type / fields --------------------------------------------------------


def test_make_imagefolder_auto_split_datasets_returns_named_tuple_with_expected_fields(tmp_path: Path) -> None:
    _make_class_root(tmp_path, {"cat": 10, "dog": 10})

    splits = make_imagefolder_auto_split_datasets(
        AUTO_SPLIT_INPUT_SHAPE, tmp_path, val_fraction=0.2, test_fraction=0.2, seed=5
    )

    assert isinstance(splits, ImageFolderAutoSplit)
    assert splits.seed == 5
    assert splits.val_fraction == 0.2
    assert splits.test_fraction == 0.2


# -- prepared-layout compatibility (regression) ----------------------------------
#
# make_imagefolder_datasets()(prepared root/train, root/val, root/test)는
# 이 Phase에서 전혀 수정되지 않았다 -- 이 테스트는 그 사실을 이 파일
# 안에서도 명시적으로 한 번 더 고정한다 (자동 감지/재해석이 추가되지
# 않았다는 것과, 두 API가 서로 다른 함수라는 것 둘 다 확인).


def test_make_imagefolder_datasets_unaffected_by_auto_split_addition(tmp_path: Path) -> None:
    _make_standard_dataset(tmp_path)

    splits = make_imagefolder_datasets((3, 8, 8), tmp_path)

    assert len(splits.train) == 4
    assert len(splits.val) == 4
    assert len(splits.test) == 4
    assert splits.classes == ["cat", "dog"]

"""torchvision 데이터셋을 학습 파이프라인에 연결. Phase 4C(CIFAR-10)에서는
"torchvision Dataset 클래스 + root + ModelSpec.input_shape -> resize/
normalize된 Dataset"이라는 좁은 역할로 한정했고, Phase 4D는 그 역할을
그대로 유지한 채 두 번째 dataset(사용자가 준비한 `ImageFolder` 폴더)을
같은 모듈에 이어붙였다. dataset registry/factory는 이번 Phase에서도
만들지 않는다.

`training/dataset.py`(synthetic)와 역할이 다르다:
- dataset.py            -> offline/deterministic pytest, 학습 루프 자체 검증
- torchvision_dataset.py -> 실제 이미지 학습 E2E (네트워크 다운로드 발생 가능)

pytest는 이 모듈의 CIFAR10 관련 함수를 직접 호출하지 않는다 (오프라인
정책 유지) -- tests/training/test_torchvision_dataset.py는 network 없이
검증 가능한 부분(입력 검증, transform, limit_dataset, ImageFolder는
tmp_path 픽스처)만 다루고, CIFAR10 다운로드는
scripts/run_real_training_e2e.py에서만 일어난다.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10, ImageFolder

from image_ai_studio.training.artifact_io import atomic_write_text

NUM_CLASSES = 10
DEFAULT_VAL_FRACTION = 0.1  # 공식 train 50,000 -> train 45,000 / val 5,000

IMAGEFOLDER_SPLIT_NAMES = ("train", "val", "test")

# CIFAR-10 자체 통계로 튜닝한 값이 아니라, [0,1] 픽셀을 [-1,1]로 옮기는
# 범용 정규화다 -- 이 모듈이 특정 dataset 전용이 되지 않도록 의도적으로
# 단순하게 유지했다 (벤치마크 정확도가 아니라 경로 검증이 목적).
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)


def _require_rgb_input_shape(input_shape: tuple[int, int, int]) -> None:
    channels = input_shape[0]
    if channels != 3:
        raise ValueError(
            "real-image classification requires a 3-channel (RGB) "
            f"input_shape, got input_shape={tuple(input_shape)} (channels={channels})"
        )


def build_transform(input_shape: tuple[int, int, int]) -> transforms.Compose:
    """PIL Image -> ModelSpec.input_shape에 맞게 resize된 float32 Tensor ->
    정규화. augmentation은 포함하지 않는다 (Train/Validation/Test 전부
    동일한 deterministic transform)."""
    _, height, width = input_shape
    return transforms.Compose(
        [
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


def limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    """dataset 앞부분 limit개만 사용 (E2E를 빠르게 돌리기 위함). limit이
    None이거나 dataset 크기 이상이면 원본을 그대로 반환. 어떤 torchvision
    Dataset/Subset에도 동일하게 적용 가능해 CIFAR-10 전용이 아니다."""
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, range(limit))


def make_cifar10_train_val_datasets(
    input_shape: tuple[int, int, int],
    root: str | Path,
    seed: int,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    download: bool = True,
) -> tuple[Dataset, Dataset]:
    """CIFAR-10 공식 train split(50,000)을 고정 seed로 Train/Validation으로
    결정론적으로 분리한다. 공식 test split은 다루지 않는다 --
    make_cifar10_test_dataset()으로 명확히 분리해, Test가 실수로 학습/모델
    선택에 섞여 들어가지 않도록 한다."""
    _require_rgb_input_shape(input_shape)
    transform = build_transform(input_shape)

    full_train = CIFAR10(root=str(root), train=True, download=download, transform=transform)

    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size], generator=generator)
    return train_dataset, val_dataset


def make_cifar10_test_dataset(
    input_shape: tuple[int, int, int],
    root: str | Path,
    download: bool = True,
) -> Dataset:
    """CIFAR-10 공식 test split. best epoch 확정 후 딱 한 번, 최종 성능
    평가에만 사용해야 한다 -- best epoch 선택이나 학습 중 어떤 판단에도
    이 함수의 결과를 사용하면 안 된다."""
    _require_rgb_input_shape(input_shape)
    transform = build_transform(input_shape)
    return CIFAR10(root=str(root), train=False, download=download, transform=transform)


# -- Phase 4D: 사용자 제공 ImageFolder 폴더 -----------------------------------
#
# CIFAR-10과 달리 다운로드가 없고, "이미 train/val/test로 분리된 폴더
# 구조"만 지원한다 (자동 split은 이번 Phase 범위 밖). transform은 위
# build_transform()을 그대로 재사용해 Train/Validation/Test가 완전히
# 동일한 deterministic 전처리를 쓰도록 한다.


class ImageFolderSplits(NamedTuple):
    """make_imagefolder_datasets()의 반환값. 필드가 5개라 `train, val,
    test = splits`처럼 3개로 바로 언패킹하면 ValueError가 난다 -- 필요하면
    `train, val, test, *_ = splits`(나머지를 한 변수로 묶음)를 쓰거나,
    `splits.train`/`splits.classes`처럼 속성으로 접근한다. classes/
    class_to_idx는 저장(save_class_mapping)이나 ModelSpec 출력 shape
    검증(require_matching_num_classes)에 바로 쓸 수 있게 함께 담는다."""

    train: ImageFolder
    val: ImageFolder
    test: ImageFolder
    classes: list[str]
    class_to_idx: dict[str, int]


def _require_split_directories(root: str | Path) -> dict[str, Path]:
    """`root/train`, `root/val`, `root/test`가 모두 존재하는지 확인하고
    경로 dict를 반환. 하나라도 없으면 어떤 폴더가 없는지 명시한
    ValueError를 즉시 발생시킨다 (ImageFolder 자체의 불명확한 에러 대신)."""
    root = Path(root)
    split_dirs = {name: root / name for name in IMAGEFOLDER_SPLIT_NAMES}
    missing = [name for name, path in split_dirs.items() if not path.is_dir()]
    if missing:
        raise ValueError(
            f"ImageFolder dataset root is missing required split directories {missing} "
            f"under root={root} -- expected {root}/train, {root}/val, {root}/test "
            "(each containing one subdirectory per class)"
        )
    return split_dirs


def _require_matching_classes(
    train_dataset: ImageFolder, val_dataset: ImageFolder, test_dataset: ImageFolder
) -> None:
    """세 split의 class_to_idx가 완전히 동일한지 검증. 다르면 어느
    split에 어떤 클래스가 더 있거나 없는지 구체적으로 보여주는
    ValueError를 발생시킨다 -- 학습 시작 전에 실패해야 한다."""
    reference_name, reference = "train", train_dataset.class_to_idx
    for split_name, dataset in (("val", val_dataset), ("test", test_dataset)):
        other = dataset.class_to_idx
        if other == reference:
            continue

        missing = sorted(set(reference) - set(other))
        extra = sorted(set(other) - set(reference))
        detail_parts = []
        if missing:
            detail_parts.append(f"missing in '{split_name}': {missing}")
        if extra:
            detail_parts.append(f"extra in '{split_name}': {extra}")
        if not detail_parts:
            # 클래스 이름 집합은 같지만 index 배정이 다른 경우 (예: 커스텀 정렬)
            detail_parts.append(f"class_to_idx differs: '{reference_name}'={reference} vs '{split_name}'={other}")

        raise ValueError(
            "ImageFolder class mismatch between splits -- "
            f"'{reference_name}' classes={sorted(reference)} vs '{split_name}' classes={sorted(other)} "
            f"({'; '.join(detail_parts)})"
        )


def make_imagefolder_datasets(
    input_shape: tuple[int, int, int],
    root: str | Path,
) -> ImageFolderSplits:
    """사용자가 미리 Train/Validation/Test로 분리해 둔 `ImageFolder` 구조를
    읽어 기존 학습 파이프라인에 연결한다.

    요구되는 폴더 구조 (자동 split 없음, 각 split에 이미 클래스별
    하위 폴더가 있어야 함)::

        root/
            train/<class_name>/*.jpg
            val/<class_name>/*.jpg
            test/<class_name>/*.jpg

    세 split은 완전히 독립된 `ImageFolder` 인스턴스이므로, 클래스
    이름/개수가 하나라도 다르면(`_require_matching_classes`) 학습을
    시작하기 전에 ValueError로 실패한다.
    """
    _require_rgb_input_shape(input_shape)
    split_dirs = _require_split_directories(root)
    transform = build_transform(input_shape)

    train_dataset = ImageFolder(str(split_dirs["train"]), transform=transform)
    val_dataset = ImageFolder(str(split_dirs["val"]), transform=transform)
    test_dataset = ImageFolder(str(split_dirs["test"]), transform=transform)

    _require_matching_classes(train_dataset, val_dataset, test_dataset)

    return ImageFolderSplits(
        train=train_dataset,
        val=val_dataset,
        test=test_dataset,
        # train_dataset.classes/class_to_idx를 그대로 aliasing하지 않고 복사한다
        # -- 반환된 리스트/딕셔너리를 호출자가 그 자리에서 수정해도(정렬 등)
        # train_dataset(=splits.train)의 내부 metadata가 함께 바뀌지 않도록 한다.
        classes=list(train_dataset.classes),
        class_to_idx=dict(train_dataset.class_to_idx),
    )


def require_matching_num_classes(num_classes: int, final_shape: tuple[int, ...]) -> None:
    """dataset의 실제 클래스 수와 ModelSpec 최종 출력 shape가 일치하는지
    확인. CIFAR-10 E2E(run_real_training_e2e.py)처럼 클래스 수를 고정값
    (10)으로 검증하는 대신, ImageFolder처럼 클래스 수가 dataset마다
    달라지는 경우를 위한 일반화된 버전이다."""
    if len(final_shape) != 1 or final_shape[0] != num_classes:
        raise ValueError(f"dataset has {num_classes} classes but model output shape is {tuple(final_shape)}")


# -- Phase 16 CP1: 단일 class-root ImageFolder 자동 stratified split ----------
#
# make_imagefolder_datasets()(위)는 호출자가 이미 root/train, root/val,
# root/test로 나눠 둔 구조만 다룬다 (자동 감지/재해석 없음, 지금도 그대로
# 유지). 이 섹션은 그와 완전히 독립된 별도 API로, root 바로 아래에
# 클래스별 하위 폴더만 있는 "단일 class-root" 레이아웃
# (root/<class_name>/*.jpg)을 입력받아 class-stratified하게
# Train/Validation/Test로 결정론적으로 나눈다. 원본 이미지를 복사/이동/
# rename하지 않고, torchvision ImageFolder가 발견한 (path, class_index)
# 목록에서 Subset 인덱스만 계산한다.


class ImageFolderAutoSplit(NamedTuple):
    """make_imagefolder_auto_split_datasets()의 반환값. train/val/test는
    전부 *같은* 내부 ImageFolder 인스턴스를 감싼 Subset이므로
    classes/class_to_idx는 세 split이 항상 동일하다 (별도 일치성 검증이
    필요 없다 -- ImageFolderSplits와 달리 애초에 서로 다른 ImageFolder
    인스턴스를 만들지 않는다)."""

    train: Subset
    val: Subset
    test: Subset
    classes: list[str]
    class_to_idx: dict[str, int]
    seed: int
    val_fraction: float
    test_fraction: float


def _require_real_number(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool -- got {value!r}")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _require_fraction_in_open_unit_interval(value: object, name: str) -> float:
    value = _require_real_number(value, name)
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be within the open interval (0, 1), got {value!r}")
    return value


def _require_valid_split_fractions(val_fraction: object, test_fraction: object) -> tuple[float, float]:
    """val_fraction/test_fraction이 각각 (0, 1) 구간의 유한한 실수인지
    확인하고, 둘의 합이 1 이상이면(=train에 남는 몫이 없으면) 거부한다."""
    val_fraction = _require_fraction_in_open_unit_interval(val_fraction, "val_fraction")
    test_fraction = _require_fraction_in_open_unit_interval(test_fraction, "test_fraction")
    total = val_fraction + test_fraction
    if total >= 1.0:
        raise ValueError(
            "val_fraction + test_fraction must leave a positive training share -- "
            f"got val_fraction={val_fraction!r}, test_fraction={test_fraction!r} (sum={total!r} >= 1.0)"
        )
    return val_fraction, test_fraction


def _require_valid_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {type(seed).__name__}")
    return seed


def _require_supported_root_type(root: object) -> None:
    if not isinstance(root, (str, Path)):
        raise ValueError(f"root must be a str or Path, got {type(root).__name__}")


def _class_directory_has_any_file(directory: Path) -> bool:
    """directory 아래 어디에나(직계 자식뿐 아니라 임의 깊이의 하위
    디렉터리 포함) 파일이 하나라도 있는지 확인한다. torchvision
    ImageFolder(DatasetFolder.make_dataset)는 각 클래스 디렉터리를
    os.walk(..., followlinks=True)로 재귀 탐색하므로, 이미지가 클래스
    디렉터리 바로 아래가 아니라 하위 폴더 안에만 있는 레이아웃도 정상
    class로 취급한다 -- 이 검사도 동일한 재귀/symlink-follow 방식을 써서
    직계 자식만 보던 이전 구현이 그런 정상 레이아웃을 잘못 빈 클래스로
    거부하던 문제를 없앤다."""
    for _dirpath, _dirnames, filenames in os.walk(directory, followlinks=True):
        if filenames:
            return True
    return False


def _require_valid_class_root(root: str | Path) -> Path:
    """단일 class-root 레이아웃(root/<class_name>/*.jpg, 또는 클래스
    디렉터리 아래 임의 깊이의 하위 폴더에 이미지가 있는 레이아웃)의 최소
    요건을 ImageFolder를 생성하기 *전에* 검증한다 -- root나 클래스
    디렉터리 자체가 symlink면 거부(다른 위치의 데이터가 조용히 섞여
    들어가는 것을 방지), 재귀적으로도 파일이 전혀 없는 클래스 디렉터리는
    여기서 이름을 명시해 거부한다. 확장자가 유효하지 않아 생기는 빈
    클래스(예: 텍스트 파일만 있는 폴더)는 이 시점에는 알 수 없으므로
    ImageFolder 생성 이후 FileNotFoundError를 변환해 잡는다
    (make_imagefolder_auto_split_datasets 참고)."""
    root = Path(root)
    if not root.exists():
        raise ValueError(f"ImageFolder class root does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"ImageFolder class root is not a directory: {root}")
    if root.is_symlink():
        raise ValueError(f"ImageFolder class root must not be a symlink: {root}")

    class_dirs: list[Path] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        if entry.is_symlink():
            raise ValueError(f"ImageFolder class directory must not be a symlink: {entry}")
        class_dirs.append(entry)

    if not class_dirs:
        raise ValueError(f"ImageFolder class root contains no class subdirectories: {root}")

    for class_dir in class_dirs:
        if not _class_directory_has_any_file(class_dir):
            raise ValueError(f"ImageFolder class directory is empty: {class_dir}")

    return root


def _canonical_relative_path(root: Path, absolute_path: str) -> str:
    return Path(absolute_path).relative_to(root).as_posix()


def _require_class_split_counts(
    dataset: ImageFolder,
    per_class: dict[int, list[int]],
    val_fraction: float,
    test_fraction: float,
) -> dict[str, tuple[int, int, int]]:
    """클래스별 (train_count, val_count, test_count)을 결정론적으로
    계산한다 -- val_count = floor(n * val_fraction), test_count =
    floor(n * test_fraction), train_count = 나머지 전부(반올림 오차가
    전부 train으로 흡수됨). 세 값 중 하나라도 0이면(=그 클래스가 해당
    split에 단 하나도 못 들어가면) 어떤 클래스가 몇 개인지 명시한
    ValueError로 거부한다 -- 모든 클래스를 한 번에 검사하고, 이 검사가
    모두 끝난 뒤에만 seed로 permutation을 뽑는다
    (_stratified_split_indices)."""
    counts: dict[str, tuple[int, int, int]] = {}
    for class_name in dataset.classes:
        class_index = dataset.class_to_idx[class_name]
        n = len(per_class[class_index])
        val_count = int(n * val_fraction)
        test_count = int(n * test_fraction)
        train_count = n - val_count - test_count
        if val_count < 1 or test_count < 1 or train_count < 1:
            raise ValueError(
                f"class '{class_name}' has only {n} sample(s), not enough to contribute at least one "
                f"sample to each of train/val/test with val_fraction={val_fraction!r}, "
                f"test_fraction={test_fraction!r} "
                f"(would produce train={train_count}, val={val_count}, test={test_count})"
            )
        counts[class_name] = (train_count, val_count, test_count)
    return counts


def _stratified_split_indices(
    dataset: ImageFolder, val_fraction: float, test_fraction: float, seed: int
) -> tuple[list[int], list[int], list[int]]:
    """클래스별로 canonical 상대경로 순으로 정렬한 뒤, 전역 RNG를 건드리지
    않는 독립 torch.Generator로 클래스별 permutation을 뽑아
    train/val/test를 나눈다. 배정 순서는 항상 class_to_idx 순서(=클래스
    이름 알파벳 순)로 generator를 소비하므로 같은 seed는 항상 같은 결과를
    낸다. 각 split 내부 최종 순서는 다시 canonical 상대경로 순으로
    정렬해, membership이 바뀌어도(다른 seed) 순서 규칙 자체는 항상
    동일하게 유지한다."""
    root = Path(dataset.root)
    per_class: dict[int, list[int]] = {class_index: [] for class_index in dataset.class_to_idx.values()}
    for dataset_index, (_path, class_index) in enumerate(dataset.samples):
        per_class[class_index].append(dataset_index)
    for indices in per_class.values():
        indices.sort(key=lambda i: _canonical_relative_path(root, dataset.samples[i][0]))

    split_counts = _require_class_split_counts(dataset, per_class, val_fraction, test_fraction)

    generator = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for class_name in dataset.classes:
        class_index = dataset.class_to_idx[class_name]
        ordered = per_class[class_index]
        _train_count, val_count, test_count = split_counts[class_name]

        permutation = torch.randperm(len(ordered), generator=generator).tolist()
        permuted = [ordered[i] for i in permutation]

        val_indices.extend(permuted[:val_count])
        test_indices.extend(permuted[val_count : val_count + test_count])
        train_indices.extend(permuted[val_count + test_count :])

    def _sort_key(dataset_index: int) -> str:
        return _canonical_relative_path(root, dataset.samples[dataset_index][0])

    train_indices.sort(key=_sort_key)
    val_indices.sort(key=_sort_key)
    test_indices.sort(key=_sort_key)
    return train_indices, val_indices, test_indices


def make_imagefolder_auto_split_datasets(
    input_shape: tuple[int, int, int],
    root: str | Path,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> ImageFolderAutoSplit:
    """단일 class-root ImageFolder 레이아웃(root/<class_name>/*.jpg)을
    class-stratified하게 결정론적으로 Train/Validation/Test로 나눈다.
    root/train, root/val, root/test로 이미 나뉜 구조를 읽는
    make_imagefolder_datasets()와 달리, 이 함수는 그런 레이아웃을 자동
    감지하거나 재해석하지 않는다 -- 두 API는 서로 독립된 별도 진입점이며,
    make_imagefolder_datasets()의 동작은 이 함수의 추가로 전혀 바뀌지
    않는다.

    원본 이미지 파일은 전혀 복사/이동/rename/수정하지 않는다: 내부적으로
    단일 ImageFolder 인스턴스를 한 번만 만들고, train/val/test는 그
    인스턴스를 감싼 torch.utils.data.Subset(포함된 인덱스만 다름)이다.
    따라서 세 split은 항상 동일한 classes/class_to_idx를 공유하고,
    DataLoader에도 다른 torchvision Dataset/Subset과 동일하게 바로
    사용할 수 있다.

    배정은 클래스별로 canonical 상대경로 순 정렬 + 이 함수 호출마다
    새로 만들어지는 독립 torch.Generator(seed로 초기화)의 permutation으로
    결정되며, 전역 Python random이나 torch RNG state를 전혀 읽거나 쓰지
    않는다. 같은 (root, val_fraction, test_fraction, seed)는 항상 완전히
    같은 membership과 순서를 낸다; seed만 바꾸면 클래스별 개수(카운트)는
    그대로인 채 membership만 바뀐다.
    """
    _require_rgb_input_shape(input_shape)
    _require_supported_root_type(root)
    val_fraction, test_fraction = _require_valid_split_fractions(val_fraction, test_fraction)
    seed = _require_valid_seed(seed)
    root_path = _require_valid_class_root(root)

    transform = build_transform(input_shape)
    try:
        dataset = ImageFolder(str(root_path), transform=transform)
    except FileNotFoundError as exc:
        raise ValueError(
            f"ImageFolder class root has one or more classes with no valid image file under {root_path}: {exc}"
        ) from exc

    train_indices, val_indices, test_indices = _stratified_split_indices(dataset, val_fraction, test_fraction, seed)

    return ImageFolderAutoSplit(
        train=Subset(dataset, train_indices),
        val=Subset(dataset, val_indices),
        test=Subset(dataset, test_indices),
        classes=list(dataset.classes),
        class_to_idx=dict(dataset.class_to_idx),
        seed=seed,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )


def save_class_mapping(classes: list[str], class_to_idx: dict[str, int], path: str | Path) -> None:
    """class 이름 목록/매핑을 JSON으로 저장 (best model과 함께 inference에
    필요한 metadata -- 숫자 class index만으로는 실제 class 이름을 알 수
    없기 때문). 저장 형식은 history.py의 save_training_history()와 동일한
    표준 json 패턴을 따른다.

    직렬화 payload(``{"classes": [...], "class_to_idx": {...}}``의 결정론적
    ``json.dumps(..., indent=2)`` UTF-8 텍스트)와 파일 이름/덮어쓰기
    동작은 그대로다 -- 게시만 내부 원자적 primitive
    (``training/artifact_io.py``의 ``atomic_write_text``)를 거친다: 목적지와
    같은 디렉터리의 임시 파일에 쓴 뒤 ``os.replace()``로 교체하므로,
    직렬화나 교체가 실패하면 기존 파일이 바이트 단위로 보존되고 원래
    예외가 그대로 전파되며 helper 임시 파일도 남지 않는다."""
    payload = {"classes": list(classes), "class_to_idx": dict(class_to_idx)}
    atomic_write_text(json.dumps(payload, indent=2), path)


def _require_valid_class_mapping(data: object, path: Path) -> None:
    """`load_class_mapping()`의 최소 구조 검증(Phase 6A가 발견한 gap을
    Phase 6B에서 메운다 -- inference가 이 함수를 재사용하게 되므로,
    손상되거나 수동 작성된 class_mapping.json이 inference 내부 어딘가
    에서 불명확한 KeyError/TypeError를 내는 대신 여기서 명확한
    ValueError로 즉시 거부되게 한다). `save_class_mapping()`이 실제로
    저장하는 정상 파일(`classes`가 비어있지 않은 문자열 list, 이름이
    전부 유일함, `class_to_idx`가 `classes`의 순서와 정확히 일치)은
    언제나 이 검증을 통과하므로 기존 training/E2E behavior는 전혀
    바뀌지 않는다.

    class name uniqueness(Phase 6B 마무리 라운드)도 여기서 검증한다 --
    inference가 `{class_name: probability}` 형태의 dict를 만들 때
    (`inference/single_image_inference.py`) 중복된 class name이 있으면
    앞선 확률이 조용히 덮어써져 결과 의미가 깨진다. `class_to_idx`가
    없는 mapping은 기존 검증(아래)이 이 중복을 걸러내지 못했으므로,
    `class_to_idx` 유무와 무관하게 항상 확인한다."""
    if not isinstance(data, dict) or "classes" not in data:
        raise ValueError(f"{path}: class mapping JSON must be an object with a 'classes' key")
    classes = data["classes"]
    if not isinstance(classes, list) or len(classes) == 0:
        raise ValueError(f"{path}: 'classes' must be a non-empty list, got {classes!r}")
    if not all(isinstance(name, str) for name in classes):
        raise ValueError(f"{path}: every element of 'classes' must be a string, got {classes!r}")
    if len(set(classes)) != len(classes):
        raise ValueError(f"{path}: 'classes' must contain unique class names, got {classes!r}")
    class_to_idx = data.get("class_to_idx")
    if class_to_idx is not None:
        expected = {name: index for index, name in enumerate(classes)}
        if not isinstance(class_to_idx, dict) or class_to_idx != expected:
            raise ValueError(
                f"{path}: 'class_to_idx' does not match 'classes' order -- "
                f"expected {expected}, got {class_to_idx!r}"
            )


def load_class_mapping(path: str | Path) -> dict[str, object]:
    """save_class_mapping()으로 저장한 JSON을 읽어
    `{"classes": [...], "class_to_idx": {...}}` 형태로 반환한다.
    최소 구조 검증은 `_require_valid_class_mapping()` 참고."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    _require_valid_class_mapping(data, path)
    return data

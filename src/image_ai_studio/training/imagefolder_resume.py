"""ImageFolder 학습 CLI(scripts/run_imagefolder_training_e2e.py)의 resume
전용 metadata. Phase 4F의 core checkpoint(training/checkpoint.py)는
dataset-agnostic하게 유지하고, "이 checkpoint를 지금의 ModelSpec/ImageFolder
dataset으로 이어서 학습해도 되는가"라는 ImageFolder 전용 질문은 이 모듈이
별도 JSON 사이드카(<checkpoint>.meta.json)로 답한다 (docs/
phase4g_imagefolder_resume_design.md 참고).

checkpoint.py의 CHECKPOINT_FORMAT_VERSION과는 독립적인
METADATA_FORMAT_VERSION을 쓴다 -- 두 포맷은 서로 다른 이유로 바뀔 수 있는
독립된 개념이라 하나로 묶지 않는다.

Phase 16 CP1: METADATA_FORMAT_VERSION 1 -> 2. make_imagefolder_auto_split_datasets()
(torchvision_dataset.py)로 만든 split은 seed/val_fraction/test_fraction이
바뀌어도 우연히 동일한 카운트/membership을 낼 수 있어(예: n=10일 때
val_fraction 0.20과 0.21은 둘 다 floor(10*x)=2로 같은 카운트를 만든다),
기존 train/val/test_files_hash만으로는 그 변경을 항상 감지하지 못한다.
그래서 split_seed/split_val_fraction/split_test_fraction 세 필드를
추가했다 -- prepared-layout ImageFolderSplits(make_imagefolder_datasets)는
이 개념이 없으므로 항상 None이고, require_compatible_imagefolder_resume_metadata()는
saved/current 양쪽 다 None이면(=prepared-layout) 기존과 동일하게
동작한다. 버전 1로 저장된 기존 metadata 파일은 이 세 필드가 아예 없으므로
load 시 None으로 채워 하위호환을 유지한다(로드는 버전 1/2 둘 다 지원,
저장은 항상 현재 버전).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from image_ai_studio.model_definition.serialization import model_spec_to_dict
from image_ai_studio.model_definition.specs import ModelSpec
from image_ai_studio.training.torchvision_dataset import ImageFolderAutoSplit, ImageFolderSplits

METADATA_FORMAT_VERSION = 2
_SUPPORTED_METADATA_VERSIONS = (1, 2)

_REQUIRED_METADATA_FIELDS = (
    "metadata_version",
    "model_spec_hash",
    "class_to_idx",
    "train_size",
    "val_size",
    "test_size",
    "train_files_hash",
    "val_files_hash",
    "test_files_hash",
)

# 버전 2에서 추가된 필드 -- 버전 1 파일에는 없을 수 있으므로 _REQUIRED_METADATA_FIELDS에는
# 넣지 않고, load 시 data.get(name)으로 없으면 None을 채운다 (하위호환).
_OPTIONAL_SPLIT_PARAM_FIELDS = ("split_seed", "split_val_fraction", "split_test_fraction")


@dataclass
class ImageFolderResumeMetadata:
    """checkpoint 저장 시점의 ModelSpec/ImageFolder dataset 신원 정보.
    require_compatible_imagefolder_resume_metadata()가 resume 시점의
    현재 metadata와 이 값을 비교한다.

    split_seed/split_val_fraction/split_test_fraction은 Phase 16 CP1 자동
    split(make_imagefolder_auto_split_datasets)에서만 의미가 있다 --
    prepared-layout ImageFolderSplits(make_imagefolder_datasets)에서는
    항상 None이다."""

    metadata_version: int
    model_spec_hash: str
    class_to_idx: dict[str, int]
    train_size: int
    val_size: int
    test_size: int
    train_files_hash: str
    val_files_hash: str
    test_files_hash: str
    split_seed: int | None = None
    split_val_fraction: float | None = None
    split_test_fraction: float | None = None


def hash_model_spec(model_spec: ModelSpec) -> str:
    """ModelSpec의 canonical JSON(model_spec_to_dict() 재사용, 키 정렬,
    공백 없음)을 SHA-256 해시한다. model_spec_to_dict()는 layer 구조/파라미터만
    담고 파일 경로 정보를 포함하지 않으므로, model-json 파일을 옮기거나
    이름을 바꿔도 내용이 같으면 같은 해시가 나온다."""
    canonical = json.dumps(
        model_spec_to_dict(model_spec),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_imagefolder_root_and_samples(dataset: ImageFolder | Subset) -> tuple[Path, list[tuple[str, int]]]:
    """dataset이 prepared-layout ImageFolder(make_imagefolder_datasets)든
    Phase 16 자동 split이 만든 Subset(ImageFolder)
    (make_imagefolder_auto_split_datasets)든 상관없이 (root, 실제로 이
    dataset에 포함된 (절대경로, class_index) 목록)을 반환한다. Subset인
    경우 dataset.indices로 골라진 샘플만 가져오므로, 해시는 항상 "이
    split에 실제로 들어있는 샘플"만 반영하고 밑에 깔린 전체 ImageFolder
    크기나 Subset 객체 identity와는 무관하다."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        if not isinstance(base, ImageFolder):
            raise TypeError(f"expected Subset wrapping an ImageFolder, got Subset wrapping {type(base).__name__}")
        samples = [base.samples[index] for index in dataset.indices]
        return Path(base.root), samples
    if isinstance(dataset, ImageFolder):
        return Path(dataset.root), list(dataset.samples)
    raise TypeError(f"expected ImageFolder or Subset(ImageFolder), got {type(dataset).__name__}")


def _hash_imagefolder_files(dataset: ImageFolder | Subset) -> str:
    """dataset에 실제로 포함된 (절대경로, class_idx) 목록(prepared
    ImageFolder는 dataset.samples 전체, 자동 split Subset은 dataset.indices로
    골라진 부분집합만 -- _resolve_imagefolder_root_and_samples() 참고)으로부터
    {path, class_index} canonical JSON을 만들어 SHA-256 해시한다. 경로는
    root 기준 상대경로 + '/' 정규화(as_posix) -- 데이터셋을 다른
    머신/디렉터리로 옮겨도 절대경로 차이로 오탐하지 않기 위함. 이미지
    내용 자체는 해싱하지 않는다 (비용 문제로 의도적으로 제외, 같은
    경로에서 파일 내용만 바뀌는 경우는 탐지하지 못하는 것이 알려진 한계)."""
    root, samples = _resolve_imagefolder_root_and_samples(dataset)
    entries = [
        {"path": Path(path).relative_to(root).as_posix(), "class_index": class_index}
        for path, class_index in samples
    ]
    entries.sort(key=lambda item: (item["path"], item["class_index"]))

    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_imagefolder_resume_metadata(
    model_spec: ModelSpec, splits: ImageFolderSplits | ImageFolderAutoSplit
) -> ImageFolderResumeMetadata:
    """현재 ModelSpec/ImageFolder splits로부터 metadata를 만든다. 신규
    학습(checkpoint 저장 시점)과 resume(호환성 검증 시점) 양쪽에서 같은
    함수로 "현재 상태"를 계산해 대칭성을 유지한다.

    splits는 prepared-layout ImageFolderSplits(make_imagefolder_datasets)
    또는 Phase 16 자동 split ImageFolderAutoSplit
    (make_imagefolder_auto_split_datasets) 둘 다 받을 수 있다 -- 둘 다
    train/val/test/class_to_idx 필드를 갖고, train_files_hash 등은
    _hash_imagefolder_files()가 각 split에 실제로 포함된 샘플만 해싱한다.

    ImageFolderAutoSplit에만 있는 seed/val_fraction/test_fraction은
    getattr(..., None)으로 duck-typing해 split_seed/split_val_fraction/
    split_test_fraction에 그대로 옮겨 담는다 -- 이 필드들이 필요한 이유:
    같은 클래스 크기에서 서로 다른 val_fraction/test_fraction이 floor
    계산 후 우연히 같은 카운트를 낼 수 있고(예: n=10일 때 0.20과 0.21이
    둘 다 2), 그 경우 seed가 같으면 membership과 파일 해시까지 완전히
    같아질 수 있다. 그런 경우에도 파라미터 자체가 달라졌다는 사실은
    이 필드들로 감지된다. prepared-layout ImageFolderSplits는 이 개념이
    없으므로 세 필드 모두 항상 None이다."""
    return ImageFolderResumeMetadata(
        metadata_version=METADATA_FORMAT_VERSION,
        model_spec_hash=hash_model_spec(model_spec),
        class_to_idx=dict(splits.class_to_idx),
        train_size=len(splits.train),
        val_size=len(splits.val),
        test_size=len(splits.test),
        train_files_hash=_hash_imagefolder_files(splits.train),
        val_files_hash=_hash_imagefolder_files(splits.val),
        test_files_hash=_hash_imagefolder_files(splits.test),
        split_seed=getattr(splits, "seed", None),
        split_val_fraction=getattr(splits, "val_fraction", None),
        split_test_fraction=getattr(splits, "test_fraction", None),
    )


def _atomic_write_text(text: str, path: Path) -> None:
    """text를 path에 원자적으로 쓴다(Phase 4J, docs/
    phase4j_epoch_checkpoint_design.md §7-2) -- checkpoint.py의
    _atomic_torch_save()와 같은 계약(목적지와 같은 디렉터리에 임시
    파일 생성 -> flush()/os.fsync() -> os.replace(), 실패 시 목적지
    보존, 정리 실패가 원래 예외를 가리지 않음)을 텍스트 파일에 대해
    수행한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_imagefolder_resume_metadata(metadata: ImageFolderResumeMetadata, path: str | Path) -> None:
    """metadata를 JSON 파일로 저장. 상위 디렉터리 자동 생성. 저장은
    원자적이다(§7-2) -- 예외가 나면 기존 파일은 전혀 바뀌지 않는다."""
    path = Path(path)
    _atomic_write_text(json.dumps(asdict(metadata), indent=2), path)


def load_imagefolder_resume_metadata(path: str | Path) -> ImageFolderResumeMetadata:
    """save_imagefolder_resume_metadata()로 저장한 JSON을 로드한다. 필수
    필드가 없거나 metadata_version이 지원 범위(1, 2) 밖이면 명확한
    ValueError를 낸다. 버전 1 파일(Phase 16 CP1 이전에 저장된 파일)에는
    split_seed/split_val_fraction/split_test_fraction 키가 없을 수 있으므로,
    없으면 None으로 채워 하위호환을 유지한다."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(
            f"{path} does not exist -- ImageFolder resume requires a metadata sidecar file "
            "next to the checkpoint (see metadata_path_for_checkpoint())"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: metadata JSON must be an object, got {type(data).__name__}")

    missing = [name for name in _REQUIRED_METADATA_FIELDS if name not in data]
    if missing:
        raise ValueError(f"{path}: metadata is missing required field(s): {missing}")

    if data["metadata_version"] not in _SUPPORTED_METADATA_VERSIONS:
        raise ValueError(
            f"{path} has unsupported metadata_version={data['metadata_version']!r} "
            f"(expected one of {_SUPPORTED_METADATA_VERSIONS})"
        )

    core = {name: data[name] for name in _REQUIRED_METADATA_FIELDS}
    split_params = {name: data.get(name) for name in _OPTIONAL_SPLIT_PARAM_FIELDS}
    return ImageFolderResumeMetadata(**core, **split_params)


def require_compatible_imagefolder_resume_metadata(
    saved: ImageFolderResumeMetadata, current: ImageFolderResumeMetadata
) -> None:
    """checkpoint 저장 시점의 metadata(saved)와 지금 resume하려는 시점의
    metadata(current)가 ModelSpec/dataset 관점에서 호환되는지 확인한다.
    metadata_version은 load_imagefolder_resume_metadata()가 이미 검사하므로
    여기서는 다시 보지 않는다. 불일치하는 첫 필드에서 구체적인 값을 보여주는
    ValueError를 낸다.

    split_seed/split_val_fraction/split_test_fraction도 비교 대상이다 --
    같은 클래스 크기에서 서로 다른 fraction이 floor 계산 후 우연히 같은
    카운트/membership/파일 해시를 낼 수 있으므로(build_imagefolder_resume_metadata()
    docstring 참고), 파일 해시만으로는 그런 파라미터 변경을 항상 감지하지
    못한다. prepared-layout metadata는 saved/current 둘 다 이 세 필드가
    None이라 이 비교가 항상 그대로 통과하고 기존 동작이 바뀌지 않는다."""
    for field_name in (
        "model_spec_hash",
        "class_to_idx",
        "train_size",
        "val_size",
        "test_size",
        "train_files_hash",
        "val_files_hash",
        "test_files_hash",
        "split_seed",
        "split_val_fraction",
        "split_test_fraction",
    ):
        saved_value = getattr(saved, field_name)
        current_value = getattr(current, field_name)
        if saved_value != current_value:
            raise ValueError(
                f"cannot resume: checkpoint metadata field '{field_name}' does not match the current "
                f"ModelSpec/dataset -- saved={saved_value!r}, current={current_value!r}"
            )


def metadata_path_for_checkpoint(checkpoint_path: str | Path) -> Path:
    """checkpoint 파일 경로로부터 metadata sidecar 경로를 유도한다 (예:
    checkpoint.pt -> checkpoint.pt.meta.json). 기존 파일명을 자르거나
    바꾸지 않고 항상 뒤에 ".meta.json"만 붙인다 (Path.with_suffix()는
    마지막 확장자를 교체해버려 점이 여러 개인 파일명에서 의도와 다르게
    동작할 수 있어 쓰지 않는다). 저장/로드 양쪽이 반드시 이 함수 하나만
    거치도록 해서 경로 유도 규칙이 두 곳에서 따로 구현되어 어긋나는 것을
    막는다."""
    path = Path(checkpoint_path)
    return path.parent / f"{path.name}.meta.json"

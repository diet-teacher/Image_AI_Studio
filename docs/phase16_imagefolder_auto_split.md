# Phase 16 — ImageFolder 자동 Train/Validation/Test 분할

## 사용법과 기본값

MainWindow의 Training 탭에서 Model JSON, Dataset root, Output directory를
선택하고 Dataset layout을 `auto_split`으로 바꾼다. 입력은 다음처럼
train/val/test 디렉터리 없이 클래스별 이미지가 있는 로컬 폴더다.

```text
dataset/
  cat/0.png ... 7.png
  dog/0.png ... 7.png
```

Validation/Test fraction은 각각 기본 0.2이며 학습 비율은 나머지다.
CPU device, 1 epoch, 작은 batch로 먼저 실행할 수 있다. Output과 checkpoint는
dataset 바깥에 두어 클래스 탐색과 섞이지 않도록 한다. 준비된 데이터는
기본 `prepared` 모드를 그대로 사용한다: `root/train/<class>`,
`root/val/<class>`, `root/test/<class>`. 이 모드에서는 fraction 값이 비활성이다.
기존 CLI는 prepared 레이아웃을 유지한다. 자동 분할은 GUI와 기존
`ImageFolderWorkflowRequest(dataset_layout="auto_split", ...)` 경로로 사용한다.

Seed는 기존 Training 기본값 20260730을 사용하며 GUI는 0부터 2,147,483,647까지
입력받는다. domain은 bool이 아닌 int를 요구하지만 torch generator가 허용하는
정수 범위를 별도로 선검증하지는 않는다. 서로 다른 torch 버전·환경까지
membership이나 학습 tensor의 동일성을 보장하는 규격은 아니다.

## 결정론적 분할과 validation

클래스 이름 순서와 canonical 상대 파일 경로 순서로 입력을 정렬한다.
로컬 torch Generator에 seed를 넣어 클래스마다 permutation을 생성한다.
클래스별 n개에서 `floor(n * val_fraction)`개를 validation에, 다음
`floor(n * test_fraction)`개를 test에, 나머지를 train에 배정한다.
각 subset의 최종 순서도 canonical 경로 순서로 정리한다. 원본 파일을
이동·복사하지 않으며 세 Subset은 하나의 ImageFolder와 class mapping을 공유한다.

비율은 bool을 제외한 유한 실수로 각각 0보다 크고 1보다 작아야 하며
합은 1 미만이어야 한다. 모든 클래스가 세 split에 최소 한 장씩 있어야 한다.
예를 들어 클래스당 8장, 0.25/0.25이면 각각 train 4, val 2, test 2장이다.
없는 root, 작은 클래스, 유효하지 않은 split은 성공으로 취급하지 않는다.
ModelSpec의 출력 클래스 수와 dataset 클래스 수의 기존 검증도 유지한다.
root와 직접 class 디렉터리 symlink는 거부한다. 내부 하위 폴더는
ImageFolder의 followlinks 동작을 따르므로 재귀적인 symlink 격리를 보장하지 않는다.

## 실행·실패·Stop 및 cleanup

GUI request 조립은 가벼운 값 검증만 수행한다. controller의 token 준비 후
Qt worker/QThread에서 dataset 탐색과 준비를 한 번 수행한다. 준비 결과를
학습 workflow에 전달해 다시 scan하지 않는다. 실행 중 입력은 비활성이고
epoch 진행률이 표시된다. 성공·실패 후 thread.finished에서 참조가 정리되고
재실행 및 pending close가 가능해진다. GUI thread의 blocking wait나 강제
terminate를 사용하는 계약이 아니다.

탐색 자체에는 중간 cancellation이 없다. 준비 중 Stop은 남은 scan이 반환될
때까지 지연될 수 있다. 준비 전후 및 마지막 학습 전 cancellation 확인에
걸리면 학습과 산출물 게시를 시작하지 않는다. 마지막 확인을 지난 Stop은
기존 학습 epoch 경계에서 적용되므로 한 epoch가 실행되고 산출물이 생길 수
있다. 즉시 중단이나 항상 무산출물을 보장하지 않는다.

잘못된 비율은 request 단계에서 실패한다. 없는 dataset 등 파일시스템 오류는
worker에서 실패한다. 화면의 간결한 오류와 details를 확인하고 값/경로를
바꿔 다시 Start하면 오류·진행 상태가 초기화된다. 기존 inference cancellation,
preview, Model Designer handoff 및 prepared 학습 계약을 바꾸지 않는다.

## checkpoint/resume와 portable artifacts

Checkpoint와 ImageFolder metadata sidecar를 함께 보존한다. 같은 모델,
class mapping, 상대 경로/label membership, seed 및 fraction으로 resume하면
기존 epoch 경계 복원이 적용된다. 변경된 seed, fraction 또는 파일 membership은
학습/새 output 게시 전에 호환성 오류로 거부한다. fraction이 바뀌었지만 floor
결과의 개수가 같아도 identity 변경이다. 기존 prepared metadata와의 호환 경로는
유지한다. Dataset 이미지 내용의 해시는 아니므로 동일 경로의 이미지 바이트만
바꾼 것은 이 resume identity로 탐지하지 않는다.

학습은 기존 `model_definition.json`, `best_model_state_dict.pt`,
`class_mapping.json`과 history/test 결과를 게시한다. `artifact_manifest.json`은
고정 순서의 canonical 세 파일 이름·크기·SHA-256을 기록하며 마지막에 게시된다.
각 파일 교체의 atomicity이지 디렉터리 전체 transaction/rollback이 아니다.
체크섬은 인증·서명·출처 증명이 아니며 manifest와 파일을 함께 바꾸는 공격을
막지 못한다. canonical bundle의 기존 단일 이미지 추론은 manifest가 있으면
역직렬화 전에 검증하고, 없는 legacy bundle은 기존 호환 경로를 따른다.

## 자동 검증과 수동 확인

`tests/gui/test_imagefolder_auto_split_integration.py`는 qtbot으로 실제
MainWindow → TrainingPage → controller → Qt worker → workflow를 실행한다.
두 클래스의 작은 로컬 이미지와 작은 Flatten/Linear 모델, CPU 1 epoch를
사용한다. 가짜 backend나 가짜 training result를 사용하지 않는다.

- 실제 splitter를 그대로 호출하는 관찰 wrapper로 GUI 밖 thread, run당 1회
  준비, seed/fraction 전달, disjoint/complete stratification, 반복 membership을 확인한다.
- 실제 학습 progress/cleanup, 클래스 mapping, 테스트 코드가 직접 계산한
  manifest 크기·SHA-256 및 실제 canonical bundle 단일 이미지 추론을 확인한다.
- 입력 오류 수정/재실행, unchanged checkpoint resume, seed/fraction/membership
  변경 거부, prepared layout을 독립 테스트로 검증한다.
- CP1·CP2 domain/application/GUI 회귀와 기존 TrainingPage CPU integration을
  함께 실행한다. 임의 sleep, busy loop, screenshot이나 정확도 임계값에 의존하지 않는다.

수동 확인 절차(자동 수행 완료를 의미하지 않음): Training 탭에서 위 작은
class-root로 실행해 epoch/result를 확인하고, 없는 경로를 입력해 오류 후
원래 경로로 재실행한다. 큰 데이터 탐색 중 Stop은 즉시 완료되지 않을 수
있음을 확인한다. Checkpoint를 지정해 저장 후 같은 데이터로 resume하고
seed를 바꾸면 거부되는지 확인한다.

## 비범위 및 검증 범위 예외

augmentation, 파일 복사 도구, multi-label/group-aware stratification,
dataset 내용 해싱, 네트워크 dataset/download, CUDA 필수 실행은 추가하지 않는다.
이 검증은 CPU 작은 fixture의 기능 계약 검증이며 대규모 성능·학습 정확도
보장이나 환경 간 bitwise 재현성 인증이 아니다.

기존 `test_training_page_integration.py`의 cleanup helper는 thread 참조가
None이면 이미 정리된 것으로 취급하도록 명시적 사용자 승인 아래 최소 수정한다.
남아 있는 실행 중 thread는 통과시키지 않으며 삭제된 Qt 객체의 RuntimeError
처리는 유지한다. 범위는 **manifest 13개 + 명시적 예외 1개**다. manifest나
scope 검사는 변경하지 않았으며, 이후 verifier에는 이 예외와 실제 diff를
함께 제공해야 한다. 이는 정적 발견의 복구이지 사전 pytest 실패 재현 기록이 아니다.

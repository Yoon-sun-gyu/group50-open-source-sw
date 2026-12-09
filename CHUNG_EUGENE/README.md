# Seat Occupancy Detection with YOLOv8

COCO 사전학습 YOLOv8 모델로 이미지 속 좌석(chair, couch, bench)과 사람(person)을 검출하고, 각 좌석에 사람이 앉아 있는지 판정하는 프로젝트입니다.

## How it works

1. YOLOv8n(COCO 80 classes)으로 `person`과 `chair` / `couch` / `bench`를 검출합니다.
2. 좌석마다 사람 bbox와 겹치는 정도를 계산합니다.
   - 겹침 비율 = 교집합 넓이 / 좌석 bbox 넓이
   - 사람 bbox가 좌석보다 커서 IoU가 낮게 나오므로, IoU 대신 좌석 넓이 기준 비율을 씁니다.
3. 아래 세 조건을 모두 만족하면 **Occupied**, 아니면 **Empty**로 표시합니다.
   - 겹침 비율 ≥ `--occ` (기본 0.3)
   - 사람 bbox 높이 < 좌석 bbox 높이 × 2.5 → 의자 뒤에 **서 있는** 전신 인물 제외
   - 사람 bbox 하단이 좌석 bbox 중앙보다 아래 → 몸이 좌석 높이까지 내려와 있음
   - 좌석 하단과 사람 하단의 간격 < 좌석 높이 × 0.35 → 카메라 가까이 있는 **앞쪽 빈 의자** 제외

   아래 표는 시상식 사진(`result_ceremony.jpg`) 기준입니다.

   | 버전 | 판정 규칙 | 결과 (15석) | 오판 원인 |
   |---|---|---|---|
   | v1 | 겹침 비율만 | 7석 점유 | 무대에 서 있는 사람이 앞 의자와 겹침 |
   | v2 | + 높이 비율, 하단 위치 | 3석 점유 | 앉은 사람 **앞에 있는** 빈 의자가 겹침 |
   | v3 | + 하단 간격 | **2석 점유 (정답)** | - |
4. 화면 맨 아래(하위 15%)에 윗부분만 걸친 물체는 컵·상자 등을 의자로 오인한 경우가 많아 좌석에서 제외합니다.
5. 어두운 사진은 `--bright` 옵션으로 **감마 보정 + CLAHE**(LAB의 L 채널 국소 대비 향상)를 적용한 뒤 검출합니다.
6. 결과 이미지에 좌석 상태와 전체 / 점유 / 빈 좌석 수를 그려서 저장합니다.

| 색상 | 의미 |
|---|---|
| 빨강 | 점유된 좌석 (Occupied) |
| 초록 | 빈 좌석 (Empty) |
| 파랑 | 검출된 사람 |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python seat_occupancy.py --image input.jpg --out result.jpg
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--image` | (필수) | 입력 이미지 경로 |
| `--out` | `result.jpg` | 결과 이미지 저장 경로 |
| `--conf` | `0.25` | 검출 confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |
| `--occ` | `0.3` | 점유 판정 겹침 비율 기준 |
| `--bright` | `0` | 어두운 사진 보정 감마값 (예: `1.8`). 0이면 보정 안 함 |

첫 실행 때 `yolov8n.pt` 가중치를 자동으로 다운로드합니다.

## Result

### 1) 어두운 카페 사진 (`--bright 1.8`)
```bash
python seat_occupancy.py --image cafe.jpg --out result.jpg --bright 1.8
```
![result](result.jpg)

| 밝기 보정 | 검출 좌석 수 |
|---|---|
| 없음 | 8 |
| 감마 1.8 + CLAHE | 9 (하단 오검출 2개 제거 후 7) |

빈 카페라 7석 모두 Empty로 판정했고, 서 있는 직원은 좌석과 겹치지 않아 점유로 잡히지 않았습니다.

### 2) 시상식 사진
![result_ceremony](result_ceremony.jpg)

## Limitations

- 깊이 정보 없이 2D bbox의 크기와 위치로 추정하므로, 의자 바로 옆에 서 있는 사람은 여전히 오판될 수 있습니다.
- 한 사람이 인접한 두 의자와 모두 겹치면 두 좌석 모두 점유로 판정될 수 있습니다.
- `person`만 보기 때문에 가방 등 소지품만 올려둔 자리는 빈 좌석으로 판정됩니다.
- 사람이 의자를 완전히 가리면 의자가 검출되지 않아 좌석 수에서 빠질 수 있습니다.

## Tech Stack

- Python, OpenCV
- Ultralytics YOLOv8 (COCO pretrained)

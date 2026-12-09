"""
Seat Occupancy Detection (YOLOv8 + COCO pretrained)
- person / chair / couch / bench 검출 후, 사람 bbox와 좌석 bbox의 겹침으로 점유 여부 판정
Usage:
    pip install ultralytics opencv-python
    python seat_occupancy.py --image classroom.jpg
"""
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

SEAT_CLASSES = {"chair", "couch", "bench"}
PERSON = "person"


def overlap_ratio(seat, person):
    """좌석 면적 대비 교집합 비율 (IoU보다 좌석 점유 판정에 적합)"""
    x1, y1 = max(seat[0], person[0]), max(seat[1], person[1])
    x2, y2 = min(seat[2], person[2]), min(seat[3], person[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    seat_area = (seat[2] - seat[0]) * (seat[3] - seat[1])
    return inter / seat_area if seat_area > 0 else 0.0


def is_sitting(seat, person, occ_th, max_h_ratio=2.5, max_gap_ratio=0.35):
    """
    겹침만으로는 오판이 생기므로 조건을 추가:
    1) 사람 bbox 높이가 좌석 높이의 max_h_ratio배 미만 (의자 뒤에 서 있는 전신 제외)
    2) 사람 bbox 하단이 좌석 bbox 중앙보다 아래 (앉으면 몸이 좌석 높이까지 내려옴)
    3) 좌석 하단과 사람 하단의 간격이 좌석 높이의 max_gap_ratio배 미만
       (카메라 가까이 있는 빈 의자는 화면에서 사람보다 훨씬 아래까지 내려오므로 제외)
    """
    seat_h = seat[3] - seat[1]
    person_h = person[3] - person[1]
    gap = seat[3] - person[3]
    return (overlap_ratio(seat, person) >= occ_th
            and person_h < max_h_ratio * seat_h
            and person[3] > (seat[1] + seat[3]) / 2
            and gap < max_gap_ratio * seat_h)


def enhance(img, gamma=1.8):
    """어두운 사진 보정: 감마 보정 + CLAHE(L 채널 국소 대비 향상)"""
    table = np.array([((i / 255.0) ** (1 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    img = cv2.LUT(img, table)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="result.jpg")
    ap.add_argument("--conf", type=float, default=0.25)   # confidence threshold
    ap.add_argument("--iou", type=float, default=0.45)    # NMS IoU threshold
    ap.add_argument("--occ", type=float, default=0.3)     # 점유 판정 겹침 기준
    ap.add_argument("--bright", type=float, default=0,
                    help="어두운 사진 보정 감마값 (예: 1.8). 0이면 보정 안 함")
    args = ap.parse_args()

    model = YOLO("yolov8n.pt")  # 첫 실행 시 자동 다운로드
    img = cv2.imread(args.image)
    if args.bright > 0:
        img = enhance(img, args.bright)
    res = model(img, conf=args.conf, iou=args.iou, verbose=False)[0]

    seats, persons = [], []
    for box, cls in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist()):
        name = model.names[int(cls)]
        if name in SEAT_CLASSES:
            # 화면 맨 아래에 위쪽 일부만 걸친 물체(컵, 상자 등)는 의자로 오인되기 쉬워 제외
            if box[1] > 0.85 * img.shape[0]:
                continue
            seats.append(box)
        elif name == PERSON:
            persons.append(box)

    # 이미지 크기에 비례한 선 두께 / 글자 크기
    scale = max(img.shape[:2]) / 1000
    thick = max(2, int(2 * scale))
    fs = 0.6 * scale

    occupied = 0
    for s in seats:
        is_occ = any(is_sitting(s, p, args.occ) for p in persons)
        occupied += is_occ
        color = (0, 0, 255) if is_occ else (0, 200, 0)
        label = "Occupied" if is_occ else "Empty"
        x1, y1, x2, y2 = map(int, s)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        cv2.putText(img, label, (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, thick)

    for p in persons:
        x1, y1, x2, y2 = map(int, p)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 150, 0), max(1, thick // 2))

    summary = f"Seats: {len(seats)} | Occupied: {occupied} | Empty: {len(seats) - occupied}"
    (tw, th), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, thick)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 24), (0, 0, 0), -1)
    cv2.putText(img, summary, (10, th + 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, (255, 255, 255), thick)

    cv2.imwrite(args.out, img)
    print(summary, "->", args.out)


if __name__ == "__main__":
    main()

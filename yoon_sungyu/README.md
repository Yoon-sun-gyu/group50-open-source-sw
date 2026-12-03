# YOLOv3 Object Detection and Counting

OpenCV와 YOLOv3를 사용하여 사진 속 객체를 탐지하고,
탐지된 객체의 종류와 개수를 확인하는 프로그램입니다.

## 기능

- 사진 속 객체 탐지
- 객체 이름과 confidence 표시
- 객체별 개수 출력
- 전체 객체 수 출력
- 결과 이미지 저장
- 탐지 결과 CSV 저장

## 파일 구성

```text
yoon_sungyu/
├─ main.py
├─ download_models.py
├─ requirements.txt
├─ README.md
├─ image/
├─ model/
└─ result/
```

## 사용 패키지

- Python
- OpenCV 4.10.0.84
- NumPy
- YOLOv3

## 실행 방법

```bash
python -m pip install -r requirements.txt
```

YOLOv3 모델 파일이 없으면 다음 파일을 실행합니다.

```bash
python download_models.py
```

사용할 사진을 `image/input.jpg`로 넣은 뒤 실행합니다.

```bash
python main.py
```

실행이 끝나면 아래 파일이 생성됩니다.

```text
result/result.jpg
result/detections.csv
```

## 참고 자료

- OpenCV Documentation  
  https://docs.opencv.org/
- YOLO: Real-Time Object Detection  
  https://pjreddie.com/darknet/yolo/
- Darknet GitHub  
  https://github.com/pjreddie/darknet
- 오픈소스SW Lab 14 YOLOv3 실습 코드


# Shape Detection using OpenCV

## 1. 프로젝트 개요

OpenCV를 활용하여 일상생활에서 직접 촬영한 이미지 속
원형 및 타원 형태의 물체와 직선을 검출하는 프로그램이다.

커피잔의 입구, 콘센트 구멍, 빨대 등을 검출 대상으로 하며,
검출 결과를 원본 이미지와 비교하여 시각적으로 확인할 수 있다.

## 2. 주요 기능

- 이미지 불러오기 및 크기 조절
- Grayscale 변환
- Gaussian Blur를 이용한 잡음 제거
- Canny Edge Detection을 이용한 경계선 검출
- fitEllipse를 이용한 타원 검출
- Hough Transform을 이용한 직선 검출
- 중복 검출 및 불필요한 도형 필터링
- 검출 개수 출력
- 검출 결과 시각화 및 이미지 저장

## 3. 사용 환경 및 라이브러리

- Python: 3.11.18
- OpenCV: 5.1.0
- NumPy: 2.4.6
- Matplotlib: 3.11.2
- IDE: Visual Studio Code

## 4. 설치 방법

필요한 라이브러리를 설치한다.

```bash
pip install -r requirements.txt
```

## 5. 실행 방법

choi_youngju 폴더에서 다음 명령어를 실행한다.

```bash
python main.py
```

## 6. 프로젝트 파일 구성

- main.py: 이미지 전처리, 타원 검출 및 결과 시각화
- line_detector.py: 직선 검출을 위한 Custom Module
- requirements.txt: 필요한 패키지 및 버전
- images/: 입력 이미지
- results/: 검출 결과 이미지

## 7. 실행 결과

- 타원 검출: 4개
- 직선 검출: 1개
- 초록색: 검출된 타원
- 빨간색: 검출된 직선

### 원본 이미지

![Original Image](images/sample.jpg)

### 검출 결과

![Detection Result](results/detection_result.jpg)

### 원본 및 검출 결과 비교

![Comparison](results/comparison.png)

## 8. 한계점 및 개선 방향

현재 검출 조건은 예제 이미지에 맞추어 설정되어 있다.
촬영 각도, 조명, 배경 및 물체의 크기에 따라
검출 정확도가 달라질 수 있다.

향후 다양한 이미지에 적용할 수 있도록 검출 조건을
개선하고 사용자 설정 기능을 추가할 수 있다.

## 9. 참고 자료

- Open Source SW 강의자료
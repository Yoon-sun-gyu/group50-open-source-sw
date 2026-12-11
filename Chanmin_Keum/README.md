# 🇰🇷 한국어 텍스트 감정 분석기 (Korean Text Sentiment Analyzer)

## 1. 프로젝트 개요
* **작성자:** 금찬민 (Chanmin Keum)
* **설명:** Hugging Face의 `Transformers` 라이브러리와 한국어 사전학습 감정 분석 모델을 활용하여, 사용자가 입력한 한국어 문장(리뷰, 댓글, 일상 문장 등)의 긍정/부정 여부와 신뢰도(%)를 분석하고 직관적인 웹 UI로 보여주는 오픈소스 소프트웨어입니다.
* **구조 특징:** 모델 로드 및 후처리 로직을 담당하는 커스텀 모듈(`analyzer.py`)과 사용자 인터페이스를 담당하는 메인 앱(`app.py`)을 분리하여 모듈화했습니다.

## 2. 데모 실행 화면
![Demo Screenshot](./demo.png)

## 3. 사용한 패키지 및 버전
아래 명령어를 통해 필요한 패키지를 한 번에 설치할 수 있습니다.
```bash
pip install -r requirements.txt
```
* `transformers` (>= 4.40.0)
* `torch` (>= 2.2.0)
* `gradio` (>= 4.25.0)

## 4. 실행 방법
1. 본 디렉토리(`Chanmin_Keum`)로 이동합니다.
2. 위 안내된 필수 패키지를 설치합니다.
3. 아래 명령어를 실행한 뒤 터미널에 출력되는 로컬 URL(`http://127.0.0.1:7860`)로 접속합니다.
```bash
python app.py
```

## 5. 참고 자료 (References)
* Hugging Face Transformers Documentation: https://huggingface.co/docs/transformers
* Pre-trained Model (`matthewburke/korean_sentiment`): https://huggingface.co/matthewburke/korean_sentiment
* Gradio Interface Documentation: https://www.gradio.app/docs
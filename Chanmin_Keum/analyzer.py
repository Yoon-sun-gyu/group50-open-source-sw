from transformers import pipeline


class KoreanSentimentAnalyzer:

  def __init__(self, model_name="matthewburke/korean_sentiment"):
    # Hugging Face 한국어 감정 분석 파이프라인 로드
    self.classifier = pipeline(
        "sentiment-analysis", model=model_name, tokenizer=model_name
    )

  def analyze(self, text: str) -> dict:
    if not text or not text.strip():
      return {
          "label": "입력 없음",
          "confidence": 0.0,
          "comment": "분석할 한국어 문장을 입력해 주세요.",
      }

    result = self.classifier(text)[0]
    raw_label = result["label"]
    score = round(result["score"] * 100, 2)

    # 모델 출력 라벨(LABEL_1: 긍정, LABEL_0: 부정)을 직관적인 한국어로 변환
    if raw_label in ["LABEL_1", "1", "positive", "긍정"]:
      sentiment = "긍정 (Positive) 😊"
      comment = (
          "전반적으로 긍정적이고 밝은 뉘앙스가 담긴 문장입니다."
          if score >= 80
          else "약간 긍정적인 뉘앙스가 느껴지는 문장입니다."
      )
    else:
      sentiment = "부정 (Negative) 😞"
      comment = (
          "강한 부정적 감정이나 불만이 드러나는 문장입니다."
          if score >= 80
          else "다소 부정적이거나 아쉬움이 담긴 문장입니다."
      )

    return {"label": sentiment, "confidence": score, "comment": comment}
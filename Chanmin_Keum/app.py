from analyzer import KoreanSentimentAnalyzer
import gradio as gr

# 커스텀 분석기 객체 생성
engine = KoreanSentimentAnalyzer()


def run_sentiment_app(user_text):
  res = engine.analyze(user_text)
  return res["label"], f"{res['confidence']}%", res["comment"]


# Gradio 웹 UI 구성
demo = gr.Interface(
    fn=run_sentiment_app,
    inputs=gr.Textbox(
        lines=4,
        placeholder=(
            "감정을 분석할 한국어 문장이나 리뷰를 입력하세요. (예: 오늘 강의 내용이"
            " 정말 유익하고 재미있었어요!)"
        ),
        label="분석할 한국어 텍스트",
    ),
    outputs=[
        gr.Textbox(label="감정 판별 결과"),
        gr.Textbox(label="AI 확신도 (Confidence)"),
        gr.Textbox(label="분석 코멘트"),
    ],
    title="🇰🇷 한국어 텍스트 감정 분석기 (Korean Sentiment Analyzer)",
    description=(
        "Hugging Face Transformers 기반 한국어 사전학습 모델을 활용한 실시간"
        " 문장 감정 분석 프로젝트입니다."
    ),
    examples=[
        [
            "배송도 엄청 빠르고 상품 퀄리티도 기대 이상이라 너무 만족합니다!"
        ],
        ["기대하고 봤는데 스토리가 너무 지루하고 시간 아까웠어요."],
        ["그냥 무난한 편인데 가격 대비 엄청 특별하진 않네요."],
    ],
)

if __name__ == "__main__":
  demo.launch()
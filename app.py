"""Run after training: python app.py"""
from pathlib import Path
import joblib
import gradio as gr

path = Path(__file__).resolve().parent / "models" / "sentiment_pipeline.joblib"
if not path.exists():
    raise FileNotFoundError("Train first: python train.py")
model = joblib.load(path)  # Load trusted, locally trained models only.

def classify(review):
    if not review or not review.strip():
        return {"Negative": 0.5, "Positive": 0.5}
    scores = model.predict_proba([review])[0]
    return {"Negative": float(scores[0]), "Positive": float(scores[1])}

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=5, label="Movie review"),
    outputs=gr.Label(num_top_classes=2, label="Sentiment"),
    title="Movie Review Sentiment Analysis",
    description="TF-IDF + Machine Learning. Prediction confidence is not calibrated.",
    examples=[["A moving story and excellent acting."], ["A dull plot and disappointing ending."]]
)
if __name__ == "__main__":
    demo.launch()

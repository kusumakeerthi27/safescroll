from pathlib import Path
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from preprocess import clean_text

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "safescroll_model.pkl"
model = joblib.load(MODEL_PATH)
sia = SentimentIntensityAnalyzer()

def analyze(text):
    """Returns (label, confidence, sentiment_score)."""
    clean = clean_text(text)
    if not clean:
        return "not_cyberbullying", 0.0, 0.0
    probs = model.predict_proba([clean])[0]
    label = model.classes_[probs.argmax()]
    sentiment = sia.polarity_scores(text)["compound"]   # -1 (negative) to +1 (positive)
    return label, float(probs.max()), float(sentiment)

if __name__ == "__main__":
    for t in ["You are so stupid and nobody likes you", "Have a great day!"]:
        print(t, "->", analyze(t))
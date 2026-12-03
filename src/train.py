import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score
from preprocess import clean_text

# 1. Load and clean
df = pd.read_csv("data/cyberbullying_tweets.csv").drop_duplicates()
df["clean"] = df["tweet_text"].apply(clean_text)
df = df[df["clean"].str.len() > 0]

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["cyberbullying_type"],
    test_size=0.2, random_state=42, stratify=df["cyberbullying_type"]
)

# 3. Compare a few models (for your README results table)
candidates = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(class_weight="balanced"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
}
for name, clf in candidates.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    score = f1_score(y_test, pipe.predict(X_test), average="macro")
    print(f"{name}: macro F1 = {score:.3f}")

# 4. Final model: Logistic Regression (gives probabilities for the app)
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
model.fit(X_train, y_train)
preds = model.predict(X_test)

print(classification_report(y_test, preds))

# 5. Save confusion matrix image
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=150)

# 6. Save model
joblib.dump(model, "models/safescroll_model.pkl")
print("Model saved.")
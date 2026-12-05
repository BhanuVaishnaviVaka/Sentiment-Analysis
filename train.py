"""Train IMDb movie-review sentiment classifiers and evaluate a held-out test split."""
import argparse
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MODELS = BASE / "models"

def get_data(max_reviews=None):
    dataset = load_dataset("stanfordnlp/imdb")
    train = pd.DataFrame({"text": dataset["train"]["text"], "label": dataset["train"]["label"]})
    test = pd.DataFrame({"text": dataset["test"]["text"], "label": dataset["test"]["label"]})
    if max_reviews is not None:
        n_test = min(max(1000, max_reviews // 5), len(test))
        train, _ = train_test_split(train, train_size=max_reviews, stratify=train["label"], random_state=42)
        test, _ = train_test_split(test, train_size=n_test, stratify=test["label"], random_state=42)
    return train.reset_index(drop=True), test.reset_index(drop=True)

def make_model(kind):
    classifier = (LogisticRegression(C=2.0, max_iter=1000, random_state=42)
                  if kind == "Logistic Regression" else MultinomialNB(alpha=1.0))
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                                  min_df=2, strip_accents="unicode", sublinear_tf=True)),
        ("classifier", classifier),
    ])

def main(max_reviews=None):
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    train, test = get_data(max_reviews)
    x_train, x_val, y_train, y_val = train_test_split(
        train["text"], train["label"], test_size=0.2,
        random_state=42, stratify=train["label"]
    )
    scores = []
    for name in ["Logistic Regression", "Multinomial Naive Bayes"]:
        model = make_model(name)
        model.fit(x_train, y_train)
        scores.append({"model": name, "validation_accuracy": accuracy_score(y_val, model.predict(x_val))})
    comparison = pd.DataFrame(scores).sort_values("validation_accuracy", ascending=False)
    comparison.to_csv(RESULTS / "validation_comparison.csv", index=False)
    selected = str(comparison.iloc[0]["model"])
    best = make_model(selected)
    best.fit(train["text"], train["label"])
    predicted = best.predict(test["text"])
    positive_prob = best.predict_proba(test["text"])[:, 1]
    acc = accuracy_score(test["label"], predicted)
    report = classification_report(test["label"], predicted,
                                   labels=[0, 1], target_names=["negative", "positive"],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(RESULTS / "classification_report.csv")
    with (RESULTS / "metrics.json").open("w") as file:
        json.dump({"selected_model": selected, "test_accuracy": acc, "test_count": len(test)}, file, indent=2)
    pd.DataFrame({"review": test["text"], "actual": test["label"], "predicted": predicted,
                  "positive_probability": positive_prob}).to_csv(RESULTS / "prediction_logs.csv", index=False)
    matrix = confusion_matrix(test["label"], predicted, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=["Negative", "Positive"]).plot(cmap="Blues")
    plt.title("Held-out IMDb test confusion matrix")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=180)
    plt.close()
    plt.figure(figsize=(7, 4))
    plt.bar(comparison["model"], comparison["validation_accuracy"])
    plt.ylabel("Validation accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison.png", dpi=180)
    plt.close()
    joblib.dump(best, MODELS / "sentiment_pipeline.joblib")
    print("Selected model:", selected)
    print("Held-out test accuracy:", acc)
    print(classification_report(test["label"], predicted,
                                target_names=["negative", "positive"], zero_division=0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-reviews", type=int, default=None)
    args = parser.parse_args()
    if args.max_reviews is not None and not 1000 <= args.max_reviews <= 25000:
        parser.error("--max-reviews must be between 1000 and 25000")
    main(args.max_reviews)

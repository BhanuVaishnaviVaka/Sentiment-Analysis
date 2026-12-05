# Movie Review Sentiment Analysis (CodeNova Task 2)

End-to-end **binary sentiment classification** using the [IMDb movie reviews dataset](https://huggingface.co/datasets/stanfordnlp/imdb), TF-IDF, Logistic Regression, and Multinomial Naive Bayes.

## Notebook
Open `Sentiment_Analysis.ipynb` in Google Colab and run each cell from top to bottom. The notebook includes dataset exploration, a train/validation split, model comparison, held-out test evaluation, visualizations, prediction examples, and an interactive Gradio demo.

## Reusable scripts
```bash
pip install -r requirements.txt
python train.py
python app.py
```
Use `python train.py --max-reviews 20000` for a smaller balanced dataset sample.

## Methodology
1. Load IMDb's official 25,000-review training and test splits.
2. Reserve 20% of the training split as a stratified validation set.
3. Fit TF-IDF unigram/bigram features inside an ML pipeline (no validation/test vocabulary leakage).
4. Compare Logistic Regression and Multinomial Naive Bayes on validation accuracy.
5. Select the best model, refit it on all 25,000 training reviews, and evaluate it on the untouched 25,000-review test split.
6. Export a classification report, confusion matrix, predictions, model-comparison chart, and a reusable model.
7. Launch a simple Gradio sentiment classifier.

## Generated artifacts
After running training:
- `models/sentiment_pipeline.joblib`
- `results/validation_comparison.csv`
- `results/metrics.json`
- `results/classification_report.csv`
- `results/confusion_matrix.png`
- `results/model_comparison.png`
- `results/prediction_logs.csv`

Generated artifacts are intentionally excluded from Git until training runs. **No accuracy scores are reported without execution.**

## Limitations
This project is trained on **movie reviews** and predicts negative versus positive, not neutral sentiment. Domain shift, sarcasm and nuanced reviews can affect predictions. Returned model probabilities are not guarantees of correctness. Only load trusted `joblib` files.

## Tools
Python, NumPy, pandas, scikit-learn, TF-IDF, Hugging Face Datasets, Matplotlib, Gradio, joblib.

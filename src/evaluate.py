import pandas as pd
from joblib import load
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import DATA_PATH
from preprocessing import load_data, stratified_split


def evaluate_classifier(model, X_test, y_test, name: str):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    summary = {
        "model": name,
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    return {
        "summary": summary,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
    }


def compare_models(fitted_models: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, model in fitted_models.items():
        rows.append(evaluate_classifier(model, X_test, y_test, name)["summary"])
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = stratified_split(df)

    print("Loading trained models...")
    models = {
        "logistic_regression": load("../models/logistic_regression.joblib"),
        "random_forest": load("../models/random_forest.joblib")
    }

    print("Evaluating models...")
    results = compare_models(models, X_test, y_test)
    print(results)

    print("\nBest model detailed report:")
    best_model_name = results.iloc[0]["model"]
    best_model = models[best_model_name]
    detailed = evaluate_classifier(best_model, X_test, y_test, best_model_name)
    print(detailed["classification_report"])

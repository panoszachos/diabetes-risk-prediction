import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from config import RANDOM_STATE


def build_logistic_regression():
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def fit_models(X_train, y_train):
    models = {
        "logistic_regression": build_logistic_regression(),
        "random_forest": build_random_forest(),
    }

    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
from preprocessing import load_data, stratified_split
from config import DATA_PATH

if __name__ == "__main__":
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = stratified_split(df)

    print("Training models...")
    models = fit_models(X_train, y_train)
    from joblib import dump
    print("Saving models...")
    for name, model in models.items():
        dump(model, f"../models/{name}.joblib")

    print("Training complete.")

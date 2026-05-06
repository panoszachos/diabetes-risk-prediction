import pandas as pd
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TARGET


def load_data(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path, encoding="latin-1")
    return df


def cap_bmi(df: pd.DataFrame, upper: int = 70) -> pd.DataFrame:
    df = df.copy()
    if "BMI" in df.columns:
        df.loc[df["BMI"] > upper, "BMI"] = upper
    return df


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return X, y


def stratified_split(df: pd.DataFrame, test_size: float = 0.2):
    X, y = split_features_target(df)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

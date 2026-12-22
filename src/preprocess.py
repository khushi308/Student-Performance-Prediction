"""Data loading and preprocessing helpers."""
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "students.csv"

FEATURES = ["study_hours", "attendance", "previous_marks"]
TARGET = "final_marks"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nMissing values per column:")
    print(df.isnull().sum())
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, rows with missing target, and invalid values."""
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] >= 0) & (df[TARGET] <= 100)]
    return df


def build_preprocessor() -> Pipeline:
    """Impute missing values with the median, then scale features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def get_train_test_data(test_size: float = 0.2, random_state: int = 42):
    df = clean_data(load_data())
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
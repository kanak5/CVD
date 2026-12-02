import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    path = str(path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download 'Heart Failure Prediction' "
            "(heart.csv) from Kaggle and place it in data/."
        )
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df


def zeros_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Used at both training and inference time so they stay consistent."""
    df = df.copy()
    for col in config.ZERO_AS_MISSING:
        df[col] = df[col].replace(0, np.nan)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in config.CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    return zeros_to_nan(df)


def split(df: pd.DataFrame):
    X = df[config.FEATURES]
    y = df[config.TARGET].astype(int)
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

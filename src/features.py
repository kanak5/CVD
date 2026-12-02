from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Adds clinically motivated features. Stateless, so no leakage."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["Chol_Missing"] = X["Cholesterol"].isna().astype(int)
        # fraction of age-predicted max heart rate actually reached
        X["HR_Pct_Max"] = X["MaxHR"] / (220 - X["Age"]).clip(lower=1)
        return X


def build_preprocessor() -> ColumnTransformer:
    num_cols = config.NUMERIC + ["Chol_Missing", "HR_Pct_Max"]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, config.CATEGORICAL),
    ])

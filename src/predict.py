"""Inference helpers. CLI: python -m src.predict '{"Age": 55, ...}'

Set CVD_MODEL_PATH to use a model other than outputs/model.joblib.
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.data import zeros_to_nan


def default_model_path() -> str:
    return os.environ.get("CVD_MODEL_PATH", str(config.OUT_DIR / config.MODEL_NAME))


@lru_cache(maxsize=4)
def _load(path: str):
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.train")
    return joblib.load(path)


def load_artifact(path=None):
    return _load(str(path or default_model_path()))


def predict_one(record: dict, model_path=None) -> dict:
    art = load_artifact(model_path)
    row = zeros_to_nan(pd.DataFrame([record])[art["features"]])
    proba = float(art["model"].predict_proba(row)[0, 1])
    thr = art["threshold"]
    if proba >= thr:
        level = "high"
    elif proba >= thr * 0.6:
        level = "moderate"
    else:
        level = "low"
    return {
        "risk_probability": round(proba, 4),
        "prediction": int(proba >= thr),
        "risk_level": level,
        "threshold": round(thr, 4),
        "model": art["model_name"],
    }


if __name__ == "__main__":
    print(json.dumps(predict_one(json.loads(sys.argv[1])), indent=2))

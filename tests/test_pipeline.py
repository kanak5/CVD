import numpy as np
import pytest

from src import config
from src.data import clean, load_data, split, zeros_to_nan
from src.features import FeatureAdder
from src.predict import predict_one
from src.train import main as train_main, pick_threshold
from tests.synth import make_synthetic

PATIENT = {
    "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
    "Cholesterol": 0, "FastingBS": 1, "RestingECG": "ST", "MaxHR": 110,
    "ExerciseAngina": "Y", "Oldpeak": 2.0, "ST_Slope": "Flat",
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    csv = d / "heart.csv"
    make_synthetic().to_csv(csv, index=False)
    out = d / "outputs"
    art = train_main(csv, out, n_iter=2)
    return art, out


def test_zeros_become_nan():
    df = zeros_to_nan(make_synthetic())
    assert (df["Cholesterol"] == 0).sum() == 0
    assert df["Cholesterol"].isna().sum() > 0


def test_clean_no_dupes_and_split_stratified():
    df = clean(make_synthetic())
    assert not df.duplicated().any()
    X_tr, X_te, y_tr, y_te = split(df)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03
    assert set(X_tr.columns) == set(config.FEATURES)


def test_load_data_validates_columns(tmp_path):
    p = tmp_path / "bad.csv"
    make_synthetic().drop(columns="Age").to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_data(p)


def test_feature_adder():
    df = zeros_to_nan(make_synthetic(50))
    out = FeatureAdder().transform(df)
    assert {"Chol_Missing", "HR_Pct_Max"} <= set(out.columns)
    assert out["HR_Pct_Max"].between(0, 3).all()


def test_threshold_meets_target_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr = pick_threshold(y, p, 0.9)
    assert ((p >= thr) & (y == 1)).sum() / y.sum() >= 0.9


def test_training_outputs(trained):
    art, out = trained
    for f in ["model.joblib", "metrics.json", "model_comparison.csv", "roc_pr.png",
              "confusion_matrix.png", "feature_importance.png", "learning_curve.png"]:
        assert (out / f).exists(), f
    assert art["metrics"]["roc_auc"] > 0.7        # synthetic data has real signal
    assert art["metrics"]["recall_sensitivity"] >= 0.8


def test_predict_one(trained):
    _, out = trained
    res = predict_one(PATIENT, out / config.MODEL_NAME)
    assert 0 <= res["risk_probability"] <= 1
    assert res["risk_level"] in {"low", "moderate", "high"}


def test_api(trained, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    _, out = trained
    monkeypatch.setenv("CVD_MODEL_PATH", str(out / config.MODEL_NAME))
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.post("/predict", json=PATIENT).status_code == 200
    bad = {**PATIENT, "Sex": "X"}
    assert c.post("/predict", json=bad).status_code == 422

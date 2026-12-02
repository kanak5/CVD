"""Synthetic data with the SAME schema as the Kaggle heart.csv.
Used ONLY for tests / smoke runs. Never report results from this data."""
import numpy as np
import pandas as pd


def make_synthetic(n=700, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(30, 77, n)
    sex = rng.choice(["M", "F"], n, p=[0.75, 0.25])
    cp = rng.choice(["ASY", "ATA", "NAP", "TA"], n, p=[0.5, 0.19, 0.22, 0.09])
    bp = rng.normal(132, 18, n).round()
    chol = rng.normal(240, 55, n).round().clip(100, 600)
    chol[rng.random(n) < 0.15] = 0                      # zeros = missing, like real data
    fbs = (rng.random(n) < 0.22).astype(int)
    ecg = rng.choice(["Normal", "ST", "LVH"], n, p=[0.6, 0.2, 0.2])
    maxhr = (200 - 0.7 * age + rng.normal(0, 18, n)).round().clip(60, 202)
    ang = rng.choice(["N", "Y"], n, p=[0.6, 0.4])
    old = rng.gamma(1.5, 0.7, n).round(1)
    slope = rng.choice(["Up", "Flat", "Down"], n, p=[0.4, 0.5, 0.1])

    z = (-3.0 + 0.04 * (age - 50) + 0.9 * (sex == "M") + 1.6 * (cp == "ASY")
         + 1.2 * (ang == "Y") + 0.7 * old + 1.3 * (slope == "Flat")
         - 0.02 * (maxhr - 140) + 0.6 * fbs + 0.3 * (chol == 0)
         + rng.normal(0, 0.8, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    return pd.DataFrame({
        "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp,
        "Cholesterol": chol, "FastingBS": fbs, "RestingECG": ecg, "MaxHR": maxhr,
        "ExerciseAngina": ang, "Oldpeak": old, "ST_Slope": slope, "HeartDisease": y,
    })


if __name__ == "__main__":
    import sys
    make_synthetic().to_csv(sys.argv[1], index=False)
    print("wrote", sys.argv[1])

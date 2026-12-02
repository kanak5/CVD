"""Train, tune and compare models. Run: python -m src.train"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, learning_curve)
from sklearn.pipeline import Pipeline

from src import config
from src.data import clean, load_data, split
from src.evaluate import evaluate
from src.features import FeatureAdder, build_preprocessor
from src.models import get_models


def make_pipeline(clf):
    return Pipeline([
        ("fe", FeatureAdder()),
        ("pre", build_preprocessor()),
        ("clf", clf),
    ])


def pick_threshold(y_true, oof_proba, target_recall=config.TARGET_RECALL):
    """Highest threshold that still reaches the target recall (max precision)."""
    precision, recall, thr = precision_recall_curve(y_true, oof_proba)
    ok = recall[:-1] >= target_recall
    return float(thr[ok].max()) if ok.any() else 0.5


def plot_comparison(results, out):
    df = pd.DataFrame(results).sort_values("cv_auc")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(df["model"], df["cv_auc"], xerr=df["cv_std"], color="#4C72B0")
    ax.set_xlim(max(0.5, df["cv_auc"].min() - 0.1), 1.0)
    ax.set_xlabel("Cross-validated ROC-AUC (tuned)")
    ax.set_title("Model comparison")
    fig.savefig(out / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curve(model, X, y, cv, out):
    sizes, tr, va = learning_curve(
        model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1,
        train_sizes=np.linspace(0.2, 1.0, 6), random_state=config.RANDOM_STATE,
        shuffle=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for arr, lab, c in [(tr, "Train", "#4C72B0"), (va, "Validation", "#C44E52")]:
        ax.plot(sizes, arr.mean(1), "o-", label=lab, color=c)
        ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1),
                        alpha=0.15, color=c)
    ax.set_xlabel("Training samples")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Learning curve")
    ax.legend()
    fig.savefig(out / "learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(data_path=config.DATA_PATH, out_dir=config.OUT_DIR, n_iter=config.N_ITER):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = clean(load_data(data_path))
    X_tr, X_te, y_tr, y_te = split(df)
    print(f"Train: {len(X_tr)}  Test: {len(X_te)}  "
          f"Prevalence(train): {y_tr.mean():.1%}")

    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    results, fitted = [], {}
    for name, (clf, space) in get_models().items():
        t0 = time.time()
        search = RandomizedSearchCV(
            make_pipeline(clf), space, n_iter=n_iter, cv=cv, scoring="roc_auc",
            random_state=config.RANDOM_STATE, n_jobs=-1, refit=True)
        search.fit(X_tr, y_tr)
        i = search.best_index_
        results.append({
            "model": name,
            "cv_auc": round(search.best_score_, 4),
            "cv_std": round(search.cv_results_["std_test_score"][i], 4),
            "seconds": round(time.time() - t0, 1),
            "best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else
                                int(v) if isinstance(v, (np.integer,)) else v)
                            for k, v in search.best_params_.items()},
        })
        fitted[name] = search.best_estimator_
        print(f"{name:<20} CV AUC = {search.best_score_:.4f} "
              f"(+/- {results[-1]['cv_std']:.4f})  [{results[-1]['seconds']}s]")

    pd.DataFrame(results).to_csv(out / "model_comparison.csv", index=False)
    plot_comparison(results, out)

    best_name = max(results, key=lambda r: r["cv_auc"])["model"]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # choose operating threshold on out-of-fold predictions (no test leakage)
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_tr, oof)
    print(f"Threshold for >={config.TARGET_RECALL:.0%} recall (OOF): {threshold:.3f}")

    plot_learning_curve(best, X_tr, y_tr, cv, out)
    metrics = evaluate(best, X_te, y_te, threshold, out)
    print(json.dumps(metrics, indent=2))

    artifact = {
        "model": best,
        "model_name": best_name,
        "threshold": threshold,
        "features": config.FEATURES,
        "metrics": metrics,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, out / config.MODEL_NAME)
    (out / "training_summary.json").write_text(json.dumps(
        {"best_model": best_name, "results": results, "metrics": metrics}, indent=2))
    print(f"\nSaved model + reports to {out}")
    return artifact


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=config.DATA_PATH)
    ap.add_argument("--out", default=config.OUT_DIR)
    ap.add_argument("--n-iter", type=int, default=config.N_ITER)
    a = ap.parse_args()
    main(a.data, a.out, a.n_iter)

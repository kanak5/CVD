import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from src import config


def bootstrap_auc_ci(y_true, proba, n=1000, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], proba[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def evaluate(model, X_te, y_te, threshold, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    lo, hi = bootstrap_auc_ci(y_te, proba)

    metrics = {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall_sensitivity": recall_score(y_te, pred),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba),
        "roc_auc_95ci": [lo, hi],
        "pr_auc": average_precision_score(y_te, proba),
        "brier": brier_score_loss(y_te, proba),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    metrics["roc_auc_95ci"] = [round(lo, 4), round(hi, 4)]

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(
        f"Threshold = {threshold:.3f}\n\n" + classification_report(y_te, pred))

    # confusion matrix
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, display_labels=["No disease", "Disease"], ax=ax, cmap="Blues")
    ax.set_title(f"Confusion matrix (thr={threshold:.2f})")
    fig.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ROC + PR
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_te, proba, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_te, proba, ax=axes[1])
    axes[1].set_title("Precision-recall curve")
    fig.tight_layout()
    fig.savefig(out / "roc_pr.png", dpi=150)
    plt.close(fig)

    # calibration
    frac_pos, mean_pred = calibration_curve(y_te, proba, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(mean_pred, frac_pos, "o-", label="model")
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration")
    ax.legend()
    fig.savefig(out / "calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # permutation importance on raw input columns
    imp = permutation_importance(
        model, X_te, y_te, scoring="roc_auc", n_repeats=20,
        random_state=config.RANDOM_STATE, n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(np.array(X_te.columns)[order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color="#4C72B0")
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Feature importance (permutation, test set)")
    fig.savefig(out / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return metrics

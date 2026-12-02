"""Exploratory data analysis. Run: python -m src.eda"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import load_data, clean


def run(data_path=config.DATA_PATH, out_dir=config.OUT_DIR):
    out = Path(out_dir) / "eda"
    out.mkdir(parents=True, exist_ok=True)

    raw = load_data(data_path)
    df = clean(raw)
    t = config.TARGET

    # ---- text summary ----
    lines = [
        f"Rows (raw): {len(raw)}  | after dedupe: {len(df)}",
        f"Disease prevalence: {df[t].mean():.1%}",
        "", "Missing values (after treating zeros as missing):",
        df.isna().sum()[lambda s: s > 0].to_string() or "none",
        "", "Numeric summary:", df[config.NUMERIC].describe().round(2).to_string(),
    ]
    (out / "summary.txt").write_text("\n".join(lines))

    # ---- class balance ----
    fig, ax = plt.subplots(figsize=(4, 3))
    df[t].value_counts().sort_index().plot.bar(ax=ax, color=["#4C72B0", "#C44E52"])
    ax.set_xticklabels(["No disease", "Disease"], rotation=0)
    ax.set_title("Class balance")
    fig.savefig(out / "class_balance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- numeric distributions by class ----
    nums = [c for c in config.NUMERIC if c != "FastingBS"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, col in zip(axes.ravel(), nums):
        for label, color in [(0, "#4C72B0"), (1, "#C44E52")]:
            ax.hist(df.loc[df[t] == label, col].dropna(), bins=25, alpha=0.6,
                    color=color, label=f"HD={label}")
        ax.set_title(col)
    axes.ravel()[0].legend()
    fig.tight_layout()
    fig.savefig(out / "numeric_by_class.png", dpi=150)
    plt.close(fig)

    # ---- disease rate per categorical level ----
    cats = config.CATEGORICAL + ["FastingBS"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), cats):
        df.groupby(col)[t].mean().sort_values().plot.barh(ax=ax, color="#C44E52")
        ax.set_title(f"Disease rate by {col}")
        ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "categorical_rates.png", dpi=150)
    plt.close(fig)

    # ---- correlation heatmap ----
    enc = pd.get_dummies(df[config.FEATURES], drop_first=True).astype(float)
    enc[t] = df[t]
    corr = enc.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im)
    ax.set_title("Correlation matrix")
    fig.savefig(out / "correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"EDA saved to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=config.DATA_PATH)
    ap.add_argument("--out", default=config.OUT_DIR)
    a = ap.parse_args()
    run(a.data, a.out)

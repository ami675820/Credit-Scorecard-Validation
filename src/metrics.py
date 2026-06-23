from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(y_true: pd.Series, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    ks_values = tpr - fpr
    ks_index = int(np.argmax(ks_values))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "auc": float(auc),
        "ks": float(ks_values[ks_index]),
        "ks_threshold": float(thresholds[ks_index]),
        "gini": float(2 * auc - 1),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def ks_table(y_true: pd.Series, y_score: np.ndarray, buckets: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"target_bad": y_true, "score": y_score})
    frame["bucket"] = pd.qcut(frame["score"].rank(method="first"), q=buckets, labels=False)
    grouped = (
        frame.groupby("bucket")
        .agg(total=("target_bad", "size"), bad=("target_bad", "sum"), avg_score=("score", "mean"))
        .sort_index(ascending=False)
        .reset_index()
    )
    grouped["good"] = grouped["total"] - grouped["bad"]
    grouped["cum_bad_rate"] = grouped["bad"].cumsum() / grouped["bad"].sum()
    grouped["cum_good_rate"] = grouped["good"].cumsum() / grouped["good"].sum()
    grouped["ks"] = grouped["cum_bad_rate"] - grouped["cum_good_rate"]
    return grouped


def calculate_population_stability(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> tuple[float, pd.DataFrame]:
    quantiles = np.linspace(0, 1, buckets + 1)
    cut_points = np.quantile(expected, quantiles)
    cut_points[0] = -np.inf
    cut_points[-1] = np.inf
    cut_points = np.unique(cut_points)
    if len(cut_points) < 3:
        cut_points = np.array([-np.inf, np.median(expected), np.inf], dtype=float)

    expected_bins = pd.cut(expected, bins=cut_points, include_lowest=True)
    actual_bins = pd.cut(actual, bins=cut_points, include_lowest=True)

    expected_dist = pd.Series(expected_bins).value_counts(normalize=True, sort=False)
    actual_dist = pd.Series(actual_bins).value_counts(normalize=True, sort=False)
    psi_frame = pd.DataFrame({"expected_share": expected_dist, "actual_share": actual_dist}).fillna(0.0).reset_index()
    psi_frame = psi_frame.rename(columns={"index": "bin"})
    epsilon = 1e-6
    psi_frame["psi_component"] = (psi_frame["expected_share"] - psi_frame["actual_share"]) * np.log(
        (psi_frame["expected_share"] + epsilon) / (psi_frame["actual_share"] + epsilon)
    )
    psi_value = float(psi_frame["psi_component"].sum())
    psi_frame["stability_band"] = psi_frame["psi_component"].apply(
        lambda value: "low"
        if value < 0.10
        else ("moderate" if value < 0.25 else "high")
    )
    return psi_value, psi_frame


def psi_label(psi_value: float) -> str:
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate drift"
    return "unstable"


def plot_roc_curve(y_true: pd.Series, y_score: np.ndarray, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}", color="#1f77b4", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_ks_curve(ks_frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ks_frame["bucket"], ks_frame["cum_bad_rate"], label="Cumulative bad rate", linewidth=2)
    ax.plot(ks_frame["bucket"], ks_frame["cum_good_rate"], label="Cumulative good rate", linewidth=2)
    ax.plot(ks_frame["bucket"], ks_frame["ks"], label="KS spread", linewidth=2, linestyle="--")
    ax.set_title("KS Diagnostic")
    ax.set_xlabel("Score bucket (higher risk to lower risk)")
    ax.set_ylabel("Cumulative rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_psi(psi_frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    frame = psi_frame.copy()
    frame["bin"] = frame["bin"].astype(str)
    ax.bar(frame["bin"], frame["expected_share"], alpha=0.65, label="Train")
    ax.bar(frame["bin"], frame["actual_share"], alpha=0.65, label="Test")
    ax.set_title("Population Stability Index Distribution")
    ax.set_xlabel("Probability bin")
    ax.set_ylabel("Share")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metric_comparison(frame: pd.DataFrame, path: Path) -> None:
    melted = frame.melt(id_vars=["model"], value_vars=["auc", "ks", "gini", "precision", "recall"], var_name="metric")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=melted, x="metric", y="value", hue="model", ax=ax)
    ax.set_title("Developer vs Challenger Comparison")
    ax.set_ylabel("Metric value")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Numeric Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_numeric_histograms(df: pd.DataFrame, columns: list[str], path: Path) -> None:
    if not columns:
        return
    cols = 2
    rows = int(np.ceil(len(columns) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, max(4, rows * 3)))
    axes = np.array(axes).reshape(-1)
    for axis, column in zip(axes, columns):
        sns.histplot(df[column], bins=20, kde=False, ax=axis, color="#4c78a8")
        axis.set_title(column)
    for axis in axes[len(columns) :]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_categorical_bars(df: pd.DataFrame, columns: list[str], path: Path) -> None:
    if not columns:
        return
    cols = 2
    rows = int(np.ceil(len(columns) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, max(4, rows * 4)))
    axes = np.array(axes).reshape(-1)
    for axis, column in zip(axes, columns):
        top_counts = df[column].fillna("missing").value_counts().head(6)
        sns.barplot(x=top_counts.index.astype(str), y=top_counts.values, ax=axis, color="#f58518")
        axis.set_title(column)
        axis.tick_params(axis="x", rotation=45)
    for axis in axes[len(columns) :]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

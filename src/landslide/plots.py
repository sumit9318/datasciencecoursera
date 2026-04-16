"""Diagnostic plots — ROC curve and feature importance bar chart."""

from __future__ import annotations

import os
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, auc: float, path: str) -> None:
    _ensure_dir(path)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"Logistic Regression (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — Landslide Susceptibility Logistic Regression")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    coef: Sequence[float], names: Sequence[str], path: str
) -> None:
    _ensure_dir(path)
    coef = np.asarray(coef)
    order = np.argsort(np.abs(coef))[::-1]
    coef_sorted = coef[order]
    names_sorted = [names[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(names))))
    colors = ["#d73027" if c > 0 else "#4575b4" for c in coef_sorted]
    ax.barh(range(len(coef_sorted)), coef_sorted, color=colors)
    ax.set_yticks(range(len(coef_sorted)))
    ax.set_yticklabels(names_sorted)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Standardized logistic regression coefficient")
    ax.set_title("Feature importance (sign = direction of effect)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

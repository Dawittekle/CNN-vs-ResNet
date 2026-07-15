from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from .cifar10_data import CIFAR10_CLASSES
from .utils import ensure_dir


def plot_metric_curves(histories: dict[str, list[dict[str, float]]], output_dir: str | Path) -> dict[str, Path]:
    output_dir = ensure_dir(output_dir)
    paths: dict[str, Path] = {}
    for metric, title, ylabel in [
        ("loss", "Training and Validation Loss", "Cross-entropy loss"),
        ("accuracy", "Training and Validation Accuracy", "Accuracy"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for model_name, history in histories.items():
            epochs = [entry["epoch"] for entry in history]
            train_values = [entry[f"train_{metric}"] for entry in history]
            val_values = [entry[f"val_{metric}"] for entry in history]
            ax.plot(epochs, train_values, marker="o", linewidth=2, label=f"{model_name} train")
            ax.plot(epochs, val_values, marker="s", linestyle="--", linewidth=2, label=f"{model_name} val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"{metric}_curves.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths[metric] = path
    return paths


def plot_confusion_matrix(matrix: np.ndarray, title: str, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(9, 8))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CIFAR10_CLASSES)
    display.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_parameter_bar(summary: dict[str, dict[str, Any]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    names = list(summary)
    params = [summary[name]["trainable_parameters"] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, params, color=["#5B8DEF", "#7BC96F"])
    ax.set_title("Trainable Parameter Count")
    ax.set_ylabel("Parameters")
    ax.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


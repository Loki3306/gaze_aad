"""Classification metrics (accuracy, macro-F1, per-class, confusion matrix)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 4,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    labels = list(range(n_classes))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist()
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class_acc = []
    for c in labels:
        mask = y_true == c
        per_class_acc.append(float((y_pred[mask] == c).mean()) if mask.any() else 0.0)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_acc,
        "per_class_f1": [float(x) for x in per_class_f1],
        "confusion_matrix": cm,
    }

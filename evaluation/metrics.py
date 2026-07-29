# File: evaluation/metrics.py
"""
Evaluation Metrics Computation Suite for Misinformation Detection Models.
Computes Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Classification Report.
"""

import numpy as np
from typing import Dict, Any, List, Union
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

def compute_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    y_probs: Union[List[float], np.ndarray] = None,
    target_names: List[str] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.
    Args:
        y_true: Ground truth integer labels
        y_pred: Predicted class indices
        y_probs: Predicted probability matrix (optional, for ROC-AUC)
        target_names: Class labels list
    Returns:
        Dict containing accuracy, precision, recall, f1, roc_auc, confusion_matrix, and report text.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    roc_auc = None
    if y_probs is not None:
        try:
            if len(np.unique(y_true)) == 2 and y_probs.ndim == 2:
                roc_auc = roc_auc_score(y_true, y_probs[:, 1])
            elif y_probs.ndim == 2:
                roc_auc = roc_auc_score(y_true, y_probs, multi_class="ovr")
        except Exception:
            roc_auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    report_str = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc) if roc_auc is not None else 0.0,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str
    }
    return metrics

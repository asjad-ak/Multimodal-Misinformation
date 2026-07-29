# File: evaluation/roc_curve.py
"""
ROC Curve and Precision-Recall Curve Visualization Module.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from typing import Optional

def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    save_dir: Optional[str] = "results"
) -> None:
    """
    Generate and save ROC Curve and Precision-Recall Curve figures.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    roc_path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, color="purple", lw=2, label="Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    pr_path = os.path.join(save_dir, "pr_curve.png")
    plt.savefig(pr_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"📈 Saved ROC & PR curves in '{save_dir}'")

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def calculate_metrics(y_true, y_pred, y_prob):
    """
    Calculate binary classification metrics.

    Class 1 is treated as the positive class.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": [[int(tn), int(fp)],
                             [int(fn), int(tp)]]
    }

    return metrics


def print_metrics(metrics):
    print("\n=== Classification Metrics ===")

    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))

import os
import json
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from pcam_dataset import PCamDataset
from models.custom_cnn import CustomCNN
from evaluation.metrics import calculate_metrics, print_metrics


def main():
    with open("configs/training_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    seed = config["project"]["seed"]
    torch.set_num_threads(config["training"]["cpu_threads"])

    # Recreate the original validation subset
    dataset = PCamDataset(
        config["data"]["val_images"],
        config["data"]["val_labels"]
    )

    indices = np.random.default_rng(seed + 1).choice(
        len(dataset),
        size=512,
        replace=False
    )

    subset = Subset(dataset, indices.tolist())

    loader = DataLoader(
        subset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # Load trained model
    model = CustomCNN()
    checkpoint = torch.load(
        "results/checkpoints/custom_cnn_best.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.numpy().tolist())
            y_prob.extend(probabilities[:, 1].numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    metrics = calculate_metrics(y_true, y_pred, y_prob)
    print_metrics(metrics)

    os.makedirs("results/reports", exist_ok=True)
    os.makedirs("results/figures/evaluation", exist_ok=True)

    # Save numerical results
    with open(
        "results/reports/custom_cnn_validation_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Class 0", "Class 1"],
        cmap="Blues",
        ax=ax,
        colorbar=False
    )
    ax.set_title("CustomCNN - PCam Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(
        "results/figures/evaluation/confusion_matrix.png",
        dpi=300
    )
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr,
        tpr,
        label=f"CustomCNN (AUC = {metrics['roc_auc']:.3f})"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("CustomCNN - PCam Validation ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        "results/figures/evaluation/roc_curve.png",
        dpi=300
    )
    plt.close(fig)

    print("\nEvaluation completed.")
    print("Metrics: results/reports/custom_cnn_validation_metrics.json")
    print("Confusion matrix: results/figures/evaluation/confusion_matrix.png")
    print("ROC curve: results/figures/evaluation/roc_curve.png")


if __name__ == "__main__":
    main()


import sys
import csv
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.custom_cnn import CustomCNN
from pcam_dataset import PCamDataset
from explainability.gradcam import GradCAM


def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")

    np.random.seed(42)

    # Output directories
    figure_dir = (
        PROJECT_ROOT / "results/figures/explainability/batch"
    )
    report_dir = PROJECT_ROOT / "results/reports"

    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Load trained model
    model = CustomCNN(num_classes=2)

    checkpoint = torch.load(
        PROJECT_ROOT / "results/checkpoints/custom_cnn_best.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load validation dataset
    dataset = PCamDataset(
        PROJECT_ROOT / "data/raw/pcam/"
        "camelyonpatch_level_2_split_valid_x.h5",
        PROJECT_ROOT / "data/raw/pcam/"
        "camelyonpatch_level_2_split_valid_y.h5"
    )

    # Randomly select 2048 validation indices
    rng = np.random.default_rng(42)

    sample_count = min(2048, len(dataset))
    indices = rng.permutation(len(dataset))[:sample_count]

    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # Store a maximum of five candidates per outcome type
    candidates = {
        0: {"correct": [], "incorrect": []},
        1: {"correct": [], "incorrect": []}
    }

    print("Scanning validation samples...")

    offset = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)

        for j in range(len(labels)):

            true_label = int(labels[j].item())
            predicted_label = int(predictions[j].item())

            outcome = (
                "correct"
                if true_label == predicted_label
                else "incorrect"
            )

            bucket = candidates[true_label][outcome]

            if len(bucket) < 5:
                bucket.append({
                    "index": int(indices[offset + j]),
                    "image": images[j].cpu().clone(),
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "confidence": float(
                        probabilities[j, predicted_label].item()
                    ),
                    "outcome": outcome
                })

        offset += len(labels)

        # Stop once enough candidates have been collected
        if all(
            len(candidates[c][kind]) >= 5
            for c in (0, 1)
            for kind in ("correct", "incorrect")
        ):
            break

    # Select five samples per true class.
    # Prefer 3 correct and 2 incorrect, filling remaining
    # positions from available candidates.
    selected = []

    for class_id in (0, 1):

        correct = candidates[class_id]["correct"]
        incorrect = candidates[class_id]["incorrect"]

        chosen = correct[:3] + incorrect[:2]

        if len(chosen) < 5:
            chosen += correct[3:5]
            chosen += incorrect[2:5]

        selected.extend(chosen[:5])

    if len(selected) == 0:
        raise RuntimeError("No validation samples were selected.")

    print(f"Selected {len(selected)} samples.")

    # Grad-CAM target layer: final convolutional layer
    gradcam = GradCAM(
        model=model,
        target_layer=model.features[8]
    )

    report_rows = []
    overlay_images = []

    for number, sample in enumerate(selected, start=1):

        image = sample["image"].unsqueeze(0).to(device)

        heatmap, predicted_class = gradcam.generate(
            image,
            class_index=sample["predicted_label"]
        )

        original = (
            image.squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        confidence = sample["confidence"]
        true_label = sample["true_label"]

        # Generate individual three-panel visualization
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(original)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        axes[2].imshow(original)
        axes[2].imshow(
            heatmap,
            cmap="jet",
            alpha=0.4,
            vmin=0,
            vmax=1
        )
        axes[2].set_title("Grad-CAM Overlay")
        axes[2].axis("off")

        fig.suptitle(
            f"Sample {number} | True: {true_label} | "
            f"Predicted: {predicted_class} | "
            f"Confidence: {confidence:.3f}"
        )

        plt.tight_layout()

        output_file = figure_dir / f"sample_{number:02d}.png"

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        overlay_images.append(
            (original, heatmap, sample)
        )

        report_rows.append({
            "sample_number": number,
            "validation_index": sample["index"],
            "true_label": true_label,
            "predicted_label": predicted_class,
            "confidence": round(confidence, 4),
            "prediction_status": sample["outcome"]
        })

        print(
            f"Sample {number}/ {len(selected)} saved | "
            f"True: {true_label} | "
            f"Predicted: {predicted_class} | "
            f"{sample['outcome']}"
        )

    gradcam.remove_hooks()


    # Generate publication-style combined comparison panel
    fig, axes = plt.subplots(
        2, 5,
        figsize=(20, 10),
        constrained_layout=True
    )

    fig.suptitle(
        "HistoAI: Multi-Sample Grad-CAM Analysis",
        fontsize=19,
        fontweight="bold"
    )

    for i, (original, heatmap, sample) in enumerate(overlay_images):

        ax = axes.flat[i]

        ax.imshow(original)
        ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.4,
            vmin=0,
            vmax=1
        )

        status = sample["outcome"].capitalize()

        ax.set_title(
            f"Sample {i + 1}\n"
            f"True: {sample['true_label']} | "
            f"Pred: {sample['predicted_label']}\n"
            f"{status}",
            fontsize=11,
            fontweight="bold",
            pad=8
        )

        ax.axis("off")

    # Hide unused panels
    for i in range(len(overlay_images), 10):
        axes.flat[i].axis("off")

    panel_path = figure_dir / "gradcam_comparison_panel.png"

    fig.savefig(
        panel_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    csv_path = report_dir / "gradcam_batch_report.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=report_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\nGrad-CAM batch analysis completed.")
    print(f"Samples analysed: {len(selected)}")
    print(f"Individual figures: {figure_dir}")
    print(f"Comparison panel: {panel_path}")
    print(f"CSV report: {csv_path}")


if __name__ == "__main__":
    main()

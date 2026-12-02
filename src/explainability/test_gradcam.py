
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

# Add project source directory to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models.custom_cnn import CustomCNN
from pcam_dataset import PCamDataset
from explainability.gradcam import GradCAM


def main():
    device = torch.device("cpu")
    torch.set_num_threads(2)

    # Load trained model
    model = CustomCNN(num_classes=2)

    checkpoint_path = (
        PROJECT_ROOT / "results/checkpoints/custom_cnn_best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load one validation image
    dataset = PCamDataset(
        PROJECT_ROOT / "data/raw/pcam/"
        "camelyonpatch_level_2_split_valid_x.h5",
        PROJECT_ROOT / "data/raw/pcam/"
        "camelyonpatch_level_2_split_valid_y.h5"
    )

    image, true_label = dataset[0]
    image = image.unsqueeze(0).to(device)

    # Generate Grad-CAM
    gradcam = GradCAM(
        model=model,
        target_layer=model.features[8]
    )

    heatmap, predicted_class = gradcam.generate(image)
    gradcam.remove_hooks()

    # Obtain prediction probabilities
    with torch.no_grad():
        logits = model(image)
        probabilities = torch.softmax(logits, dim=1)[0]

    confidence = probabilities[predicted_class].item()

    # Convert image to display format
    original_image = (
        image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    )

    # Save visualization
    output_dir = PROJECT_ROOT / "results/figures/explainability"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original_image)
    plt.title("Original PCam Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(original_image)
    plt.imshow(heatmap, cmap="jet", alpha=0.4)
    plt.title("Grad-CAM Overlay")
    plt.axis("off")

    plt.suptitle(
        f"True label: {true_label.item()} | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.3f}"
    )

    plt.tight_layout()

    output_path = output_dir / "gradcam_sample.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Grad-CAM generation successful!")
    print(f"True label: {true_label.item()}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Saved visualization: {output_path}")


if __name__ == "__main__":
    main()

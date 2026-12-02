
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_FILE = Path("data/processed/pcam_eda_subset.npz")
FIGURE_DIR = Path("results/figures/eda")
REPORT_DIR = Path("results/reports")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

data = np.load(DATA_FILE)

images = data["images"]
labels = data["labels"]
indices = data["indices"]

print("PCam Exploratory Data Analysis")
print("=" * 45)
print("Images:", images.shape)
print("Labels:", labels.shape)
print("Data type:", images.dtype)

# --------------------------------------------------
# CLASS DISTRIBUTION
# --------------------------------------------------

classes, counts = np.unique(labels, return_counts=True)

plt.figure(figsize=(7, 5))
plt.bar(
    ["Class 0", "Class 1"],
    counts
)
plt.title("PCam Class Distribution")
plt.ylabel("Number of Images")
plt.xlabel("Class")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# REPRESENTATIVE IMAGE GRID
# --------------------------------------------------

fig, axes = plt.subplots(2, 5, figsize=(13, 6))

for row, class_id in enumerate([0, 1]):
    class_indices = np.where(labels == class_id)[0][:5]

    for col, idx in enumerate(class_indices):
        axes[row, col].imshow(images[idx])
        axes[row, col].set_title(
            f"Class {class_id} | Index {indices[idx]}"
        )
        axes[row, col].axis("off")

plt.suptitle("Representative PCam Histopathology Patches")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "representative_images.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# PIXEL INTENSITY DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for channel, name in enumerate(["Red", "Green", "Blue"]):
    plt.hist(
        images[:, :, :, channel].ravel(),
        bins=50,
        alpha=0.45,
        label=name,
        density=True
    )

plt.title("RGB Pixel Intensity Distribution")
plt.xlabel("Pixel Intensity")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "pixel_intensity_distribution.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# CHANNEL STATISTICS
# --------------------------------------------------

channel_means = images.mean(axis=(0, 1, 2))
channel_stds = images.std(axis=(0, 1, 2))

# --------------------------------------------------
# REPORT
# --------------------------------------------------

report = [
    "PCam EDA SUMMARY",
    "=" * 45,
    f"Number of images: {len(images)}",
    f"Image dimensions: {images.shape[1:]}",
    f"Image dtype: {images.dtype}",
    f"Pixel range: {images.min()} - {images.max()}",
    "",
    "CLASS DISTRIBUTION"
]

for class_id, count in zip(classes, counts):
    report.append(
        f"Class {class_id}: {count} ({count / len(labels) * 100:.2f}%)"
    )

report.extend([
    "",
    "RGB CHANNEL STATISTICS",
    f"Means: {channel_means.tolist()}",
    f"Standard deviations: {channel_stds.tolist()}",
    "",
    "EDA completed successfully."
])

report_text = "\n".join(report)

(REPORT_DIR / "pcam_eda_summary.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n" + report_text)
print("\nFigures saved to:", FIGURE_DIR)
print("Report saved to:", REPORT_DIR)

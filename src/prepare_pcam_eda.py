
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.datasets import PCAM

ROOT = Path("data/raw")
OUTPUT = Path("data/processed")

SAMPLE_SIZE = 2000
SEED = 42

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Initializing PCam validation dataset...")

dataset = PCAM(
    root=str(ROOT),
    split="val",
    download=True
)

print("Full validation dataset:", len(dataset))

rng = np.random.default_rng(SEED)

indices = np.sort(
    rng.choice(
        len(dataset),
        size=min(SAMPLE_SIZE, len(dataset)),
        replace=False
    )
)

images = np.empty(
    (len(indices), 96, 96, 3),
    dtype=np.uint8
)

labels = np.empty(len(indices), dtype=np.int64)

for position, index in enumerate(tqdm(indices)):
    image, label = dataset[int(index)]

    images[position] = np.asarray(image.convert("RGB"))
    labels[position] = int(label)

assert images.shape == (len(indices), 96, 96, 3)
assert set(np.unique(labels)).issubset({0, 1})

output_file = OUTPUT / "pcam_eda_subset.npz"

np.savez_compressed(
    output_file,
    images=images,
    labels=labels,
    indices=indices
)

print("\n========== DATASET SUMMARY ==========")
print("Images:", len(images))
print("Image shape:", images.shape)
print("Labels:", np.unique(labels, return_counts=True))
print("Output:", output_file)
print("File size MB:", round(output_file.stat().st_size / 1e6, 2))
print("\nPCam EDA subset prepared successfully.")

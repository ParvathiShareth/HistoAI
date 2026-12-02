import h5py
import torch
import numpy as np
from torch.utils.data import Dataset


class PCamDataset(Dataset):
    """
    Memory-efficient PCam dataset using lazy HDF5 access.
    """

    def __init__(self, image_path, label_path, transform=None):
        self.image_path = image_path
        self.label_path = label_path
        self.transform = transform

        with h5py.File(self.label_path, "r") as f:
            self.length = len(f["y"])

        self._images = None
        self._labels = None

    def __len__(self):
        return self.length

    def _open_files(self):
        if self._images is None:
            self._images = h5py.File(self.image_path, "r")["x"]

        if self._labels is None:
            self._labels = h5py.File(self.label_path, "r")["y"]

    def __getitem__(self, index):
        self._open_files()

        image = self._images[index]
        label = int(self._labels[index, 0, 0, 0])

        image = np.array(image, dtype=np.float32) / 255.0

        image = torch.from_numpy(image).permute(2, 0, 1)

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(label, dtype=torch.long)

        return image, label

"""Load original ImageNet labels and the frozen80-image order from manifest.csv."""
import csv
import hashlib
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models import VGG16_Weights


class Same80Dataset(Dataset):
    def __init__(self, root=None, verify=True):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent
        with (self.root / "manifest.csv").open(encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f))
        if len(self.rows) != 80 or [int(r["global_index"]) for r in self.rows] != list(range(80)):
            raise ValueError("Expected original80 images in frozen order")
        for i, row in enumerate(self.rows):
            if (int(row["batch_index"]), int(row["source_index"])) != (i // 16, i % 16):
                raise ValueError("Original16x5 batch grouping changed")
            path = self.root / row["relative_path"]
            if verify and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Original JPEG changed: {path}")
        self.transform = VGG16_Weights.IMAGENET1K_V1.transforms()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["relative_path"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, int(row["label"])


def make_loader(root=None):
    return DataLoader(Same80Dataset(root), batch_size=16, shuffle=False, num_workers=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for batch, (images, labels) in enumerate(make_loader()):
        print(f"batch={batch} shape={tuple(images.shape)} original_imagenet_labels={labels.tolist()}")

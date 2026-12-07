"""Dataset loading and transforms for the PlantVillage leaf set.

Design notes
------------
* We consume the pre-defined *grouped* splits published with
  ``mohanty/PlantVillage`` instead of re-splitting the corpus ourselves. Those
  splits keep every photo of the same physical leaf inside one split, so test
  accuracy is not inflated by near-duplicate images of the identical leaf.
* A split file is plain text, one relative path per line::

      raw/color/Apple___Apple_scab/0a1b2c....JPG

  so the label name is simply the parent directory.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    """Read ``config.json`` (repo root by default)."""
    cfg_path = Path(path) if path is not None else REPO_ROOT / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def discover_classes(image_root: Path) -> list[str]:
    """Sorted class names, taken from the leaf directory names."""
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"Image root not found: {image_root}\n"
            "Run the dataset setup first (see README: data/data.zip)."
        )
    classes = sorted(p.name for p in image_root.iterdir() if p.is_dir())
    if not classes:
        raise FileNotFoundError(f"No class directories under {image_root}")
    return classes


def read_split(split_file: Path, image_root: Path, classes: list[str]) -> list[tuple[Path, int]]:
    """Parse a split file into ``(absolute image path, label index)`` pairs."""
    if not split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    class_to_idx = {name: i for i, name in enumerate(classes)}
    samples: list[tuple[Path, int]] = []
    unknown: set[str] = set()

    with open(split_file, "r", encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip()
            if not rel:
                continue
            parts = Path(rel).parts
            if len(parts) < 2:
                continue
            label_name, filename = parts[-2], parts[-1]
            idx = class_to_idx.get(label_name)
            if idx is None:
                unknown.add(label_name)
                continue
            samples.append((image_root / label_name / filename, idx))

    if unknown:
        raise ValueError(
            "Split file references classes missing from the image root: "
            f"{sorted(unknown)[:5]}"
        )
    return samples


def build_transforms(cfg: dict, train: bool = False):
    """ImageNet-normalised transforms.

    ``train=True`` applies augmentation. It is deliberately aggressive:
    PlantVillage is lab imagery on uniform grey backgrounds, so augmentation is
    the main lever against the model keying on background.
    """
    size = int(cfg["image"]["size"])
    norm = cfg["normalization"]
    normalise = transforms.Normalize(mean=norm["mean"], std=norm["std"])

    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.ToTensor(),
            normalise,
        ])

    return transforms.Compose([
        transforms.Resize(int(round(size * 1.14))),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        normalise,
    ])


class PlantVillageDataset(Dataset):
    """Leaf images paired with their integer class label."""

    def __init__(self, samples: list[tuple[Path, int]], classes: list[str], transform=None):
        self.samples = samples
        self.classes = classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def class_counts(self) -> Counter:
        return Counter(label for _, label in self.samples)


def load_datasets(cfg: dict, train_augment: bool = False):
    """Build the train/test datasets from config.

    Returns ``(train_dataset, test_dataset, classes)``.
    """
    image_root = resolve(cfg["dataset"]["image_root"])
    classes = cfg.get("classes") or discover_classes(image_root)

    train_samples = read_split(resolve(cfg["dataset"]["train_split"]), image_root, classes)
    test_samples = read_split(resolve(cfg["dataset"]["test_split"]), image_root, classes)

    train_ds = PlantVillageDataset(train_samples, classes, build_transforms(cfg, train=train_augment))
    test_ds = PlantVillageDataset(test_samples, classes, build_transforms(cfg, train=False))
    return train_ds, test_ds, classes


def print_class_counts(cfg: dict) -> None:
    """Sanity check: image counts per class and per split."""
    image_root = resolve(cfg["dataset"]["image_root"])
    classes = cfg.get("classes") or discover_classes(image_root)
    train = read_split(resolve(cfg["dataset"]["train_split"]), image_root, classes)
    test = read_split(resolve(cfg["dataset"]["test_split"]), image_root, classes)

    train_counts = Counter(label for _, label in train)
    test_counts = Counter(label for _, label in test)

    print("%d classes | train %s | test %s" % (len(classes), format(len(train), ","), format(len(test), ",")))
    print("%4s  %-52s %7s %7s" % ("idx", "class", "train", "test"))
    for i, name in enumerate(classes):
        print("%4d  %-52s %7s %7s" % (i, name, format(train_counts.get(i, 0), ","), format(test_counts.get(i, 0), ",")))

    total = len(train) + len(test)
    print("\ntotal images: %s" % format(total, ","))

    # The one check that actually matters: every listed image is really on disk.
    missing = [path for path, _ in train + test if not path.is_file()]
    if missing:
        print("WARNING: %d split paths missing on disk, e.g. %s" % (len(missing), missing[0]))
    else:
        print("all %s split paths exist on disk" % format(total, ","))

    ratio = max(train_counts.values()) / min(train_counts.values())
    print("\ntrain imbalance: %.1fx (largest / smallest class)" % ratio)


if __name__ == "__main__":
    config = load_config()
    print_class_counts(config)

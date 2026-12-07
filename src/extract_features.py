"""Track A: cache frozen backbone embeddings, then fit a linear classifier.

The frozen-backbone + linear-probe baseline exists to answer one question
cheaply: does pretrained MobileNetV3 already separate PlantVillage classes?
It runs in ~20 min on CPU and produces a real number before any training loop
exists. If this cannot clear a sensible bar, a fine-tune will not save the
project and the dataset/split handling should be fixed first.

Usage::

    python -m src.extract_features --split train
    python -m src.extract_features --split test
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import get_model, get_model_weights

from .data import build_transforms, load_config, load_datasets, resolve


def build_backbone(cfg: dict, device: torch.device):
    """Pretrained backbone with its classifier head removed."""
    name = cfg["model"]["architecture"]
    weights = get_model_weights(name)[cfg["model"]["weights"]]
    model = get_model(name, weights=weights)
    model.classifier = torch.nn.Identity()  # -> pooled embedding
    model.eval().to(device)
    return model


@torch.no_grad()
def extract(split: str, cfg: dict | None = None, batch_size: int = 64, limit: int | None = None):
    """Run the frozen backbone over one split and cache embeddings to disk."""
    cfg = cfg or load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds, classes = load_datasets(cfg, train_augment=False)
    dataset = train_ds if split == "train" else test_ds
    if limit:
        # A truncated split silently corrupts every metric computed from it, so say so.
        print(f"!! DEBUG SUBSET: only the first {limit:,} of {len(dataset):,} images are used. "
              f"Do not report metrics from this file.")
        dataset.samples = dataset.samples[:limit]

    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=False)
    model = build_backbone(cfg, device)

    feats, labels = [], []
    start = time.time()
    total = len(dataset)
    for i, (images, targets) in enumerate(loader, 1):
        feats.append(model(images.to(device)).cpu().numpy().astype(np.float32))
        labels.append(targets.numpy().astype(np.int64))
        done = min(i * batch_size, total)
        elapsed = time.time() - start
        rate = done / elapsed
        print(f"\r  {done:,}/{total:,} ({rate:.0f} img/s, eta "
              f"{(total - done) / max(rate, 1e-9) / 60:.1f} min)   ", end="", flush=True)

    X = np.concatenate(feats)
    y = np.concatenate(labels)

    out_dir = resolve(cfg["track_a"]["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg['model']['architecture']}_{split}.npz"
    np.savez_compressed(out_path, X=X, y=y)
    print(f"\nsaved {X.shape} -> {out_path}  ({time.time() - start:.1f}s)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen-backbone embeddings")
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="debug: first N images only")
    args = parser.parse_args()

    cfg = load_config()
    extract(args.split, cfg, batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()

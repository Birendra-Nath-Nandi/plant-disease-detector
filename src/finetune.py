"""Augmented fine-tuning (Track B / Track C-lite).

Track A fits a linear probe on frozen embeddings and reaches 97.7% on lab
photos but 18.3% in the field. A linear probe cannot adapt its features, so the
only lever that can plausibly close that gap is letting the backbone move while
the augmentation makes lab crops look more like the wild.

``--freeze-backbone`` gives Track B (head only). Without it, the whole network
is trained (Track C-lite: same recipe as Track C but MobileNetV3-Small instead
of EfficientNet-B0, because this machine has no GPU).

Lab and field accuracy are measured with the same protocol as ``src.field_eval``
so the numbers are directly comparable to Track A.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torchvision.models import get_model, get_model_weights

from .data import build_transforms, load_config, resolve
from .field_eval import load_plantdoc, plot_gap


def build_model(
    cfg: dict,
    device: torch.device,
    pretrained: bool = True,
    architecture: str | None = None,
) -> torch.nn.Module:
    name = architecture or cfg["model"]["architecture"]
    weights = get_model_weights(name)[cfg["model"]["weights"]] if pretrained else None
    model = get_model(name, weights=weights)
    model.classifier[-1] = torch.nn.Linear(
        model.classifier[-1].in_features, len(cfg["classes"])
    )
    return model.to(device)


@torch.no_grad()
def lab_metrics(model, loader, device) -> tuple[float, float]:
    from sklearn.metrics import accuracy_score, f1_score
    model.eval()
    preds, truths = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(1).cpu())
        truths.append(labels)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(truths).numpy()
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


@torch.no_grad()
def field_probs(model, images: list[Image.Image], cfg: dict, device, batch_size: int = 32) -> np.ndarray:
    """Class probabilities for the PlantDoc field images."""
    model.eval()
    transform = build_transforms(cfg, train=False)
    out = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        tensor = torch.stack([transform(img) for img in batch]).to(device)
        out.append(F.softmax(model(tensor), dim=1).cpu().numpy())
    return np.concatenate(out)


def field_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    y_pred = probs.argmax(1)
    order = np.argsort(probs, axis=1)[:, ::-1][:, :5]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "top5": float((order == y_true[:, None]).any(axis=1).mean()),
        "n": int(len(y_true)),
    }


def train(
    cfg: dict,
    epochs: int,
    freeze_backbone: bool,
    lr: float,
    batch_size: int,
    limit: int | None,
    architecture: str | None = None,
    workers: int = 0,
) -> dict:
    from .data import load_datasets

    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    np.random.seed(0)

    train_ds, test_ds, classes = load_datasets(cfg, train_augment=True)
    if limit:
        train_ds.samples = train_ds.samples[:limit]
        print(f"DEBUG SUBSET: training on only {limit} images")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
        drop_last=False, persistent_workers=workers > 0,
    )
    # Lab test uses the clean eval transform, never the augmented one.
    test_ds.transform = build_transforms(cfg, train=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    model = build_model(cfg, device, architecture=architecture)
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    print(f"device: {device} | epochs: {epochs} | image size: {cfg['image']['size']} "
          f"| train images: {len(train_ds):,}", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,} / {sum(p.numel() for p in model.parameters()):,}")

    optimiser = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    data_dir = resolve("data/plantdoc")
    files = sorted(Path(data_dir).glob("*.parquet"))
    label_to_index = {name: i for i, name in enumerate(classes)}

    # Decoding the field set takes ~2 minutes and produces no useful output.
    # Doing it up front looks like a hang, so it is deferred until the first
    # epoch has actually trained and printed progress. Cached after that.
    _field: dict[str, object] = {}

    def field_set():
        if "images" not in _field:
            print("\nfirst epoch done. now decoding the field set "
                  "(one-off, ~2 min) - this is expected, let it run...", flush=True)
            imgs, labs = load_plantdoc(files, label_to_index)
            _field["images"] = imgs
            _field["y"] = np.asarray(labs)
        return _field["images"], _field["y"]

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_backbone:
            model.features.eval()
        running, seen, correct = 0.0, 0, 0
        t0 = time.time()

        bar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for step, (images, labels) in enumerate(bar, 1):
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
            loss.backward()
            optimiser.step()

            running += loss.item() * labels.size(0)
            seen += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            if step % 20 == 0:
                bar.set_postfix(loss=f"{running / seen:.4f}",
                                acc=f"{correct / seen:.3f}",
                                rate=f"{seen / (time.time() - t0):.0f}im/s")

        scheduler.step()
        field_images, y_field = field_set()
        lab_acc, lab_f1 = lab_metrics(model, test_loader, device)
        probs = field_probs(model, field_images, cfg, device)
        fm = field_metrics(probs, y_field)

        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "lab_accuracy": lab_acc,
            "lab_macro_f1": lab_f1,
            "field_accuracy": fm["accuracy"],
            "field_macro_f1": fm["macro_f1"],
            "field_top5": fm["top5"],
            "field_n": fm["n"],
        }
        history.append(row)
        print(f"epoch {epoch}: train {row['train_accuracy']:.4f} | lab {lab_acc:.4f} "
              f"(F1 {lab_f1:.4f}) | field {fm['accuracy']:.4f} (F1 {fm['macro_f1']:.4f}, top5 {fm['top5']:.4f}) "
              f"| {time.time() - t0:.0f}s", flush=True)

    return {"history": history, "model": model, "seconds": time.time() - start}


def main() -> None:
    parser = argparse.ArgumentParser(description="Augmented fine-tuning")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--freeze-backbone", action="store_true", help="Track B: head only")
    parser.add_argument("--limit", type=int, default=None, help="debug subset")
    parser.add_argument("--architecture", type=str, default=None,
                        help="torchvision model, e.g. efficientnet_b0 (Track C)")
    parser.add_argument("--workers", type=int, default=0,
                        help="dataloader workers; use 4-8 on Colab, 0 on Windows")
    args = parser.parse_args()

    cfg = load_config()
    cfg["image"] = dict(cfg["image"], size=args.size)

    architecture = args.architecture or cfg["model"]["architecture"]
    result = train(cfg, args.epochs, args.freeze_backbone, args.lr, args.batch_size,
                   args.limit, architecture=architecture, workers=args.workers)
    model, history = result["model"], result["history"]
    last = history[-1]

    models_dir = resolve(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    # Record the architecture so serving does not have to guess or trust config.json.
    torch.save(
        {"state_dict": model.state_dict(), "architecture": architecture, "image_size": args.size},
        models_dir / "model.pt",
    )

    reports = resolve(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "track": "B (head only)" if args.freeze_backbone else "C-lite (full fine-tune)",
        "architecture": architecture,
        "image_size": args.size,
        "epochs": args.epochs,
        "history": history,
        "lab_accuracy": last["lab_accuracy"],
        "lab_macro_f1": last["lab_macro_f1"],
        "field_accuracy": last["field_accuracy"],
        "field_macro_f1": last["field_macro_f1"],
        "field_top5": last["field_top5"],
        "accuracy_drop": last["lab_accuracy"] - last["field_accuracy"],
    }
    with open(reports / "finetune_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    plot_gap(last["lab_accuracy"], last["field_accuracy"], reports / "field_gap_finetuned.png",
             10709, last["field_n"], subtitle="fine-tuned, PlantDoc whole scene")

    print(f"\nwrote {models_dir / 'model.pt'}")
    print(f"lab {last['lab_accuracy']:.4f} | field {last['field_accuracy']:.4f} "
          f"| gap {summary['accuracy_drop']:.4f}")
    print("\n=== FINISHED ===", flush=True)


if __name__ == "__main__":
    main()

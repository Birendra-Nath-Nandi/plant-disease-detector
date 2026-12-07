"""Augmented fine-tuning (Track B / Track C-lite).

Track A fits a linear probe on frozen embeddings: 97.7% on lab photos, 18.2% in
the field. A linear probe cannot adapt its features, so the only lever that can
plausibly close that gap is letting the backbone move while augmentation makes
lab crops look more like the wild.

``--freeze-backbone`` gives Track B (head only). Without it the whole network is
trained (Track C-lite: same recipe as Track C but MobileNetV3-Small instead of
EfficientNet-B0).

Design note: a checkpoint and metrics are written after *every* epoch, and the
field evaluation is a separate opt-in step. Measurement is slow, and losing a
completed training run to an interrupt during measurement is unacceptable.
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
from torchvision.models import get_model, get_model_weights

try:
    from tqdm.auto import tqdm
except ImportError:  # keep the trainer usable without the progress bar
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def __len__(self):
            return len(self.iterable)

        def set_postfix(self, **kwargs):
            pass

from .data import build_transforms, load_config, resolve
from .field_eval import load_plantdoc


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


def _load_field(cfg: dict, classes: list[str]):
    """Decode the PlantDoc field set once."""
    files = sorted(Path(resolve("data/plantdoc")).glob("*.parquet"))
    label_to_index = {name: i for i, name in enumerate(classes)}
    images, labels = load_plantdoc(files, label_to_index)
    return images, np.asarray(labels)


def _write_metrics(reports: Path, payload: dict) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "finetune_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def train(
    cfg: dict,
    epochs: int,
    freeze_backbone: bool,
    lr: float,
    batch_size: int,
    limit: int | None,
    architecture: str | None = None,
    workers: int = 0,
    field_each_epoch: bool = False,
    skip_field: bool = False,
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
    track = "B (head only)" if freeze_backbone else "C-lite (full fine-tune)"
    print(f"track: {track} | device: {device} | epochs: {epochs} "
          f"| size: {cfg['image']['size']} | train images: {len(train_ds):,}", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,} / "
          f"{sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimiser = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    models_dir = resolve(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports = resolve(cfg["paths"]["reports_dir"])

    history: list[dict] = []

    def checkpoint(epoch_done: int) -> None:
        """Persist after every epoch so an interrupt cannot discard progress."""
        torch.save(
            {"state_dict": model.state_dict(), "architecture": architecture,
             "image_size": cfg["image"]["size"], "epochs_done": epoch_done},
            models_dir / "model.pt",
        )
        last = history[-1]
        payload = {
            "track": track,
            "architecture": architecture or cfg["model"]["architecture"],
            "image_size": cfg["image"]["size"],
            "epochs": epochs,
            "epochs_done": epoch_done,
            "complete": epoch_done == epochs,
            "history": history,
            "lab_accuracy": last["lab_accuracy"],
            "lab_macro_f1": last["lab_macro_f1"],
        }
        if "field_accuracy" in last:
            payload.update(
                field_accuracy=last["field_accuracy"],
                field_macro_f1=last["field_macro_f1"],
                field_top5=last["field_top5"],
                accuracy_drop=last["lab_accuracy"] - last["field_accuracy"],
            )
        _write_metrics(reports, payload)
        print(f"  saved checkpoint (epoch {epoch_done}/{epochs})", flush=True)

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
        lab_acc, lab_f1 = lab_metrics(model, test_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "lab_accuracy": lab_acc,
            "lab_macro_f1": lab_f1,
        }

        # Field measurement is opt-in: it is the slow part and must never put a
        # finished training epoch at risk.
        want_field = (not skip_field) and (epoch == epochs or field_each_epoch)
        if want_field:
            print("\nmeasuring on PlantDoc (slow, ~2 min) - training already saved.",
                  flush=True)
            field_images, y_field = _load_field(cfg, classes)
            fm = field_metrics(field_probs(model, field_images, cfg, device), y_field)
            row.update(field_accuracy=fm["accuracy"], field_macro_f1=fm["macro_f1"],
                       field_top5=fm["top5"], field_n=fm["n"])

        history.append(row)
        checkpoint(epoch)
        msg = (f"epoch {epoch}: train {row['train_accuracy']:.4f} | "
               f"lab {lab_acc:.4f} (F1 {lab_f1:.4f})")
        if "field_accuracy" in row:
            msg += (f" | field {row['field_accuracy']:.4f} "
                    f"(F1 {row['field_macro_f1']:.4f}, top5 {row['field_top5']:.4f})")
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)

    return {"history": history, "model": model, "seconds": time.time() - start}


def evaluate_only(cfg: dict, architecture: str | None = None, size: int | None = None) -> dict:
    """Measure an existing checkpoint on lab and field data. No training."""
    from .data import load_datasets

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = resolve(cfg["paths"]["models_dir"])
    ckpt_path = models_dir / "model.pt"
    if not ckpt_path.is_file():
        raise SystemExit(f"No checkpoint at {ckpt_path}. Train first.")

    payload = torch.load(ckpt_path, map_location=device)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    arch = architecture or payload.get("architecture", cfg["model"]["architecture"])
    cfg["image"] = dict(cfg["image"], size=size or payload.get("image_size", cfg["image"]["size"]))

    model = build_model(cfg, device, pretrained=False, architecture=arch)
    model.load_state_dict(state)
    model.eval()
    print(f"evaluating {ckpt_path} ({arch} @ {cfg['image']['size']}px)", flush=True)

    _, test_ds, classes = load_datasets(cfg, train_augment=False)
    test_ds.transform = build_transforms(cfg, train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    lab_acc, lab_f1 = lab_metrics(model, test_loader, device)
    print(f"lab: {lab_acc:.4f} (macro-F1 {lab_f1:.4f})", flush=True)

    field_images, y_field = _load_field(cfg, classes)
    fm = field_metrics(field_probs(model, field_images, cfg, device), y_field)
    print(f"field: {fm['accuracy']:.4f} (macro-F1 {fm['macro_f1']:.4f}, "
          f"top5 {fm['top5']:.4f}, n={fm['n']})", flush=True)

    reports = resolve(cfg["paths"]["reports_dir"])
    summary = {
        "track": "B (head only)",
        "architecture": arch,
        "image_size": cfg["image"]["size"],
        "lab_accuracy": lab_acc,
        "lab_macro_f1": lab_f1,
        "field_accuracy": fm["accuracy"],
        "field_macro_f1": fm["macro_f1"],
        "field_top5": fm["top5"],
        "field_n": fm["n"],
        "accuracy_drop": lab_acc - fm["accuracy"],
        "evaluated_only": True,
    }
    # Keep the training history; this run only adds the field measurement.
    prior = reports / "finetune_metrics.json"
    if prior.is_file():
        try:
            old = json.loads(prior.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = {}
        if "history" in old:
            summary["history"] = old["history"]
            summary["epochs"] = old.get("epochs")

    _write_metrics(reports, summary)
    print("\n=== FINISHED ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Augmented fine-tuning")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--freeze-backbone", action="store_true", help="Track B: head only")
    parser.add_argument("--limit", type=int, default=None, help="debug subset")
    parser.add_argument("--architecture", type=str, default=None,
                        help="torchvision model, e.g. efficientnet_b0 (Track C)")
    parser.add_argument("--workers", type=int, default=0,
                        help="dataloader workers; 4-8 on Colab, 0 on Windows")
    parser.add_argument("--skip-field", action="store_true",
                        help="train and measure lab only; run --eval-only later")
    parser.add_argument("--field-each-epoch", action="store_true",
                        help="also measure the field set every epoch (slow)")
    parser.add_argument("--eval-only", action="store_true",
                        help="measure an existing checkpoint, no training")
    args = parser.parse_args()

    cfg = load_config()
    cfg["image"] = dict(cfg["image"], size=args.size)

    if args.eval_only:
        evaluate_only(cfg, architecture=args.architecture, size=args.size)
        return

    architecture = args.architecture or cfg["model"]["architecture"]
    result = train(cfg, args.epochs, args.freeze_backbone, args.lr, args.batch_size,
                   args.limit, architecture=architecture, workers=args.workers,
                   field_each_epoch=args.field_each_epoch, skip_field=args.skip_field)
    last = result["history"][-1]

    print(f"\nlab {last['lab_accuracy']:.4f}", end="")
    if "field_accuracy" in last:
        print(f" | field {last['field_accuracy']:.4f} "
              f"| gap {last['lab_accuracy'] - last['field_accuracy']:.4f}")
    else:
        print(" | field not measured (--skip-field). Run --eval-only next.")
    print("\n=== FINISHED ===", flush=True)


if __name__ == "__main__":
    main()

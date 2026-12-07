"""Track A at a fixed input size, for a controlled comparison.

Track A measured 97.72% lab / 18.23% field at 224 px. Track B trains at 160 px
for CPU speed, so comparing its numbers to Track A confounds resolution with
training method. This recomputes the *same* frozen-feature linear probe at an
arbitrary size, so the only thing that differs between the two runs is the
training method.

Usage::

    python -m src.matched_baseline --size 160
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .data import build_transforms, load_config, load_datasets, resolve
from .extract_features import build_backbone
from .field_eval import load_plantdoc


@torch.no_grad()
def embed_dataset(model, dataset, device, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=False)
    feats, labels = [], []
    start = time.time()
    total = len(dataset)
    for i, (images, targets) in enumerate(loader, 1):
        feats.append(model(images.to(device)).cpu().numpy().astype(np.float32))
        labels.append(targets.numpy().astype(np.int64))
        if i % 50 == 0:
            done = min(i * batch_size, total)
            rate = done / max(time.time() - start, 1e-9)
            print(f"\r  {done:,}/{total:,} ({rate:.0f} img/s)   ", end="", flush=True)
    print()
    return np.concatenate(feats), np.concatenate(labels)


@torch.no_grad()
def embed_images(model, images, cfg: dict, device, batch_size: int = 64) -> np.ndarray:
    transform = build_transforms(cfg, train=False)
    out = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        tensor = torch.stack([transform(img) for img in batch]).to(device)
        out.append(model(tensor).cpu().numpy().astype(np.float32))
        if (start // batch_size) % 10 == 0:
            print(f"\r  field {min(start + batch_size, len(images)):,}/{len(images):,}",
                  end="", flush=True)
    print()
    return np.concatenate(out)


def reports_dir():
    path = resolve(load_config()["paths"]["reports_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-feature probe at a fixed input size")
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--variant", choices=["color", "segmented"], default="color",
                        help="segmented = leaf isolated, background removed")
    parser.add_argument("--tag", type=str, default="",
                        help="suffix for cached features, e.g. _segmented")
    args = parser.parse_args()

    cfg = load_config()
    if args.variant != "color":
        # Same grouped splits, but leaves isolated from their background. If
        # accuracy holds up, the model was reading the lesion; if it collapses,
        # it was reading the lab background.
        cfg["dataset"] = dict(cfg["dataset"],
                              image_root=f"data/raw/{args.variant}",
                              train_split=cfg["dataset"]["train_split"].replace("/color_", f"/{args.variant}_"),
                              test_split=cfg["dataset"]["test_split"].replace("/color_", f"/{args.variant}_"))
        print(f"variant: {args.variant}", flush=True)
    # Keep the eval crop ratio identical to the 224 recipe (256/224).
    cfg["image"] = {"size": args.size,
                    "eval_resize": int(round(args.size * 256 / 224))}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"frozen MobileNetV3-Small @ {args.size}px on {device}", flush=True)

    train_ds, test_ds, classes = load_datasets(cfg, train_augment=False)
    model = build_backbone(cfg, device)

    feat_dir = resolve(cfg["track_a"]["features_dir"])
    feat_dir.mkdir(parents=True, exist_ok=True)

    def cached(split: str, dataset):
        """Reuse embeddings across runs; re-embedding 44k images is the slow part."""
        path = feat_dir / f"{cfg['model']['architecture']}_{split}_{args.size}{args.tag}.npz"
        if path.is_file():
            print(f"using cached {path.name}", flush=True)
            with np.load(path) as data:
                return data["X"], data["y"]
        print(f"embedding {split} split", flush=True)
        X, y = embed_dataset(model, dataset, device, args.batch_size)
        np.savez_compressed(path, X=X, y=y)
        return X, y

    X_train, y_train = cached("train", train_ds)
    X_test, y_test = cached("test", test_ds)

    clf = LogisticRegression(C=cfg["track_a"]["C"],
                             max_iter=cfg["track_a"]["max_iter"], n_jobs=-1)
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"fit linear probe in {time.time() - t0:.0f}s", flush=True)

    lab_pred = clf.classes_[np.argmax(clf.predict_proba(X_test), axis=1)]
    lab_acc = float(accuracy_score(y_test, lab_pred))
    lab_f1 = float(f1_score(y_test, lab_pred, average="macro", zero_division=0))
    print(f"lab: {lab_acc:.4f} (macro-F1 {lab_f1:.4f})", flush=True)

    files = sorted(Path(resolve("data/plantdoc")).glob("*.parquet"))
    label_to_index = {name: i for i, name in enumerate(classes)}
    field_images, field_labels = load_plantdoc(files, label_to_index)
    y_field = np.asarray(field_labels)
    probs = clf.predict_proba(embed_images(model, field_images, cfg, device, args.batch_size))

    # Persist the probe and its field probabilities so later runs can do a
    # paired per-image comparison against a fine-tuned model.
    import joblib
    models_dir = resolve(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "classes": classes, "image_size": args.size},
                models_dir / f"track_a_{args.size}.joblib")
    np.savez_compressed(reports_dir() / f"field_probs_a{args.size}.npz",
                        probs=probs, y=y_field, classes=np.asarray(classes))

    field_pred = clf.classes_[np.argmax(probs, axis=1)]
    order = np.argsort(probs, axis=1)[:, ::-1][:, :5]
    field_classes = clf.classes_[order]
    field_acc = float(accuracy_score(y_field, field_pred))
    field_f1 = float(f1_score(y_field, field_pred, average="macro", zero_division=0))
    top5 = float((field_classes == y_field[:, None]).any(axis=1).mean())
    print(f"field: {field_acc:.4f} (macro-F1 {field_f1:.4f}, top5 {top5:.4f})", flush=True)

    summary = {
        "track": f"A (frozen features) @ {args.size}px {args.variant}",
        "image_size": args.size,
        "lab_accuracy": lab_acc,
        "lab_macro_f1": lab_f1,
        "field_accuracy": field_acc,
        "field_macro_f1": field_f1,
        "field_top5": top5,
        "field_n": int(len(y_field)),
        "accuracy_drop": lab_acc - field_acc,
    }
    reports = resolve(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / f"matched_baseline_{args.size}{args.tag}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote {out}")
    print("\n=== FINISHED ===", flush=True)


if __name__ == "__main__":
    main()

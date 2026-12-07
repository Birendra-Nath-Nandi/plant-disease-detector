"""Evaluate the trained model on real field photos (PlantDoc).

This is the point of the project. PlantVillage is lab imagery: one leaf,
centred, uniform grey background. PlantDoc is the opposite: whole field scenes,
natural light, clutter, occlusion, several leaves per frame.

The gap between the two numbers is the finding.

Label mapping
-------------
PlantDoc has 27 categories; all 27 map onto a PlantVillage class, so a fair
comparison is possible for that subset. The remaining 11 PlantVillage classes
(e.g. Orange citrus greening, Tomato spider mites, Apple black rot) have no
PlantDoc counterpart and are excluded from the field metric, not silently
counted as errors on both sides.

Each field image is labelled by the PlantDoc annotation with the largest
bounding-box area. Several PlantDoc frames contain more than one leaf; using
the dominant annotation is the standard way to adapt a detection set to
classification, and it is recorded here rather than buried.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import build_transforms, load_config, resolve
from .extract_features import build_backbone

# PlantDoc category -> PlantVillage class name (must match config.json exactly).
PLANTDOC_TO_PLANTVILLAGE = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "Peach leaf": "Peach___healthy",
    "Potato leaf": "Potato___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def load_plantdoc(
    paths: list[Path],
    label_to_index: dict[str, int],
    max_images: int | None = None,
    crop_to_object: bool = False,
):
    """Read PlantDoc parquet files into (PIL image, true class index) pairs.

    ``crop_to_object=True`` crops each frame to its dominant annotation. That
    removes the framing/scale difference and isolates the appearance shift
    (lighting, clutter, occlusion) from "the leaf was simply too small in the
    frame", which are two different failures worth separating.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    # Decoding thousands of parquet rows is slow and otherwise silent, which
    # makes the caller look hung. Report progress so it can be distinguished
    # from a stall.
    total_rows = sum(pq.ParquetFile(str(p)).metadata.num_rows for p in paths)
    print(f"decoding PlantDoc: {total_rows:,} frames from {len(paths)} parquet "
          f"file(s) - this takes a couple of minutes on first load...", flush=True)
    processed = 0
    _t0 = time.time()

    images: list[Image.Image] = []
    labels: list[int] = []
    dropped = 0
    unmapped: set[str] = set()
    multi_object = 0

    for path in paths:
        df = pd.read_parquet(path, columns=["image", "objects"])
        for _, row in df.iterrows():
            processed += 1
            if processed % 500 == 0:
                print(f"  decoded {processed:,}/{total_rows:,} "
                      f"({time.time() - _t0:.0f}s)", flush=True)
            objs = row["objects"]
            cats = list(objs["category"])
            areas = list(objs["area"])
            if not cats:
                dropped += 1
                continue
            if len(set(cats)) > 1:
                multi_object += 1

            # Dominant annotation = largest bounding box.
            best = int(np.argmax(np.asarray(areas, dtype=np.float64)))
            category = cats[best]
            target = PLANTDOC_TO_PLANTVILLAGE.get(category)
            if target is None:
                unmapped.add(category)
                continue
            idx = label_to_index.get(target)
            if idx is None:
                raise KeyError(f"Mapped class {target!r} is not in config.json classes")

            payload = row["image"]["bytes"]
            img = Image.open(io.BytesIO(payload)).convert("RGB")

            if crop_to_object:
                x, y, w, h = list(objs["bbox"][best])
                pad = 0.05
                x0, y0 = max(0.0, x - pad * w), max(0.0, y - pad * h)
                x1 = min(float(img.width), x + w * (1 + pad))
                y1 = min(float(img.height), y + h * (1 + pad))
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    img = img.crop((int(x0), int(y0), int(x1), int(y1)))
            images.append(img)
            labels.append(idx)
            if max_images and len(images) >= max_images:
                break
        if max_images and len(images) >= max_images:
            break

    print(f"field images loaded: {len(images):,}  (dropped {dropped}, "
          f"{multi_object:,} frames had >1 distinct category, unmapped {sorted(unmapped)})",
          flush=True)
    return images, labels


@torch.no_grad()
def embed(images: list[Image.Image], cfg: dict, batch_size: int = 32) -> np.ndarray:
    """Frozen-backbone embeddings for the field images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_backbone(cfg, device)
    transform = build_transforms(cfg, train=False)

    feats = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        tensors = torch.stack([transform(img) for img in batch]).to(device)
        feats.append(model(tensors).cpu().numpy().astype(np.float32))
    return np.concatenate(feats)


def plot_gap(
    lab_acc: float,
    field_acc: float,
    out_path: Path,
    n_lab: int,
    n_field: int,
    subtitle: str = "",
) -> None:
    """The headline figure: accuracy on lab data next to accuracy in the field."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["PlantVillage\n(lab photos)", "PlantDoc\n(field photos)"]
    values = [lab_acc * 100, field_acc * 100]
    bars = ax.bar(labels, values, color=["#4C72B0", "#C44E52"], width=0.55)
    for bar, value, n in zip(bars, values, [n_lab, n_field]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                f"{value:.1f}%\nn={n:,}", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Top-1 accuracy (%)")
    title = "The gap this project exists to measure"
    if subtitle:
        title += f"\n{subtitle}"
    ax.set_title(title, fontsize=13, pad=16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_field(
    cfg: dict,
    parquet: list[Path],
    max_images: int | None = None,
    crop_to_object: bool = False,
) -> dict:
    """Compare lab accuracy against field accuracy for the same model."""
    import joblib
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    classes = cfg["classes"]
    label_to_index = {name: i for i, name in enumerate(classes)}

    model_path = resolve(cfg["paths"]["models_dir"]) / "track_a.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No Track A model at {model_path}. Run: python -m src.train --track a"
        )
    bundle = joblib.load(model_path)
    clf = bundle["model"]

    print("loading PlantDoc...")
    images, labels = load_plantdoc(
        parquet, label_to_index, max_images=max_images, crop_to_object=crop_to_object
    )
    y_true = np.asarray(labels)

    print("embedding field images with the frozen backbone...")
    X = embed(images, cfg)

    probs = clf.predict_proba(X)
    y_pred = clf.classes_[np.argmax(probs, axis=1)]
    confidence = probs.max(axis=1)

    field_acc = float(accuracy_score(y_true, y_pred))
    macro_field = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Top-5 tells us whether the model is "nearby but unsure" or simply wrong.
    order = np.argsort(probs, axis=1)[:, ::-1][:, :5]
    top5 = clf.classes_[order]
    top5_acc = float((top5 == y_true[:, None]).any(axis=1).mean())
    predicted_classes = len(np.unique(y_pred))

    # Lab reference: same probe, PlantVillage test features.
    features_dir = resolve(cfg["track_a"]["features_dir"])
    with np.load(features_dir / f"{cfg['model']['architecture']}_test.npz") as data:
        Xt, yt = data["X"], data["y"]
    lab_pred = clf.classes_[np.argmax(clf.predict_proba(Xt), axis=1)]
    lab_acc = float(accuracy_score(yt, lab_pred))
    macro_lab = float(f1_score(yt, lab_pred, average="macro", zero_division=0))

    threshold = float(cfg["evaluation"]["unknown_confidence_threshold"])
    reported = confidence >= threshold

    summary = {
        "lab_accuracy": lab_acc,
        "lab_macro_f1": macro_lab,
        "lab_n": int(len(yt)),
        "field_accuracy": field_acc,
        "field_macro_f1": macro_field,
        "field_n": int(len(y_true)),
        "accuracy_drop": lab_acc - field_acc,
        "relative_drop": (lab_acc - field_acc) / lab_acc,
        "field_unknown_rate": float((~reported).mean()),
        "field_accuracy_on_reported": (
            float(accuracy_score(y_true[reported], y_pred[reported])) if reported.any() else None
        ),
        "field_coverage": float(reported.mean()),
        "field_classes_covered": int(len(np.unique(y_true))),
        "field_top5_accuracy": top5_acc,
        "field_distinct_predicted_classes": int(predicted_classes),
    }

    cm = confusion_matrix(y_true, y_pred, labels=clf.classes_)
    from .evaluate import top_confusions
    summary["field_top_confusions"] = top_confusions(cm, classes, k=10)

    reports = resolve(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    mode = "bbox crop" if crop_to_object else "whole scene"
    summary["field_mode"] = mode
    suffix = "_crop" if crop_to_object else ""
    plot_gap(
        lab_acc, field_acc, reports / f"field_gap{suffix}.png",
        len(yt), len(y_true), subtitle=f"PlantDoc, {mode}",
    )

    print()
    print("=" * 62)
    print("  THE GAP")
    print("=" * 62)
    print(f"  PlantVillage (lab)   accuracy : {lab_acc:.4f}   macro-F1 {macro_lab:.4f}   n={len(yt):,}")
    print(f"  PlantDoc ({mode:<11}) accuracy : {field_acc:.4f}   macro-F1 {macro_field:.4f}   n={len(y_true):,}")
    print(f"  absolute drop                 : {summary['accuracy_drop']:.4f}")
    print(f"  relative drop                 : {summary['relative_drop']:.1%}")
    print(f"  field top-5 accuracy          : {top5_acc:.4f}")
    print(f"  field unknown rate @ {threshold:.2f}       : {summary['field_unknown_rate']:.4f}")
    if summary["field_accuracy_on_reported"] is not None:
        print(f"  field accuracy on reported    : {summary['field_accuracy_on_reported']:.4f} "
              f"(coverage {summary['field_coverage']:.4f})")

    print("\n  top field confusions (true -> predicted):")
    for true_name, pred_name, count in summary["field_top_confusions"]:
        print(f"    {count:>4}  {true_name[:42]:<42} -> {pred_name[:42]}")

    import json
    with open(reports / f"field_metrics{suffix}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n  wrote {reports / f'field_gap{suffix}.png'} and field_metrics{suffix}.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on real field photos (PlantDoc)")
    parser.add_argument("--max-images", type=int, default=None, help="debug: cap the field set")
    parser.add_argument("--crop", action="store_true", help="crop to the annotated leaf instead of the whole scene")
    args = parser.parse_args()

    cfg = load_config()
    data_dir = resolve("data/plantdoc")
    files = sorted(data_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No PlantDoc parquet files in {data_dir}")
    evaluate_field(cfg, files, max_images=args.max_images, crop_to_object=args.crop)


if __name__ == "__main__":
    main()

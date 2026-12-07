"""Track A: linear probe on frozen MobileNetV3 embeddings.

Cheap de-risking baseline. It answers "is this data separable at all?" before
any fine-tuning code exists.

Usage::

    python -m src.train --track a
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from .data import load_config, resolve
from .evaluate import plot_confusion, summarize_metrics, top_confusions


def load_features(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    path = resolve(cfg["track_a"]["features_dir"]) / f"{cfg['model']['architecture']}_{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing cached features for split {split!r}: {path}\n"
            f"Run: python -m src.extract_features --split {split}"
        )
    with np.load(path) as data:
        return data["X"], data["y"]


def train_track_a(cfg: dict, standardize: bool = False) -> dict:
    """Fit logistic regression on cached embeddings and evaluate on the test split."""
    from sklearn.metrics import confusion_matrix, f1_score

    X_train, y_train = load_features(cfg, "train")
    X_test, y_test = load_features(cfg, "test")
    print(f"train {X_train.shape}  test {X_test.shape}")

    if standardize:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    clf = LogisticRegression(
        C=cfg["track_a"]["C"],
        max_iter=cfg["track_a"]["max_iter"],
        n_jobs=-1,
        verbose=1,
    )
    clf.fit(X_train, y_train)

    probs_all = clf.predict_proba(X_test)
    y_pred = clf.classes_[np.argmax(probs_all, axis=1)]
    confidence = probs_all.max(axis=1)

    threshold = cfg["evaluation"]["unknown_confidence_threshold"]
    summary = summarize_metrics(y_test, y_pred, confidence, threshold)

    classes = cfg.get("classes") or [str(c) for c in clf.classes_]
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    summary["top_confusions"] = top_confusions(cm, classes, k=12)

    reports = resolve(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, classes, reports / "track_a_confusion.png", "Track A: linear probe on frozen features")

    print("\n--- Track A (frozen MobileNetV3-Small + logistic regression) ---")
    print(f"PlantVillage test accuracy : {summary['accuracy']:.4f}")
    print(f"macro-F1                   : {summary['macro_f1']:.4f}")
    print(f"weighted-F1                : {summary['weighted_f1']:.4f}")
    print(f"unknown rate @ conf {threshold:.2f} : {summary['unknown_rate']:.4f}")
    if "accuracy_on_reported" in summary:
        print(f"accuracy on reported       : {summary['accuracy_on_reported']:.4f} "
              f"(coverage {summary['coverage']:.4f})")

    print("\ntop confusions (true -> predicted):")
    for true_name, pred_name, count in summary["top_confusions"]:
        print(f"  {count:>4}  {true_name[:44]:<44} -> {pred_name[:44]}")

    import json
    with open(reports / "track_a_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Persist the probe so field evaluation and the app can serve this exact model.
    import joblib
    models_dir = resolve(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": clf, "classes": classes, "architecture": cfg["model"]["architecture"]},
        models_dir / "track_a.joblib",
    )
    print(f"wrote {models_dir / 'track_a.joblib'}")
    print(f"\nwrote {reports / 'track_a_confusion.png'} and track_a_metrics.json")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Plant Disease Detector")
    parser.add_argument("--track", choices=["a"], default="a", help="training track (A = linear probe)")
    parser.add_argument("--standardize", action="store_true", help="z-score features first")
    args = parser.parse_args()

    cfg = load_config()
    if args.track == "a":
        train_track_a(cfg, standardize=args.standardize)


if __name__ == "__main__":
    main()

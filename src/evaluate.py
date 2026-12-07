"""Metrics, confusion matrix and the unknown-rejection path.

The headline number this project reports is *not* PlantVillage accuracy alone:
it is PlantVillage accuracy placed next to accuracy on real field photos.
"""

from __future__ import annotations

def summarize_metrics(y_true, y_pred, probs=None, threshold: float | None = None) -> dict:
    """Accuracy, macro-F1 and the unknown-rejection rate.

    Macro-F1 matters more than accuracy here: the largest class has 37.7x the
    images of the smallest, so accuracy alone hides per-class failures.
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if probs is not None and threshold is not None:
        # A prediction is only trusted if the top class clears the threshold.
        probs = np.asarray(probs)
        rejected = probs < threshold
        result["threshold"] = threshold
        result["unknown_rate"] = float(rejected.mean())
        if (~rejected).any():
            result["accuracy_on_reported"] = float(accuracy_score(y_true[~rejected], y_pred[~rejected]))
            result["coverage"] = float((~rejected).mean())
    return result


def top_confusions(cm, classes, k: int = 10) -> list[tuple[str, str, int]]:
    """Most frequent off-diagonal confusion-matrix cells as (true, pred, count)."""
    import numpy as np

    pairs = []
    off = cm.copy()
    np.fill_diagonal(off, 0)
    for _ in range(k):
        idx = np.unravel_index(np.argmax(off), off.shape)
        count = int(off[idx])
        if count == 0:
            break
        pairs.append((classes[idx[0]], classes[idx[1]], count))
        off[idx] = 0
    return pairs


def plot_confusion(cm, classes, out_path, title: str = "Confusion matrix") -> None:
    """Row-normalised confusion matrix, saved to ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=((14, 12)))
    norm = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

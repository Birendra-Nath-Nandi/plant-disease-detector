"""Paired comparison of two models on the same field images.

A difference in accuracy between two models evaluated on identical images is
not a two-sample comparison. The models agree on most photos, so the variance
that matters comes from the images where they disagree. McNemar tests exactly
that 2x2 table, and is the correct instrument here.

Usage::

    python -m src.matched_baseline --size 160   # writes field_probs_a160.npz
    python -m src.paired_test                   # A@160 vs fine-tuned checkpoint
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

from .data import build_transforms, load_config, load_datasets, resolve
from .field_eval import load_plantdoc
from .finetune import build_model


@torch.no_grad()
def checkpoint_probs(ckpt: Path, cfg: dict, images, device, batch_size: int = 32):
    payload = torch.load(ckpt, map_location=device)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    cfg["image"] = dict(cfg["image"], size=payload.get("image_size", 160))
    model = build_model(cfg, device, pretrained=False,
                        architecture=payload.get("architecture"))
    model.load_state_dict(state)
    model.eval()
    transform = build_transforms(cfg, train=False)
    out = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        tensor = torch.stack([transform(img) for img in batch]).to(device)
        out.append(torch.softmax(model(tensor), dim=1).cpu().numpy())
        if (start // batch_size) % 10 == 0:
            print(f"\r  fine-tuned {min(start + batch_size, len(images)):,}/{len(images):,}",
                  end="", flush=True)
    print()
    return np.concatenate(out)


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """McNemar test on discordant pairs, exact binomial (two-sided)."""
    only_a = int(np.sum(a_correct & ~b_correct))
    only_b = int(np.sum(~a_correct & b_correct))
    discordant = only_a + only_b
    if discordant == 0:
        return {"only_a": 0, "only_b": 0, "n_discordant": 0, "p_value": 1.0}
    p = 2 * min(binom.cdf(min(only_a, only_b), discordant, 0.5), 0.5)
    return {"only_a": only_a, "only_b": only_b, "n_discordant": discordant,
            "p_value": float(min(p, 1.0))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired field comparison")
    parser.add_argument("--baseline", type=str, default="reports/field_probs_a160.npz")
    parser.add_argument("--checkpoint", type=str, default="models/track_b.pt")
    args = parser.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    baseline = np.load(resolve(args.baseline))
    probs_a, y, classes = baseline["probs"], baseline["y"], list(baseline["classes"])
    print(f"baseline: {len(y):,} field images", flush=True)

    files = sorted(Path(resolve("data/plantdoc")).glob("*.parquet"))
    label_to_index = {name: i for i, name in enumerate(classes)}
    print("decoding field images for the fine-tuned model", flush=True)
    images, labels = load_plantdoc(files, label_to_index)
    if not np.array_equal(np.asarray(labels), y):
        raise SystemExit("Label order differs between runs; cannot pair.")

    probs_b = checkpoint_probs(resolve(args.checkpoint), cfg, images, device)

    pred_a, pred_b = probs_a.argmax(1), probs_b.argmax(1)
    correct_a, correct_b = pred_a == y, pred_b == y
    acc_a, acc_b = float(correct_a.mean()), float(correct_b.mean())
    test = mcnemar(correct_a, correct_b)

    print(f"\nbaseline  : {acc_a:.4f}")
    print(f"fine-tuned: {acc_b:.4f}")
    print(f"difference: {acc_b - acc_a:+.4f} ({(acc_b - acc_a) * 100:+.2f} points)")
    print(f"images only baseline got right : {test['only_a']}")
    print(f"images only fine-tuned got right: {test['only_b']}")
    print(f"McNemar exact p-value          : {test['p_value']:.4f}")

    verdict = ("statistically distinguishable from zero" if test["p_value"] < 0.05
               else "NOT distinguishable from zero at this sample size")
    print(f"verdict: the difference is {verdict}.")

    out = resolve(cfg["paths"]["reports_dir"]) / "paired_field_test.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"baseline_accuracy": acc_a, "finetuned_accuracy": acc_b,
                   "difference": acc_b - acc_a, "n": int(len(y)), **test,
                   "significant_at_0.05": test["p_value"] < 0.05}, fh, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

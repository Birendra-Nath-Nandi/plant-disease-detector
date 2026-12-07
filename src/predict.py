"""Single-image inference with interpretability overlays.

Two predictors, one interface:

* ``TrackAPredictor`` - frozen MobileNetV3 embeddings + logistic regression
  (the model that exists today). Interpreted with class-activation mapping,
  which is exact for a linear head: ``CAM = w_c . A`` where A is the last
  conv feature map and w_c the probe weights.
* ``Predictor`` - a fine-tuned CNN with a linear head (Track B/C). Interpreted
  with Grad-CAM.

The interpretation half is not decoration. PlantVillage is shot on uniform grey
lab backgrounds, and a network trained on it can key on the background instead
of the lesion. The attribution map is how that failure becomes visible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import get_model, get_model_weights

from .data import load_config, resolve
from .extract_features import build_backbone


class _Base:
    """Shared preprocessing and response shaping."""

    name = "base"
    trained = False

    def _setup_preprocess(self, cfg: dict) -> None:
        norm = cfg["normalization"]
        size = int(cfg["image"]["size"])
        self.size = size
        self.preprocess = transforms.Compose([
            transforms.Resize(int(round(size * 1.14))),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm["mean"], std=norm["std"]),
        ])

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)

    def _denormalise(self, tensor: torch.Tensor) -> np.ndarray:
        mean = torch.tensor(self.cfg["normalization"]["mean"]).view(3, 1, 1)
        std = torch.tensor(self.cfg["normalization"]["std"]).view(3, 1, 1)
        return (tensor.squeeze(0).cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    def predict(self, image: Image.Image) -> dict:
        """Top-5 predictions plus the unknown-rejection decision."""
        probs = self.predict_proba(image)
        order = np.argsort(probs)[::-1]
        threshold = float(self.cfg["evaluation"]["unknown_confidence_threshold"])
        top = [(self.classes[i], float(probs[i])) for i in order[:5]]
        best_label, best_conf = top[0]
        return {
            "label": best_label,
            "confidence": best_conf,
            "top": top,
            "unknown": best_conf < threshold,
            "threshold": threshold,
        }

    def _blend(self, image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import colormaps

        rgb = self._denormalise(self._tensor(image))
        heat = colormaps["jet"](cam)[..., :3]
        blended = ((1 - alpha) * rgb + alpha * heat).clip(0, 1)
        return Image.fromarray((blended * 255).astype(np.uint8))


class TrackAPredictor(_Base):
    """Frozen backbone + logistic probe."""

    name = "Track A (frozen features + logistic regression)"

    def __init__(self, cfg: dict | None = None, bundle_path: str | Path | None = None):
        self.cfg = cfg or load_config()
        self.classes: list[str] = self.cfg["classes"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_preprocess(self.cfg)

        path = Path(bundle_path) if bundle_path else (resolve(self.cfg["paths"]["models_dir"]) / "track_a.joblib")
        self.model = build_backbone(self.cfg, self.device)
        self.probe = None
        if path.is_file():
            import joblib
            self.probe = joblib.load(path)["model"]
            self.trained = True

    def predict_proba(self, image: Image.Image) -> np.ndarray:
        if self.probe is None:
            return np.full(len(self.classes), 1.0 / len(self.classes), dtype=np.float32)
        with torch.no_grad():
            feats = self.model(self._tensor(image)).cpu().numpy()
        probs = np.zeros(len(self.classes), dtype=np.float64)
        probs[self.probe.classes_] = self.probe.predict_proba(feats)[0]
        return probs

    def cam(self, image: Image.Image, class_index: int | None = None) -> tuple[np.ndarray, float]:
        """Class-activation map. Exact for a linear head: CAM = w_c . A."""
        if self.probe is None:
            return np.zeros((self.size, self.size)), 0.0

        weights = self.probe.coef_
        if class_index is None:
            class_index = int(np.argmax(self.predict_proba(image)))
        local = int(np.where(self.probe.classes_ == class_index)[0][0])
        w = torch.tensor(weights[local], dtype=torch.float32)

        feats, grads = {}, {}
        target_layer = self.model.features[-1]
        h1 = target_layer.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
        try:
            with torch.no_grad():
                self.model(self._tensor(image))
        finally:
            h1.remove()

        A = feats["v"][0]                       # (C, H, W)
        cam = torch.relu(torch.einsum("c,chw->hw", w, A))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        import torch.nn.functional as F
        cam = F.interpolate(cam[None, None], size=(self.size, self.size), mode="bilinear", align_corners=False)
        return cam.squeeze().cpu().numpy(), 0.0

    def cam_overlay(self, image: Image.Image) -> tuple[Image.Image, dict]:
        cam, _ = self.cam(image)
        return self._blend(image, cam), {"mode": "CAM"}


class Predictor(_Base):
    """Fine-tuned CNN with a linear head (Track B/C)."""

    name = "fine-tuned CNN"

    def __init__(self, cfg: dict | None = None, checkpoint: str | Path | None = None):
        self.cfg = cfg or load_config()
        self.classes: list[str] = self.cfg["classes"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_preprocess(self.cfg)

        ckpt = Path(checkpoint) if checkpoint else (resolve(self.cfg["paths"]["models_dir"]) / "model.pt")
        payload = torch.load(ckpt, map_location=self.device) if ckpt.is_file() else None

        # A Track C checkpoint carries its own architecture; do not assume
        # config.json still matches whatever was trained.
        name = self.cfg["model"]["architecture"]
        state = payload
        if isinstance(payload, dict) and "state_dict" in payload:
            name = payload.get("architecture", name)
            state = payload["state_dict"]

        weights = get_model_weights(name)[self.cfg["model"]["weights"]]
        model = get_model(name, weights=weights)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, len(self.classes)
        )
        self.model = model.to(self.device).eval()
        if state is not None:
            self.model.load_state_dict(state)
            self.trained = True

    def predict_proba(self, image: Image.Image) -> np.ndarray:
        with torch.no_grad():
            logits = self.model(self._tensor(image))
        return torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    def cam(self, image: Image.Image, class_index: int | None = None) -> tuple[np.ndarray, float]:
        """Grad-CAM on the last convolutional feature map."""
        feats, grads = {}, {}
        target_layer = self.model.features[-1]
        h1 = target_layer.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
        h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(self._tensor(image))
            probs = torch.softmax(logits, dim=1)
            idx = int(probs.argmax()) if class_index is None else class_index
            score = probs[0, idx]
            logits[0, idx].backward()
            A = feats["v"][0].detach()
            W = grads["v"][0].mean(dim=(1, 2))
            cam = torch.relu((W[:, None, None] * A).sum(dim=0))
            cam = (cam - cam.min()) / (cam.max() + 1e-8)
        finally:
            h1.remove()
            h2.remove()

        import torch.nn.functional as F
        cam = F.interpolate(cam[None, None], size=(self.size, self.size), mode="bilinear", align_corners=False)
        return cam.squeeze().cpu().numpy(), float(score.detach())

    def cam_overlay(self, image: Image.Image) -> tuple[Image.Image, dict]:
        cam, score = self.cam(image)
        return self._blend(image, cam), {"cam_score": score, "mode": "Grad-CAM"}


def load_predictor(cfg: dict | None = None, prefer_finetuned: bool | None = None):
    """Choose which model to serve.

    Track A currently wins on both lab (97.72%) and field (18.23%) accuracy, so
    it is the default. A fine-tuned checkpoint is served only when explicitly
    requested: preferring it automatically once made the app silently serve a
    model that was worse on every measured metric.
    """
    cfg = cfg or load_config()
    models_dir = resolve(cfg["paths"]["models_dir"])
    if prefer_finetuned is None:
        prefer_finetuned = bool(cfg.get("model", {}).get("prefer_finetuned", False))
    if prefer_finetuned and (models_dir / "model.pt").is_file():
        return Predictor(cfg)
    return TrackAPredictor(cfg)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Predict a single leaf image")
    parser.add_argument("image", type=str, help="path to a leaf photo")
    parser.add_argument("--cam", action="store_true", help="also save an attribution overlay")
    args = parser.parse_args()

    predictor = load_predictor()
    print(f"model: {predictor.name}")
    if not predictor.trained:
        print("WARNING: no trained weights found; predictions are meaningless.\n")

    img = Image.open(args.image)
    result = predictor.predict(img)

    print(f"prediction : {result['label']}")
    print(f"confidence : {result['confidence']:.4f} (threshold {result['threshold']:.2f})")
    if result["unknown"]:
        print("=> below threshold: report as UNKNOWN rather than guess")
    for label, conf in result["top"]:
        print(f"   {conf:.4f}  {label}")

    if args.cam:
        overlay, _ = predictor.cam_overlay(img)
        out = Path(args.image).with_name(Path(args.image).stem + "_cam.png")
        overlay.save(out)
        print(f"\nattribution overlay -> {out}")


if __name__ == "__main__":
    main()

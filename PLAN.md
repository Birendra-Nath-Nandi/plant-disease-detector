# Plant Disease Detector - Project Plan

Handoff document. Everything below reflects decisions made and the environment
state verified on this machine. Pick up from **Phase 1**.

---

## Goal

Classify a plant leaf photo into one of 38 disease/healthy classes (14 crops)
and show the result in a deployable web app.

Deliverable: a public GitHub repo + a live Streamlit link, with **honest**
accuracy reporting (see "The thing that matters" below).

---

## Decisions already locked

| Decision | Choice | Why |
|---|---|---|
| Training | **Colab GPU (free T4)**, local as fallback | Full fine-tune is ~25 min on GPU vs 6-10 h on laptop CPU |
| Local runtime | **Python 3.12 + own venv** | PyTorch has no wheels for this machine's Python 3.15/3.14 |
| Framework | **PyTorch + torchvision** | Best pretrained weights, matches Colab |
| Model | MobileNetV3-Small (Track A/B), EfficientNet-B0 (Track C) | CPU-friendly, small enough to serve |
| App | **Streamlit**, deployed free | Gives the repo a clickable link |
| Scope | **Tier 2** - classifier + field evaluation + Grad-CAM + unknown rejection | Tier 1 alone is a tutorial clone |

---

## Environment state

Verified:

```
Python 3.15.2  C:\Python315\python.exe                      (system default - DO NOT use)
Python 3.14    ...\Programs\Python\Python314\python.exe     (no torch wheels)
Python 3.12    ...\Programs\Python\Python312\python.exe     <-- USE THIS
```

Python 3.12 was installed via `winget install -e --id Python.Python.3.12`.
The sibling project `C:\Projects\hand-gesture-recognition` is unrelated and
untouched - do not modify it.

### Phase 0 - environment (next command)

```bat
cd C:\Projects\plant-disease-detector
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit scikit-learn matplotlib pillow numpy pandas gradcam-plots
```

Verify: `python -c "import torch; print(torch.__version__)"`

---

## The thing that matters

PlantVillage is ~54,000 **lab photos of single leaves on uniform grey
backgrounds**. Models score 99%+ there and then fail on an ordinary phone
photo of a leaf outdoors. Reproducing that 99% makes this indistinguishable
from thousands of existing clones.

**Therefore: build the honest evaluation in from day one.** Report
PlantVillage accuracy *next to* field-photo accuracy. That measured gap is
the actual contribution of this project.

---

## Dataset

PlantVillage - 54k images, 38 classes, 14 crops (~2 GB).

Options, in order of convenience:

1. **HuggingFace** (no auth) - `pip install datasets`, then load a public
   PlantVillage mirror. Easiest to script.
2. **Kaggle** (`emmarex/plantdisease`) - needs a `kaggle.json` API token.
   Best inside Colab: upload the token, then
   `kaggle datasets download -d emmarex/plantdisease`.

Field/OOD test set (this is the point of the project):

- **PlantDoc** - ~2,600 real field images (GitHub/available mirrors)
- **or 20-30 photos you take yourself** on a phone - most convincing, and
  trivially honest because you know they are real

---

## Training tracks

| Track | Method | Time | Expected |
|---|---|---|---|
| **A** | Frozen backbone embeddings -> cache -> sklearn LogisticRegression | ~20 min CPU | ~95% |
| **B** | Fine-tune head only, backbone frozen, 160px, ~20k images | ~5 min GPU / 90 min CPU | ~97% |
| **C** | Full fine-tune, 224px, all 54k, EfficientNet-B0 | ~25 min GPU | ~99% (on lab data) |

Run **A first** - it produces a real number within an hour and de-risks the
whole pipeline. Then B, then C if time allows.

Track A is architecturally identical to the existing gesture project
(features -> tabular classifier), so it will feel familiar.

---

## Evaluation protocol

- Stratified 80/20 split; report **macro-F1**, not just accuracy (classes are imbalanced)
- Full confusion matrix (expect corn/grape/tomato confusion)
- **Headline chart: PlantVillage accuracy vs field-photo accuracy**
- **Grad-CAM** on several predictions - check whether the model looks at the
  lesion or at the background. On PlantVillage it often looks at the background,
  which is exactly the finding worth documenting.
- Confidence threshold + "unknown" rejection path

---

## Repo structure

```
config.json          classes, paths, thresholds
src/data.py          dataset loading, transforms, splits
src/train.py         training loop, checkpoints
src/evaluate.py      metrics, confusion matrix, field-set evaluation
src/predict.py       single-image inference + Grad-CAM
app.py               Streamlit app
notebooks/colab_train.ipynb   Colab training notebook
models/              weights (gitignored)
data/                dataset (gitignored)
start.bat            launcher, same pattern as the gesture project
README.md            includes honesty section + gap chart
.gitignore           exclude data/, models/ (weights), venv/
LICENSE              MIT
```

---

## Risks

| Risk | Mitigation |
|---|---|
| Colab free GPU unavailable or disconnects mid-run | checkpoint to Google Drive every epoch; local Track B as fallback |
| PlantVillage overfitting to background | field-photo evaluation, strong augmentation, Grad-CAM evidence |
| Version drift Colab vs local torch | pin versions, or export ONNX/TorchScript |
| 3.15/3.14 accidentally used | always create the venv with `py -3.12` |
| Scope creep (treatment advice, mobile app) | Tier 1-2 only until the app is deployed |

---

## Honesty requirements for the README

- The 99% figure is on **lab imagery** - state it plainly, next to the field number
- This is a demonstration project, **not agronomic advice**
- Document what the confusion matrix actually shows

---

## Open questions for the next session

1. **Cropping scope** - all 38 classes, or a focused subset (e.g. tomato + potato
   + corn = ~10 classes, trains far faster)?
2. **Dataset source** - HuggingFace (no auth, scriptable) or Kaggle (needs token)?
3. **Do you have plants you can photograph?** 20-30 real leaf photos make the
   field evaluation genuinely yours and are the strongest part of the story.

---

## Suggested first move

Phase 0 above (venv + torch), then load the dataset and print class counts.
Get Track A's number before writing any training loop - it tells you whether
the approach works on this data at all.

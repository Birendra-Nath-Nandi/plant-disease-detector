# 🌿 Plant Disease Detector

Classify a plant leaf photo into one of 38 disease/healthy classes across 14
crops, using a MobileNetV3-Small backbone, and report accuracy **honestly**.

> A demonstration project. **Not agronomic advice.**

---

## The point of this project

PlantVillage is ~54,000 lab photos of a single leaf on a uniform grey
background. Models score 99%+ on it and then fail on an ordinary phone photo of
a leaf outdoors. Reproducing that 99% makes this project indistinguishable from
thousands of existing clones.

So the number that matters is not PlantVillage accuracy. It is PlantVillage
accuracy **placed next to** accuracy on real field photos. That measured gap is
the contribution.

---

## Current results

**Track A** — frozen MobileNetV3-Small embeddings + logistic regression,
evaluated on the full published test split (10,709 images, grouped so no leaf
appears in both splits), and on a real field-photo dataset:

| | Top-1 accuracy |
|---|---|
| PlantVillage, lab photos (n=10,709) | **97.72%** |
| PlantDoc, real field photos (n=2,575) | **18.25%** |

The frozen backbone alone separates the lab dataset almost perfectly. That is a
statement about **the dataset**, not about field performance — and the second
row is the one that matters. Full breakdown, the cropped-to-leaf ablation and
the confidence-threshold failure are under
[Field evaluation](#field-evaluation--the-number-that-matters).

![Track A confusion matrix](reports/track_a_confusion.png)

### What the confusion matrix actually shows

The diagonal is close to saturated, which is the expected — and suspicious —
result for lab imagery. The residual errors are systematic, not random:

- **Corn:** *Northern Leaf Blight* ↔ *Cercospora / Gray leaf spot* (29 errors
  between them). Both are elongated necrotic lesions on corn; a human labels
  them largely by context and progression, a 576-d linear probe does not.
- **Tomato blights:** Early ↔ Late blight and Septoria ↔ Early blight. These are
  visually similar brown lesions on the same crop.
- **Potato Late_blight → Tomato Late_blight:** the same pathogen on two crops.
  The model learned "late blight", not "tomato late blight".
- **Raspberry healthy → Cherry healthy** and **Apple healthy → Peach healthy**:
  healthy leaves with no lesion carry almost no distinguishable signal at this
  scale.

---

## Field evaluation — the number that matters

Measured on **PlantDoc** (Singh et al., 2020): real field photographs taken by
phone in actual growing environments — whole scenes, natural light, several
leaves per frame, clutter, occlusion, motion blur. Not lab imagery.

| Evaluation condition | Top-1 | macro-F1 | top-5 |
|---|---|---|---|
| PlantVillage, lab photos | **97.72%** | 0.9688 | — |
| PlantDoc, whole scene | **18.25%** | 0.1207 | 48.08% |
| PlantDoc, cropped to the annotated leaf | **23.61%** | 0.1633 | 58.37% |

![The gap](reports/field_gap.png)

**A 79-point drop.** Chance level is 2.6% over 38 classes (3.7% over the 27
that PlantDoc covers), so 18% is five times chance — the model is learning
something real that partly transfers. It is also nowhere near usable.

### Framing is not the problem

PlantVillage photos are leaf-filling crops, PlantDoc frames are whole scenes, so
the whole-scene number could just mean "the leaf was too small in the frame".
Cropping each frame to its annotated bounding box tests that directly: accuracy
rises only to **23.61%**. Framing explains about 5 points of a 79-point gap.
The rest is appearance shift — lighting, background, occlusion, texture.

### The confidence threshold does not save it

The app is supposed to say UNKNOWN rather than guess. On field photos it fails,
because the model is **confidently wrong**:

| Field photo (true label) | Prediction | Confidence |
|---|---|---|
| Squash powdery mildew | Grape black rot | 0.93 |
| Corn rust | Corn northern leaf blight | 0.99 |
| Apple scab | Apple scab ✓ | 0.99 |
| Tomato, healthy | Pepper bell, healthy | 0.58 → UNKNOWN |

At the 0.60 threshold the model still reported a prediction on **72%** of field
images and was right on only 20% of those. Raising the threshold high enough to
reject the confident mistakes would discard most of the lab accuracy too. A
softmax score on out-of-distribution input is not a reliable "I don't know".

### How the field metric is defined

Being precise here matters, so the choices are stated rather than buried:

- **27 of 38 classes are covered.** All 27 PlantDoc categories map onto a
  PlantVillage class; the other 11 (e.g. Orange citrus greening, Tomato spider
  mites, Apple black rot) have no PlantDoc counterpart and are excluded from the
  field metric on both sides rather than counted as errors.
- **One label per frame**: the annotation with the largest bounding-box area.
  Some PlantDoc frames contain several leaves; this is the standard way to adapt
  a detection set to classification, and it adds label noise.
- **This is Track A.** A frozen linear probe. Tracks B/C with augmentation are
  expected to close part of this gap — that is a hypothesis, not a measured
  result, and it is not claimed here.
- PlantDoc images are redistributed by the app's download script, not vendored
  into this repo.

Reproduce with:

```bat
python -m src.field_eval          # whole scene
python -m src.field_eval --crop   # cropped to the leaf
```

---

## Setup

Requires **Python 3.12**. Newer versions have no PyTorch wheels.

```bat
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit scikit-learn matplotlib pandas
```

### Dataset

Downloaded from HuggingFace (`mohanty/PlantVillage`, no auth required):

```bat
curl -L -o data/data.zip https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip
curl -L -o data/splits/color_train.txt https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_train.txt
curl -L -o data/splits/color_test.txt  https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_test.txt
```

`data.zip` (2.18 GB) holds three variants of the corpus: `color`, `grayscale`
and `segmented`. Only `color` is used by default, but the other two are on disk
and enable reproducing the original paper's colour-vs-grayscale-vs-segmented
comparison.

Extract it, then sanity-check the split:

```bat
python -m src.data
```

Expected: `38 classes | train 43,596 | test 10,709`, "all 54,305 split paths exist on disk".

### Grouped splits, not a fresh 80/20

The published splits keep every photo of the **same physical leaf** inside one
split. A naive `train_test_split` would place near-duplicate photos of the
identical leaf on both sides and inflate test accuracy. We use the published
grouped split.

---

## Usage

**Track A — linear probe on cached features:**

```bat
python -m src.extract_features --split train    # ~12 min CPU
python -m src.extract_features --split test    # ~2 min CPU
python -m src.train --track a
```

Writes `reports/track_a_confusion.png` and `reports/track_a_metrics.json`.

**Streamlit app:**

```bat
start.bat
```

or `streamlit run app.py` directly.

**Field evaluation (PlantDoc):**

```bat
curl -L -o data/plantdoc/test.parquet    https://huggingface.co/datasets/agyaatcoder/PlantDoc/resolve/main/data/test-00000-of-00001.parquet
curl -L -o data/plantdoc/train-0.parquet https://huggingface.co/datasets/agyaatcoder/PlantDoc/resolve/main/data/train-00000-of-00002.parquet
curl -L -o data/plantdoc/train-1.parquet https://huggingface.co/datasets/agyaatcoder/PlantDoc/resolve/main/data/train-00001-of-00002.parquet

python -m src.field_eval          # whole-scene accuracy
python -m src.field_eval --crop   # cropped-to-leaf accuracy
```

**Single image:**

```bat
python -m src.predict path\to\leaf.jpg --cam
```

---

## Repo layout

```
config.json           classes, paths, thresholds
src/data.py           dataset loading, transforms, split parsing
src/extract_features.py  cache frozen-backbone embeddings
src/train.py          training tracks
src/evaluate.py       metrics, confusion matrix, unknown rejection
src/field_eval.py     PlantDoc loading, label mapping, lab-vs-field gap
src/predict.py        single-image inference + attention maps
app.py                Streamlit front end
reports/              generated metrics and plots
models/               weights (gitignored)
data/                 dataset (gitignored)
```

---

## Honest limitations

- **Lab accuracy is not field accuracy.** 97.72% on PlantVillage, 18.25% on
  real field photos from the same crops. Use the second number.
- **Confidence is not calibrated out of distribution.** The unknown-rejection
  path is unreliable on field photos because the model is confidently wrong
  there (see the field table). Do not read a high confidence as evidence.
- **The field metric covers 27 of 38 classes**, because PlantDoc has no
  counterpart for the other 11. Field accuracy on those 11 is unknown.
- **Track A only.** A frozen linear probe is the weakest of the three tracks;
  the field number would likely improve with fine-tuning and augmentation.
- **38 classes only.** Anything outside those classes has no correct answer.
- **This is not a diagnosis.** Do not decide how to treat a crop from this.

---

## Roadmap

- [x] **Track A** — frozen features + logistic regression (97.72% PV)
- [ ] **Track B** — fine-tune the head, backbone frozen
- [ ] **Track C** — full fine-tune, EfficientNet-B0, 224px
- [x] **Field evaluation** — PlantDoc, 2,575 real field photos (18.25% vs 97.72%)
- [x] **Attention maps** — CAM for the linear probe, Grad-CAM for fine-tuned heads
- [ ] **Background-shortcut test** — re-run with backgrounds masked, to quantify
      how much of the lab accuracy is background rather than lesion
- [ ] Train/serve version pinning or ONNX export

## License

MIT.

Datasets: PlantVillage (Mohanty et al., 2016), CC-BY-SA-3.0. PlantDoc
(Singh et al., 2020), CC-BY-4.0 — not redistributed here; fetch it with the
commands above.

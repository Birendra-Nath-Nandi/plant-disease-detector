# 🌿 Plant Disease Detector

Classify a plant leaf photo into one of 38 disease/healthy classes across 14
crops, using a MobileNetV3-Small backbone, and report accuracy **honestly**.

> A demonstration project. **Not agronomic advice.**

> **Status: the author attempt did not reach field-usable accuracy, and this
> project is paused.** It is published as a documented negative result rather
> than a working product. The measured limitation, what was ruled out, and where
> a new contributor should start are in [Call for help](#call-for-help).

---

---

## Call for help

**I set out to build a plant disease detector that works on real photos, and I
did not get there.** The best result is 18.74% on real field photos against
96.73% on lab photos. That gap is the honest outcome of this repository, and the
project is stopped here rather than shipped as though it worked.

I am leaving it public because the negative results below cost real effort to
obtain, and they save the next person from repeating them. If you can take this
further, the code runs end to end and every number reproduces in minutes.

### What is already ruled out — do not spend time on these

| Hypothesis | Experiment | Result |
|---|---|---|
| The model is reading the lab background | Same probe, leaf isolated on black (`--variant segmented`) | **97.72% -> 96.73% lab.** Not the cause. |
| Augmentation will close the gap | Track B, head-only fine-tune with augmentation | **+1.09 field points, McNemar p = 0.125.** Not significant. |
| The leaf is just too small in frame | Crop each frame to its annotated bounding box | **+5.35 field points** (18.23% -> 23.58%). Real, but small. |
| Image resolution is the issue | Same probe at 160px vs 224px | **-3.96 field points** vs -0.83 lab points. Resolution helps, and far more in the field. |

### What I believe the actual problem is

PlantVillage is single leaves on a uniform surface. PlantDoc is whole scenes:
soil, sky, several plants, occlusion, harsh light. The model has learned lesions
well and still fails outside controlled framing. My estimate of the remaining
levers, in order of expected payoff:

1. **Field-domain training data.** This is the bottleneck. 2,578 PlantDoc images
   across 29 classes (11 with at least 100 examples) cannot carry a field model
   on their own. Larger field datasets — bigger PlantDoc-derived collections,
   Cassava, or Roboflow Universe leaf-disease sets — with domain mixing against
   PlantVillage is the step that plausibly converts ~20% into 60%+.
2. **A ten-crop multi-scale ensemble at inference.** Cropping already bought 5
   points; a proper ensemble of centre/corner/scale crops typically adds
   several more, and costs nothing to train.
3. **Calibrated abstention.** The current threshold answers 72% of field images
   at 20% accuracy. A threshold fitted on held-out field data would abstain
   instead of being confidently wrong. That makes the tool honest, not better.

**A realistic outcome is 50-70% on the field set, and 75%+ only on the
better-represented classes.** I could not get there, and I would rather say so
than report a number that a reader would mistake for working software.

### Where to start

- Read [Field evaluation](#field-evaluation--the-number-that-matters) for the numbers that matter.
- `python -m src.field_eval` reproduces the field gap.
- `python -m src.matched_baseline --size 224 --variant segmented` reproduces the background test.
- `python -m src.finetune --freeze-backbone --size 160 --epochs 3 --batch-size 64 --lr 1e-2 --skip-field` reproduces Track B in about 26 minutes on a laptop CPU.
- Open an issue describing what you plan to try. Fork freely.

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
| PlantDoc, real field photos (n=2,578) | **18.23%** |

The frozen backbone alone separates the lab dataset almost perfectly. That is a
statement about **the dataset**, not about field performance — and the second
row is the one that matters. Full breakdown, the cropped-to-leaf ablation and
the confidence-threshold failure are under
[Field evaluation](#field-evaluation--the-number-that-matters).

Track B (head-only fine-tune, augmentation on) was run to completion and did
not improve on this — see
[Does fine-tuning close the gap?](#does-fine-tuning-close-the-gap-track-b).
The shipped model is still Track A.

**None of this is field-usable.** The clearest single number in this repo is
18.74% on real field photos. See [Call for help](#call-for-help).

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
| PlantVillage, background removed | 96.73% | 0.9599 | — |
| PlantDoc, whole scene | **18.23%** | 0.1174 | 48.02% |
| PlantDoc, cropped to the annotated leaf | **23.58%** | 0.1630 | 58.30% |

![The gap](reports/field_gap.png)

**A 79-point drop.** Chance level is 2.6% over 38 classes (3.7% over the 27
that PlantDoc covers), so 18% is five times chance — the model is learning
something real that partly transfers. It is also nowhere near usable.

### Three cheap explanations, all tested

**Framing.** PlantVillage photos are leaf-filling crops, PlantDoc frames are
whole scenes, so the whole-scene number could just mean "the leaf was too small
in the frame". Cropping each frame to its annotated bounding box tests that
directly: accuracy rises only to **23.58%**. Framing explains about 5 points of
a 79-point gap.

**Background.** PlantVillage leaves sit on a uniform lab background, which a
model can memorise. Re-running the identical probe on the *Segmented* variant,
where the background is replaced with black, drops lab accuracy only from
97.72% to **96.73%**. The model was reading the lesion, not the background.
This contradicts the usual "it is just learning the grey background"
explanation, and is one of the more useful negative results here.

**Input resolution.** The same probe at 160px instead of 224px loses **0.83**
lab points but **3.96** field points. Field photos are the ones that need the
pixels, because the leaf occupies a small part of the frame.

What is left is appearance shift at the scene level — lighting, clutter,
occlusion, several plants per frame — which none of the cheap levers touch.

### Does fine-tuning close the gap? (Track B)

Track B freezes the backbone and trains only the classifier head **with
augmentation on**, so any change in its field number is attributable to
augmentation alone.

That only holds if everything else is held fixed — including input resolution.
Track A is measured at 224px, so comparing a 224px probe against a 160px
fine-tune confounds resolution with training. The control row below is the same
frozen probe recomputed at 160px (`python -m src.matched_baseline --size 160`).

| Model | Input | Lab top-1 | Field top-1 | Field macro-F1 |
|---|---|---|---|---|
| Track A, frozen probe | 224px | 97.72% | 18.23% | 0.1174 |
| Track A, frozen probe — control | 160px | 96.89% | 14.27% | 0.0928 |
| Track B, head fine-tune + augmentation | 160px | 94.95% | 15.36% | 0.1030 |

Only the bottom two rows are a controlled comparison.

**Resolution costs far more in the field than in the lab.** Going from 224px to
160px costs 0.83 points on lab photos but 3.96 points on field photos. In a
whole-scene photo the leaf is small, so losing pixels destroys exactly the
evidence the classifier needs.

**Augmentation did not solve it.** At matched resolution Track B is +1.09 field
points and −1.94 lab points. On a paired test over the same 2,578 images, 141
were recognised only by the frozen probe and 169 only by the fine-tune;
McNemar's exact test gives **p = 0.125**, so the difference is not
distinguishable from zero.

Reported as a negative result rather than a win: this augmentation targets
photometric distortion (rotation, colour jitter, blur, crop), while PlantDoc
differs mainly in *composition* — clutter, occlusion, several leaves per frame.
Making the model robust to a distortion that was not the obstacle does not move
the field number.

**Track A therefore remains the shipped model.** It wins on every measured
metric, so `load_predictor` serves it by default and a fine-tuned checkpoint is
used only when explicitly requested.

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

- **29 of 38 classes are covered.** All 29 PlantDoc categories map onto a
  PlantVillage class; the other 9 (e.g. Orange citrus greening, Strawberry leaf
  scorch, Apple black rot) have no PlantDoc counterpart and are excluded from the
  field metric on both sides rather than counted as errors.
- **One label per frame**: the annotation with the largest bounding-box area.
  Some PlantDoc frames contain several leaves; this is the standard way to adapt
  a detection set to classification, and it adds label noise.
- **Track A remains the best model.** Track B (head-only fine-tune with
  augmentation) was run to completion and did not beat it: +1.09 field points
  at matched resolution, McNemar p = 0.125.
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

**Fine-tuning:**

```bat
REM Track B: head only, augmentation on, ~26 min on a laptop CPU
python -m src.finetune --freeze-backbone --size 160 --epochs 3 --batch-size 64 --lr 1e-2 --skip-field

REM then measure the field set separately (a crash here cannot lose the run)
python -m src.finetune --eval-only --size 160

REM Track C on a GPU (EfficientNet-B0, 224px)
python -m src.finetune --architecture efficientnet_b0 --size 224 --epochs 5 --workers 8
```

`--skip-field` trains and measures the lab set only. Field evaluation is the
slow part and is deliberately a separate step: a checkpoint is written after
every epoch, so an interruption costs at most the epoch in progress.

On Colab, open `notebooks/colab_track_c.ipynb` and set the runtime to T4.
It clones the project, fetches the data, and calls `src.finetune` — it does not
reimplement training.

Run **Track B before Track C** (~5 min vs ~1 hour). Track B freezes the backbone,
so a change in its field number is attributable to augmentation alone. Without
that baseline, a Track C gain cannot be split between augmentation and feature
adaptation, and the result is not interpretable.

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
src/finetune.py       augmented fine-tuning, lab + field eval per epoch
src/matched_baseline.py  frozen probe at any input size (the controlled baseline)
src/paired_test.py    McNemar test on identical field images
src/build_segmented_splits.py  map Color splits onto the Segmented variant
src/predict.py        single-image inference + attention maps
notebooks/            Colab notebook for Track C
app.py                Streamlit front end
reports/              generated metrics and plots
models/               weights (gitignored)
data/                 dataset (gitignored)
```

---

## Honest limitations

- **Lab accuracy is not field accuracy.** 97.72% on PlantVillage, 18.23% on
  real field photos from the same crops. Use the second number.
- **Confidence is not calibrated out of distribution.** The unknown-rejection
  path is unreliable on field photos because the model is confidently wrong
  there (see the field table). Do not read a high confidence as evidence.
- **The field metric covers 29 of 38 classes**, because PlantDoc has no
  counterpart for the other 9. Field accuracy on those 9 is unknown.
- **Fine-tuning does not currently beat the linear probe.** Track B (head only,
  augmentation on) gains +1.09 field points at matched resolution, with McNemar
  p = 0.125 — not significant. Full fine-tuning (Track C) has never been run, so
  whether feature adaptation closes the gap remains a hypothesis.
- **The project did not reach a usable result.** Best field accuracy is 18.74%.
  It is published as a negative result, not as a working tool.
- **38 classes only.** Anything outside those classes has no correct answer.
- **This is not a diagnosis.** Do not decide how to treat a crop from this.

---

## Roadmap

- [x] **Track A** — frozen features + logistic regression (97.72% PV)
- [x] **Field evaluation** — PlantDoc, 2,578 real field photos (18.23% vs 97.72%)
- [x] **Attention maps** — CAM for the linear probe, Grad-CAM for fine-tuned heads
- [x] **Fine-tuning loop** — `src/finetune.py`, augmentation on, lab + field
      measured every epoch
- [x] **Track B** — head-only fine-tune, augmentation on. 94.95% lab / 15.36%
      field. Against a matched 160px control: +1.09 field points, McNemar
      p = 0.125 — **no significant gain** from augmentation.
- [x] **Matched-resolution control** — frozen probe at 160px, so the Track B
      effect is measured against the right baseline rather than confounded with
      resolution.
- [x] **Paired significance test** — McNemar on identical field images
      (`src/paired_test.py`), so small differences are not reported as wins.
- [ ] **Track C** — EfficientNet-B0 @ 224 on a T4. Notebook written, **never
      executed** (no GPU here). Whether feature adaptation closes the gap is
      still untested.
- [ ] **Background-shortcut test** — re-run with backgrounds masked, to quantify
      how much of the lab accuracy is background rather than lesion
- [ ] Train/serve version pinning or ONNX export

## License

MIT.

Datasets: PlantVillage (Mohanty et al., 2016), CC-BY-SA-3.0. PlantDoc
(Singh et al., 2020), CC-BY-4.0 — not redistributed here; fetch it with the
commands above.

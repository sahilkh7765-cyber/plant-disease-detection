# Plant Leaf Disease Detection

Classifies a photo of a plant leaf into one of **38 PlantVillage classes** (14 crops, healthy + 26 diseases)
using transfer learning, plus a 39th class **"Not a leaf / unsupported"** for images that are not a supported leaf.
The app shows the top-3 predictions, a **Grad-CAM heatmap** of the image regions the model relied on, and a warning
when the top prediction is below 70% confidence.

- **Live demo (in-browser, static):** https://huggingface.co/spaces/sahilkh7765-cyber/plant-disease-detection.
  The model is exported to ONNX and runs **in your browser** with onnxruntime-web. It shows the top-3 predictions only, with no Grad-CAM,
  and no server is involved, so images aren't uploaded anywhere.
- **Full app with Grad-CAM:** the Gradio app (`app.py`) runs locally or via Docker (see below). It isn't hosted,
  because Gradio/Docker Spaces on Hugging Face need a paid plan.
- **Two deployed models, side by side** (both EfficientNet-B0; pick one or "Compare both" in the app and the browser demo):
  - **Model A** (38 classes, `models/model_38.pth`): **99.69% accuracy / 0.9947 macro F1** on the 8,146 held-out
    PlantVillage test leaves. Always names a crop disease, even for a car.
  - **Model B** (39 classes, `models/model_39.pth`): **99.55% / 0.9921** on the same leaves, and **99.2% of 500 held-out
    non-leaf/unsupported images rejected**, but it also rejected 6 of 7 real field photos of supported crops.
    See [Two models and what went wrong](#two-models-and-what-went-wrong).
- Stack: PyTorch, torchvision, Gradio, ONNX / onnxruntime-web, Docker

![Grad-CAM examples](docs/gradcam_examples.png)
*Top: test images (never seen during training). Bottom: Grad-CAM of the predicted class. Red = most important.*

## Results

All three models used the same setup: ImageNet-pretrained weights, full fine-tuning, 5 epochs, AdamW
(lr 1e-3, weight decay 1e-4), cosine LR schedule, batch size 64, mixed precision, seed 42, and the same
stratified 70/15/15 split (38,013 / 8,146 / 8,146 images).

| Model | Test accuracy | Macro F1 | Size (MB) | CPU ms / image (2 threads) | Training time (min) |
|---|---|---|---|---|---|
| MobileNetV2 | 99.40% | 0.9923 | 8.9 | 13.4 | 5.2 |
| ResNet18 | 99.50% | 0.9927 | 42.8 | 32.6 | 4.0 |
| **EfficientNet-B0** | **99.69%** | **0.9947** | 15.7 | 19.4 | 6.3 |

How these were measured:
- **Accuracy / macro F1:** on the test split, which was used only once, after training. The checkpoint was chosen by validation accuracy.
- **Size:** file size of the saved checkpoint (fp32 weights).
- **CPU time:** median of 100 single-image forward passes (batch 1, 224×224, after 10 warm-up runs), with PyTorch limited
  to 2 threads to resemble a free Hugging Face CPU Space. Measured on an AMD Ryzen 9 8945H laptop, so other hardware will differ.
  Pre-processing is not included.
- **Training time:** wall-clock time for 5 epochs (train + validation) on an RTX 4070 Laptop GPU (8 GB), with the dataset already in the OS file cache.
  (The very first run was slower, 7.4 min for MobileNetV2, because images were read from disk for the first time. MobileNetV2 was rerun for a fair comparison and got identical accuracy.)

**Build journal:** how this was built, including what went wrong: [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md).

Training curves and the confusion matrix for EfficientNet-B0: [history](docs/training_history_efficientnet.png),
[confusion matrix](docs/confusion_matrix_efficientnet.png). Raw numbers: [docs/comparison.csv](docs/comparison.csv).

### ONNX / browser version

`scripts/export_onnx.py` exports the EfficientNet-B0 checkpoint to ONNX (opset 17, fixed input 1×3×224×224,
normalisation done in JavaScript). The file is 15.5 MB. Checks I ran:
- **ONNX Runtime vs PyTorch** on the same 5 preprocessed test images (5 different classes): same top-1 for all 5,
  max absolute difference **1.96e-05** in logits and **3.93e-06** in probabilities.
- **Browser vs PyTorch**: the actual web page, run in headless Chrome on the 3 bundled examples (256×256 images), gave the same top-3 order, with a max
  probability difference of 2.4e-07.
- **Known difference:** for images that need real downscaling, the browser canvas resamples differently from PIL.
  On one test image (640×480), the top-3 classes and order were the same, but the top confidence was 98.8% in the browser vs 99.8% in
  PyTorch. Expect small confidence differences between the browser demo and the Python app.

## 39th class: "Not a leaf / unsupported"

The 38-class model always picks a crop disease. A red sports car came out as *Tomato healthy*: 62.3% in PyTorch, 56.5% in the
browser demo. On 500 unrelated images, **32.6% were confidently (≥ 70%) called a crop disease**. So I added a negative
class and retrained **EfficientNet-B0 only**, with the same setup (5 epochs, AdamW, cosine, batch 64, mixed precision, seed 42).

**Data for the new class** (6,044 images collected, never committed; see [sources and licences](#dataset-and-credits)):
COCO val2017 everyday scenes (2,500), DTD textures (1,200), Flowers-102 (1,600), and leaves of plants that are *not*
among the 14 crops: Folio (519, 26 species) and Swedish Leaf (225, 3 tree species). I excluded anything that could show a
supported crop: COCO images whose labels include apple/orange/broccoli/potted plant or whose captions mention a crop
(666 of 5,000), and 6 Folio species (bitter orange, pimento, Barbados cherry, star apple, sweet potato, eggplant). Every image
was converted to RGB and stored at 256×256 (short side 256, center crop), the same format as the PlantVillage
images, so the usual 224 crop is applied to both. Backgrounds are mixed: plain (Folio, Swedish) and messy
(COCO, Flowers, DTD).

**Split:** the original 38-class split (`outputs/split.json`) was left byte-for-byte unchanged. For the negatives (seed 42,
stratified by source), I first held out **500 images never used for training or validation**. I then capped the rest at
3 × the average leaf class (3 × 54,305 / 38 ≈ **4,287**) and split them 70/15/15 → 3,000 / 643 / 644. That's ~7% of the training
images, so I didn't use class weights or resampling. The new class gets index 38, so the 38 crop labels kept their indices.

| Metric | Old (38 classes) | New (39 classes) |
|---|---|---|
| Leaf test accuracy (8,146 images, 38 classes) | 99.69% | 99.55% ⚠️ |
| Leaf macro F1 (38 classes) | 0.9947 | 0.9921 ⚠️ |
| Leaves predicted "Not a leaf" (false reject) | 0.00% | 0.00% (0 of 8,146) |
| Leaves with top-1 < 0.70 (warning shown) | 0.28% | 0.41% |
| Held-out negatives predicted "Not a leaf" | 0.00% (no such class) | 99.20% |
| Held-out negatives with top-1 < 0.70 | 67.40% | 0.20% |
| Held-out negatives rejected or warned | 67.40% | 99.40% |
| **Held-out negatives confidently called a crop (≥ 0.70)** | **32.60%** | **0.60%** (3 of 500) |
| Red sports car photo | *Tomato healthy* 62.3% | *Not a leaf* 99.99% ✅ |
| Potato early blight **field photo** | *Potato early blight* 54.6% (right, but weak) | *Not a leaf* 99.99% ❌ |

(Generated by `python -m src.evaluate --compare-neg`, also in [docs/comparison_negatives.md](docs/comparison_negatives.md). Photo
results are from PyTorch; the old browser demo gave 56.5% / 64.8% for the same two photos because it resizes differently.)

What this shows:
- ⚠️ **Small drop on the leaves:** 37 errors instead of 25 (out of 8,146). The new mistakes are mostly *Potato late blight →
  Tomato late blight* (7) and *Potato healthy → Pepper healthy* (3). This is one run with one seed, so I can't say how much is a real
  side effect of the new class and how much is run-to-run noise.
- **Much better on unrelated images:** confident wrong answers on the held-out negatives dropped from 32.6% to 0.6%.
  The 3 that got through: an elephant in grass (*Corn Northern Leaf Blight* 96%), a scaly texture (*Cherry powdery mildew*
  76%) and a painting of a forest (*Corn gray leaf spot* 86%). A fourth, a coleus leaf, was predicted *Strawberry leaf scorch*
  at 53%, so it got the low-confidence warning. Rejection per source: Flowers 100%, Swedish 100%, COCO 99.5%, DTD 98.0%, Folio 97.7%
  (100% for Folio counting the warning).
- ❌ **The real field photo of a supported crop is now rejected.** No PlantVillage leaf in the test set was rejected (0 of
  8,146), but the one real-world photo of potato early blight was rejected at 99.99%. My reading: the new class has
  largely learned *"doesn't look like a PlantVillage lab photo"*, not *"not a supported leaf"*. For a field photo,
  "Not a leaf" is arguably more honest than a weak guess, but it's still the wrong label. One photo is not a measurement; a proper
  field test set is needed (see Limitations).
- **Size and speed are unchanged:** same architecture, 15.7 MB checkpoint, 15.5 MB ONNX. Training took 7.0 min (vs 6.3 min) because there
  are 3,000 more training images. The CPU timing for this checkpoint came out at 13.4 ms vs 19.4 ms for the old one. That's the same
  network, so the gap is timing variation between runs on my laptop, not a real speed-up.

**This reduces, but does not eliminate, confident wrong answers on unseen objects.** The held-out negatives come from
the *same five sources* as the training negatives, so 99.2% overestimates how well it rejects truly new kinds of
images. The elephant and the painting show it can still be confidently wrong. **The 0.70 confidence warning is a simple heuristic,
not a real out-of-distribution detector.** Softmax confidence can be high on images unlike anything in training, as the old
model's 32.6% shows.

**ONNX check for the 39-class model:** same top-1 as PyTorch on 7/7 images (5 test leaves + 2 held-out negatives), max
difference **1.81e-05** (logits) / **6.56e-07** (probabilities). I checked the browser demo locally in headless Chrome (examples, the
two photos and the coleus leaf, including the warning) and checked the live Space files byte-for-byte against the local ones.

## Two models and what went wrong

I kept both EfficientNet-B0 checkpoints and ship them together, because neither one is clearly better. Each fixes a different
failure, and the comparison is the most honest summary of what I learned.

**Why Model B was built.** Model A (38 classes) always picks a crop disease. On 500 held-out unrelated images, **32.6% were confidently
(≥ 0.70) called a crop disease**, and a red sports car came out as *Tomato healthy* at 62.3%.

**What it fixed.** With the extra "Not a leaf / unsupported" class, confident wrong answers on those held-out unrelated images
dropped from **32.6% to 0.6%** (3 of 500), with no PlantVillage test leaf rejected (0 of 8,146). Details are in the section above.

**What it broke.** Real photos of *supported* crops taken outside the lab are now mostly rejected as "Not a leaf". To check this,
I ran both models on a **small informal field-photo test**: 7 web photos of supported crops plus 1 non-leaf photo (the sports car).
Five crop photos came from university extension pages (Cornell, UMD, NC State), picked as the first reasonable leaf photo on
each page before running any model. The other two (grape black rot, potato early blight in a field) I added by hand. They are copyrighted, so they are kept only on my machine
(`test_images/` is git-ignored) and are **not** in this repo. True labels come from the filenames. `python scripts/field_test.py`
writes `outputs/field_test.csv`.

**This is not a benchmark:** one photo per class, chosen by availability, n = 8. The numbers only show the pattern.

| Field photo (true label) | Model A top-1 | Model B top-1 |
|---|---|---|
| Apple scab (leaf on tree) | ❌ Apple healthy 87.5% | 🚫 Not a leaf 98.0% |
| Grape black rot (leaf on vine) | ✅ Grape black rot 80.1% | 🚫 Not a leaf 100.0% |
| Pepper bacterial spot (leaf on plant) | ✅ Pepper bacterial spot 27.2% ⚠️ | 🚫 Not a leaf 93.1% |
| Potato early blight (field) | ✅ Potato early blight 54.6% ⚠️ | 🚫 Not a leaf 100.0% |
| Potato late blight (detached leaf on blue cloth) | ❌ Pepper healthy 17.2% ⚠️ | 🚫 Not a leaf 99.9% |
| Strawberry leaf scorch (tray of plants) | ✅ Strawberry leaf scorch 42.6% ⚠️ | 🚫 Not a leaf 99.2% |
| Tomato Septoria leaf spot (single leaf, white background) | ❌ Tomato early blight 93.4% | ❌ Grape black rot 91.5% |
| Sports car (not a leaf) | ❌ Tomato healthy 62.3% ⚠️ | ✅ Not a leaf 100.0% |

✅ correct · ❌ wrong · 🚫 rejected as "Not a leaf" · ⚠️ top-1 below 0.70, so the app shows a low-confidence warning. PyTorch numbers;
the browser demo can differ by a few points because it resizes differently.

**Counts (n = 7 crop photos):** Model A correct **4**, wrong 3 (3 of the 4 correct ones were below 0.70 confidence).
Model B correct **0**, rejected **6**, wrong 1. **Non-leaf photo (n = 1):** Model B rejected it; Model A named a disease (with the warning).

**Likely cause (a hypothesis, not proven).** All 38 crop classes come from PlantVillage lab photos: one detached leaf, centred,
on a plain background. Every training example of "Not a leaf" came from somewhere else. So the cheapest feature for the network
is probably *"doesn't look like a PlantVillage lab photo"* rather than *"not one of the supported leaves"*. Two observations fit this:
- **What gets rejected:** every photo with a natural background (leaf on the plant, field, tray of plants, blue cloth) was rejected.
- **What doesn't:** the one photo that looks most like PlantVillage (a single leaf on a plain white surface) was **not** rejected,
  but was confidently mislabelled.

With 7 photos I can't separate this from other explanations (lighting, camera, image size). Testing it would need a proper field set and
the experiments below.

**What I'd do next:**
- **Train on real field photos of the 14 crops.** Datasets such as PlantDoc have field images of several of these crops. First check the
  licence and how its classes map to the 38 PlantVillage ones (not all overlap), and keep a field test set that is never trained on.
- **Background-augmentation experiments.** Paste PlantVillage leaves onto random natural backgrounds, so that "plain background"
  stops being a shortcut for the crop classes. Then check whether field-photo rejection drops while unrelated images are still rejected.
- **Grouped splits.** Split by physical leaf (and by source for the negatives) instead of by image, so near-duplicates can't sit in
  both train and test and inflate the scores.

## Analysis

- **All three models reach >99% test accuracy in 5 epochs.** PlantVillage is a relatively easy benchmark: one leaf per
  image, centred, on a plain background, with consistent lighting. The differences between the models are small
  (49 vs 41 vs 25 errors out of 8,146), and with a single seed I can't claim they are statistically significant.
- **EfficientNet-B0 was chosen for deployment.** It had the fewest errors and the best macro F1, it is 2.7× smaller than ResNet18, and it ran about 1.7× faster on CPU in
  this test. MobileNetV2 is the smallest and fastest (8.9 MB, 13.4 ms) and would be the choice for a phone or
  microcontroller-class device, at the cost of about twice as many errors.
- **ResNet18 trained fastest on the GPU despite being the largest.** My guess (not profiled) is that its plain 3×3 convolutions
  use the GPU well, while the depthwise convolutions in MobileNet/EfficientNet are memory-bound. On CPU, ResNet18 was the slowest.
- **Where the models fail:** almost all errors are between visually similar diseases of the same crop:
  - Corn: *Northern Leaf Blight* ↔ *Cercospora / Gray leaf spot* (9 of EfficientNet-B0's 25 errors, 8 of ResNet18's 41)
  - Tomato: *Early blight* ↔ *Late blight* (5 for EfficientNet-B0, 8 for ResNet18)
  - MobileNetV2 specifically: 21 of its 49 errors were *Spider mites* predicted as *Target spot*.
- **Macro F1 is a bit lower than accuracy** because the dataset is imbalanced (152 images of *Potato healthy* vs
  5,507 of *Orange Haunglongbing*). A few mistakes on a small class lower its F1 much more.
- **Grad-CAM** mostly highlights the lesions and the leaf itself, not the background. That's a good sign, but not proof
  that the model never uses background cues (see Limitations).

## Limitations (please read)

- **Lab images ≠ field images.** PlantVillage photos were taken in controlled conditions: a single detached leaf on a uniform
  background. The original PlantVillage paper (Mohanty et al., 2016) reported that accuracy fell to about 31% when their
  model was tested on images from other sources (cluttered backgrounds, several leaves, shadows, different cameras). **I have no proper
  field-photo test set, so the >99% figures only apply to PlantVillage-style images.** In a small informal test (7 web photos
  of supported crops), Model B rejected 6 as "Not a leaf", and Model A got 4 right, mostly with low confidence
  (see [Two models and what went wrong](#two-models-and-what-went-wrong)).
- **Possible optimistic bias in the split.** PlantVillage often has several photos of the same physical leaf.
  I used a random stratified split (as specified), not a split grouped by leaf, so near-duplicate images of one leaf can end up in both train and
  test. This likely inflates test accuracy somewhat.
- **"Not a leaf" is not real unknown detection.** The 39th class was trained on five specific image sources and tested on
  more images from the same sources. It reduces but does not eliminate confident wrong answers: an elephant photo still came out
  as corn leaf blight at 96%. A disease of a supported crop that isn't among the 38 classes (or a different crop that looks like
  PlantVillage) can still get a confident wrong label. The <0.70 warning is a heuristic, not an out-of-distribution detector.
- **Negative data is limited.** Flavia (planned as ~1,600 plain-background leaves of other plants) couldn't be downloaded:
  SourceForge returned HTTP 403. STL-10 was skipped on purpose (96 px images would have to be upscaled, so the model might learn "blurry =
  not a leaf"). So only 744 plain-background leaves of unsupported plants were used, and 1,257 of the 6,044 collected negatives were left
  out by the 3× cap.
- **Single run.** One seed, 5 epochs, no hyperparameter tuning. The ranking between the models, and the small leaf accuracy drop
  of the 39-class model, could change with different seeds or longer training.
- **Not a diagnostic tool.** This is a student project for learning. Don't make agricultural decisions based on it.

## Project structure

```
src/
  config.py      paths, seed, hyperparameters
  dataset.py     stratified 70/15/15 split (cached in outputs/split.json), transforms, DataLoaders
  model.py       MobileNetV2 / ResNet18 / EfficientNet-B0 with a new classification head
  train.py       training loop (AdamW, cosine LR, mixed precision), --subset for quick tests, --negatives for 39 classes
  evaluate.py    test accuracy, macro F1, confusion matrix, size, CPU latency, --compare table,
                 --rejection / --compare-neg for the "Not a leaf" metrics
  gradcam.py     Grad-CAM with hooks (no extra library)
  predict.py     load checkpoint + top-k prediction (also a CLI), warning text, compare_models() for A vs B
scripts/
  download_data.py   downloads PlantVillage from Hugging Face (no login needed)
  download_negatives.py  builds data/negatives/ for the "Not a leaf" class (COCO, DTD, Flowers-102, Folio, Swedish Leaf)
  make_examples.py   example images + Grad-CAM figure
  export_onnx.py     export both models to ONNX + parity check against PyTorch
  field_test.py      informal field-photo test of both models -> outputs/field_test.csv (photos not in the repo)
  deploy_space.ps1   upload space_static/ to a free static Hugging Face Space
space_static/    in-browser demo: index.html, app.js, model_38.onnx / model_39.onnx, class_names_38/39.json, Space README
app.py           Gradio app: Model A, Model B or Compare both (top-3 + Grad-CAM for each), local / Docker
tests/           pytest: model loads, output shape, probabilities sum to 1, Grad-CAM, warnings, negative split, ONNX,
                 both shipped checkpoints (38 / 39 classes) and compare_models()
models/model_38.pth   Model A: 38-class EfficientNet-B0 checkpoint (16 MB)
models/model_39.pth   Model B: 39-class EfficientNet-B0 checkpoint (16 MB)
```

## How to reproduce

Windows / PowerShell, Python 3.12, NVIDIA GPU recommended for training.

```powershell
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-dev.txt

python scripts/download_data.py          # ~850 MB download -> data/plantvillage (54,305 images, 38 classes)

# quick smoke test first
python -m src.train --model mobilenet --epochs 1 --subset 500

# full runs (same setup for all three)
python -m src.train --model mobilenet --epochs 5
python -m src.train --model resnet18 --epochs 5
python -m src.train --model efficientnet --epochs 5
python -m src.evaluate --model mobilenet
python -m src.evaluate --model resnet18
python -m src.evaluate --model efficientnet
python -m src.evaluate --compare         # writes outputs/comparison.md

# 39th class "Not a leaf / unsupported" (deployed model)
python scripts/download_negatives.py     # ~4 GB of downloads -> data/negatives/ (6,044 images, git-ignored)
python -m src.train --model efficientnet --negatives --epochs 1 --subset 500   # smoke test
python -m src.train --model efficientnet --negatives --epochs 5
python -m src.evaluate --model efficientnet --negatives
python -m src.evaluate --rejection efficientnet        # old model: leaf + rejection metrics
python -m src.evaluate --rejection efficientnet_neg    # new model
python -m src.evaluate --compare-neg                   # writes outputs/comparison_negatives.md
python scripts/field_test.py                           # both models on your own photos in test_images/ (e.g. apple_scab_1.jpg)

pytest
python app.py                            # http://localhost:7860
```

Single image from the command line:

```powershell
python -m src.predict examples\tomato_0.jpg                            # Model B (default)
python -m src.predict examples\tomato_0.jpg --ckpt models\model_38.pth  # Model A
python -m src.gradcam examples\tomato_0.jpg --out cam.png
```

### Browser demo (ONNX)

```powershell
pip install onnx onnxruntime
python scripts/export_onnx.py                          # writes space_static/model_38.onnx, model_39.onnx + class lists
python -m http.server 8000 --directory space_static    # open http://localhost:8000
.\scripts\deploy_space.ps1 -User <your-hf-username>    # after logging in yourself with: hf auth login
```

### Docker (CPU, full Gradio app with Grad-CAM)

```powershell
docker build -t plant-disease .
docker run -p 7860:7860 plant-disease
```

## Dataset and credits

- PlantVillage dataset: Hughes & Salathé (2015). Mohanty, Hughes & Salathé, *Using Deep Learning for Image-Based Plant
  Disease Detection*, Frontiers in Plant Science, 2016. Downloaded from the Hugging Face mirror
  [`BrandonFors/Plant-Diseases-PlantVillage-Dataset`](https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset) (CC0). Its train/test files were merged and re-split here.
- **Negative class ("Not a leaf / unsupported").** None of these images is in this repo; `scripts/download_negatives.py` downloads them
  into the git-ignored `data/negatives/`. Licences are as stated by each source. Where a source gives none, I say so:

  | Source | Images used | Where from | Licence / terms |
  |---|---|---|---|
  | COCO val2017 (Lin et al., 2014) | 2,500 | images.cocodataset.org | Annotations CC BY 4.0. **Images keep their individual Flickr licences** (listed in the COCO annotation files) |
  | DTD, Describable Textures (Cimpoi et al., 2014) | 1,200 | HF mirror [`tanganke/dtd`](https://huggingface.co/datasets/tanganke/dtd) of the [original](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | Original: "made available to the computer vision community for research purposes". No formal licence |
  | Oxford Flowers-102 (Nilsback & Zisserman, 2008) | 1,600 | HF mirror [`nkirschi/oxford-flowers`](https://huggingface.co/datasets/nkirschi/oxford-flowers) of the [original](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | No licence stated by the authors (mirror tagged "unknown") |
  | Folio (Pudaruth, 2015) | 519 | [UCI ML Repository](https://archive.ics.uci.edu/dataset/338/folio) | CC BY 4.0 |
  | Swedish Leaf (Söderkvist, 2001), species 5, 7, 11 | 225 | [Linköping University CVL](https://cvl.isy.liu.se/research/datasets/swedish-leaf) | No licence stated (citation requested) |

  The DTD and Flowers-102 mirrors were used because the official Oxford server only gave ~80–100 KB/s. Both mirrors match the
  official image counts exactly (DTD 5,640 / 47 classes, Flowers-102 8,189 / 102 classes). None of the 102 flower classes is one of the
  14 crops; "grape hyacinth", "corn poppy", "orange dahlia" and "thorn apple" only share a word with a crop name. Flavia
  (SourceForge) was planned but refused the download (HTTP 403).
- Grad-CAM: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Pretrained weights: torchvision (ImageNet-1k).

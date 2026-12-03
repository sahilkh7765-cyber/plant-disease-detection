# Plant Leaf Disease Detection

Classifies a photo of a plant leaf into one of **38 PlantVillage classes** (14 crops, healthy + 26 diseases)
using transfer learning. The app shows the top-3 predictions and a **Grad-CAM heatmap**, which shows the image
regions the model relied on.

- **Live demo (in-browser, static):** https://huggingface.co/spaces/sahilkh7765-cyber/plant-disease-detection.
  The model is exported to ONNX and runs **in your browser** with onnxruntime-web. It shows the top-3 predictions only, with no Grad-CAM,
  and no server is involved, so images aren't uploaded anywhere.
- **Full app with Grad-CAM:** the Gradio app (`app.py`) runs locally or via Docker (see below). It isn't hosted,
  because Gradio/Docker Spaces on Hugging Face need a paid plan.
- **Best model:** EfficientNet-B0, **99.69% test accuracy / 0.9947 macro F1** on a held-out PlantVillage test split (8,146 images)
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
  model was tested on images from other sources (cluttered backgrounds, several leaves, shadows, different cameras). **I did not test on field photos, so
  the 99.7% figure only applies to PlantVillage-style images.**
- **Possible optimistic bias in the split.** PlantVillage often has several photos of the same physical leaf.
  I used a random stratified split (as specified), not a split grouped by leaf, so near-duplicate images of one leaf can end up in both train and
  test. This likely inflates test accuracy somewhat.
- **Closed set.** The model always outputs one of the 38 classes, even for a photo of a cat, a different crop or a
  disease it never saw. There is no "unknown" detection.
- **Single run.** One seed, 5 epochs, no hyperparameter tuning. The ranking between the models could change with
  different seeds or longer training.
- **Not a diagnostic tool.** This is a student project for learning. Don't make agricultural decisions based on it.

## Project structure

```
src/
  config.py      paths, seed, hyperparameters
  dataset.py     stratified 70/15/15 split (cached in outputs/split.json), transforms, DataLoaders
  model.py       MobileNetV2 / ResNet18 / EfficientNet-B0 with a new 38-class head
  train.py       training loop (AdamW, cosine LR, mixed precision), --subset for quick tests
  evaluate.py    test accuracy, macro F1, confusion matrix, size, CPU latency, --compare table
  gradcam.py     Grad-CAM with hooks (no extra library)
  predict.py     load checkpoint + top-k prediction (also a CLI)
scripts/
  download_data.py   downloads PlantVillage from Hugging Face (no login needed)
  make_examples.py   example images + Grad-CAM figure
  export_onnx.py     export to ONNX + parity check against PyTorch
  deploy_space.ps1   upload space_static/ to a free static Hugging Face Space
space_static/    in-browser demo: index.html, app.js, model.onnx, class_names.json, Space README
app.py           Gradio app (top-3 + Grad-CAM), local / Docker
tests/           pytest: model loads, output shape, probabilities sum to 1, Grad-CAM shape
models/best_model.pth   deployed EfficientNet-B0 checkpoint (16 MB)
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

pytest
python app.py                            # http://localhost:7860
```

Single image from the command line:

```powershell
python -m src.predict examples\tomato_0.jpg
python -m src.gradcam examples\tomato_0.jpg --out cam.png
```

### Browser demo (ONNX)

```powershell
pip install onnx onnxruntime
python scripts/export_onnx.py                          # writes space_static/model.onnx + class_names.json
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
- Grad-CAM: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Pretrained weights: torchvision (ImageNet-1k).

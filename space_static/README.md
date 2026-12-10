---
title: Plant Disease Detection
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
---

# Plant leaf disease detection (in-browser demo)

Three EfficientNet-B0 models trained on PlantVillage, exported to ONNX and run in the browser with
[onnxruntime-web](https://onnxruntime.ai/). No server, so the image never leaves your device.

- **Model A:** 38 classes. Always names a crop disease.
- **Model B:** 39 classes. Adds "Not a leaf / unsupported". Rejects most non-leaf images, but also rejects many real
  field photos of supported crops (6 of 7 in a small informal test).
- **Model C:** 38 classes, field-tuned experiment (strong augmentation, leaves pasted onto real backgrounds, label
  smoothing). On 2,323 PlantDoc field photos: 24.9% mean accuracy over 3 training seeds vs 20.3% for Model A. On the
  held-out 236 PlantDoc photos: 31.8% vs 28.4%, which is **not** a statistically significant difference.
- **Compare all:** top-3 of each model side by side.

A warning is shown when the top prediction is below 70% confidence. This is a rough heuristic, not a calibrated threshold.

This static version shows the top-3 predictions only. The full Gradio app with Grad-CAM heatmaps, the training code,
results and limitations are on GitHub: https://github.com/sahilkh7765-cyber/plant-disease-detection

**Limitations:** the model was trained on lab photos (single leaf, plain background). Real field photos, even of
supported crops, are often rejected as "Not a leaf" or misclassified. The extra class reduces, but does not
eliminate, confident wrong answers on unrelated images. This is not a diagnostic tool.

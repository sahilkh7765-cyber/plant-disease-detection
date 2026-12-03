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

EfficientNet-B0 trained on PlantVillage (38 classes) plus a 39th "Not a leaf / unsupported" class, exported to ONNX
and run in the browser with [onnxruntime-web](https://onnxruntime.ai/). No server, so the image never leaves your device.
A warning is shown when the top prediction is below 70% confidence.

This static version shows the top-3 predictions only. The full Gradio app with Grad-CAM heatmaps, the training code,
results and limitations are on GitHub: https://github.com/sahilkh7765-cyber/plant-disease-detection

**Limitations:** the model was trained on lab photos (single leaf, plain background). Real field photos, even of
supported crops, are often rejected as "Not a leaf" or misclassified. The extra class reduces, but does not
eliminate, confident wrong answers on unrelated images. This is not a diagnostic tool.

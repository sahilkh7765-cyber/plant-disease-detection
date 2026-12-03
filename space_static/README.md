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

EfficientNet-B0 trained on PlantVillage (38 classes), exported to ONNX and run in the browser with
[onnxruntime-web](https://onnxruntime.ai/). No server, so the image never leaves your device.

This static version shows the top-3 predictions only. The full Gradio app with Grad-CAM heatmaps, the training code,
results and limitations are on GitHub: https://github.com/sahilkh7765-cyber/plant-disease-detection

**Limitation:** the model was trained on lab photos (single leaf, plain background). Field photos will often be
misclassified. This is not a diagnostic tool.

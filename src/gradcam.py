"""Minimal Grad-CAM (Selvaraju et al., 2017) using forward/backward hooks.

Example: python -m src.gradcam path/to/leaf.jpg --out cam.png
"""
import argparse

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src import config
from src.model import get_target_layer
from src.predict import load_model, preprocess, pretty


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()
        # tensor hook catches the gradient flowing back into this layer's output
        out.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def remove(self):
        self.handle.remove()

    def __call__(self, x, class_idx=None):
        """Returns (heatmap HxW in [0,1], predicted class index)."""
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        logits[0, class_idx].backward()

        # channel weights = global-average-pooled gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx


def overlay(pil_img, cam, alpha=0.45):
    """Blend a jet-coloured heatmap over the (center-cropped) input image."""
    img = pil_img.convert("RGB")
    # match the eval transform: resize short side, then center crop
    w, h = img.size
    s = config.RESIZE_SIZE / min(w, h)
    img = img.resize((round(w * s), round(h * s)))
    w, h = img.size
    left, top = (w - config.IMG_SIZE) // 2, (h - config.IMG_SIZE) // 2
    img = img.crop((left, top, left + config.IMG_SIZE, top + config.IMG_SIZE))

    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    blended = (1 - alpha) * np.asarray(img) / 255.0 + alpha * heat
    return Image.fromarray((blended * 255).astype(np.uint8))


def explain(model, model_name, pil_img):
    """Convenience wrapper: Grad-CAM overlay image + predicted class index."""
    cam_fn = GradCAM(model, get_target_layer(model, model_name))
    x = preprocess(pil_img).to(next(model.parameters()).device)
    try:
        with torch.enable_grad():  # caller may be inside no_grad (e.g. Gradio)
            cam, idx = cam_fn(x)
    finally:
        cam_fn.remove()  # don't stack hooks on repeated calls
    return overlay(pil_img, cam), idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--ckpt", default=str(config.BEST_MODEL_PATH))
    parser.add_argument("--out", default="gradcam.png")
    args = parser.parse_args()

    model, class_names, model_name = load_model(args.ckpt)
    img, idx = explain(model, model_name, Image.open(args.image))
    img.save(args.out)
    print(f"Predicted: {pretty(class_names[idx])}. Heatmap saved to {args.out}")


if __name__ == "__main__":
    main()

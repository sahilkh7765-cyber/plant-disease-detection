"""Load a checkpoint and predict top-k classes for a single image.

Example: python -m src.predict path/to/leaf.jpg
"""
import argparse

import torch
from PIL import Image

from src import config
from src.dataset import get_transforms
from src.model import build_model


def load_model(ckpt_path=config.BEST_MODEL_PATH, device="cpu"):
    """Returns (model, class_names, model_name). Weights are rebuilt without downloading ImageNet ones."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["class_names"], ckpt["model_name"]


def preprocess(pil_img):
    return get_transforms(train=False)(pil_img.convert("RGB")).unsqueeze(0)


LOW_CONF_MESSAGE = "Low confidence: this may not be a supported leaf or crop."


def is_low_confidence(top, threshold=config.LOW_CONF):
    """top = predict() output. A heuristic warning only, not a real out-of-distribution detector."""
    return top[0][1] < threshold


def pretty(name):
    # "Tomato___Early_blight" -> "Tomato - Early blight"
    if name == config.NEG_CLASS:
        return config.NEG_PRETTY
    plant, _, disease = name.partition("___")
    return f"{plant.replace('_', ' ')} - {disease.replace('_', ' ')}".strip(" -")


@torch.no_grad()
def predict(model, class_names, pil_img, top_k=3):
    """Returns a list of (class_name, probability), highest first."""
    device = next(model.parameters()).device
    probs = torch.softmax(model(preprocess(pil_img).to(device)), dim=1)[0]
    top = torch.topk(probs, k=min(top_k, len(class_names)))
    return [(class_names[i], p.item()) for p, i in zip(top.values, top.indices)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--ckpt", default=str(config.BEST_MODEL_PATH))
    args = parser.parse_args()

    model, class_names, _ = load_model(args.ckpt)
    top = predict(model, class_names, Image.open(args.image))
    for name, p in top:
        print(f"{p:6.2%}  {pretty(name)}")
    if is_low_confidence(top):
        print(LOW_CONF_MESSAGE)


if __name__ == "__main__":
    main()

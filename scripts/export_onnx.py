"""Export the deployed checkpoints to ONNX for the in-browser (static) demo, and check them against PyTorch.

Each ONNX model takes an already-normalised 1x3x224x224 float tensor and returns 38 (Models A and C)
or 39 (Model B) logits. Resizing, cropping and ImageNet normalisation happen in JavaScript
(space_static/app.js).

Run: python scripts/export_onnx.py            (all models)
     python scripts/export_onnx.py --model C  (only one)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.predict import load_model, preprocess  # noqa: E402

OUT_DIR = config.ROOT / "space_static"
N_CHECK = 5
# A and C both have 38 classes, so file names are per model, not per class count.
# C shares the class list file with A (same labels, same order).
ONNX_FILES = {
    "A": ("model_38.onnx", "class_names_38.json"),
    "B": ("model_39.onnx", "class_names_39.json"),
    "C": ("model_38_field.onnx", "class_names_38.json"),
}


def export(model, path):
    dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    torch.onnx.export(
        model, dummy, str(path),
        opset_version=17,
        input_names=["input"], output_names=["logits"],
        dynamo=False,  # classic exporter: one self-contained .onnx file, fixed input shape
    )


def check_against_pytorch(model, class_names, path):
    """Run the same 5 test images (+2 held-out negatives for the 39-class model) through PyTorch and ONNX Runtime."""
    split = json.loads(config.SPLIT_FILE.read_text())
    # take test images from 5 different classes
    picks, seen = [], set()
    for rel, label in split["test"]:
        if label not in seen:
            picks.append(rel)
            seen.add(label)
        if len(picks) == N_CHECK:
            break
    picks = [config.DATA_DIR / p for p in picks]
    if config.NEG_CLASS in class_names and config.NEG_SPLIT_FILE.exists():
        hold = json.loads(config.NEG_SPLIT_FILE.read_text())["holdout"]
        picks += [config.NEG_DIR / hold[0][0], config.NEG_DIR / hold[-1][0]]

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_logit_diff, max_prob_diff, agree = 0.0, 0.0, 0
    for img_path in picks:
        x = preprocess(Image.open(img_path))
        with torch.no_grad():
            pt = model(x).numpy()[0]
        ox = sess.run(["logits"], {"input": x.numpy()})[0][0]
        pt_p, ox_p = softmax(pt), softmax(ox)
        max_logit_diff = max(max_logit_diff, float(np.abs(pt - ox).max()))
        max_prob_diff = max(max_prob_diff, float(np.abs(pt_p - ox_p).max()))
        agree += int(pt.argmax() == ox.argmax())
        name = f"{img_path.parent.name}/{img_path.name}"
        print(f"{name:60s} pytorch: {class_names[pt.argmax()]:40s} onnx: {class_names[ox.argmax()]}")
    print(f"\nTop-1 agreement: {agree}/{len(picks)}")
    print(f"Max abs difference  logits: {max_logit_diff:.2e}   probabilities: {max_prob_diff:.2e}")
    return max_logit_diff, max_prob_diff, agree, len(picks)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def export_one(key):
    """Export config.MODELS[key] to space_static/<ONNX_FILES[key]>, then check it."""
    label, ckpt = config.MODELS[key]
    model, class_names, model_name = load_model(ckpt, device="cpu")
    onnx_name, classes_name = ONNX_FILES[key]
    onnx_path, classes_path = OUT_DIR / onnx_name, OUT_DIR / classes_name
    print(f"\n=== {label}: {model_name} ({len(class_names)} classes) -> {onnx_path.name}")
    # a shared class list must not silently change under the other model
    if classes_path.exists() and json.loads(classes_path.read_text()) != class_names:
        sys.exit(f"{classes_path.name} exists with a different class list")
    export(model, onnx_path)
    if not classes_path.exists():
        classes_path.write_text(json.dumps(class_names, indent=1))
    print(f"ONNX size: {onnx_path.stat().st_size / 1024**2:.1f} MB")

    logit_diff, _, agree, n_img = check_against_pytorch(model, class_names, onnx_path)
    if agree != n_img or logit_diff > 1e-3:
        sys.exit(f"{label}: ONNX output does not match PyTorch closely enough")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(config.MODELS), help="default: export all")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    for key in [args.model] if args.model else sorted(config.MODELS):
        export_one(key)


if __name__ == "__main__":
    main()

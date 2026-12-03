"""Export the deployed checkpoint to ONNX for the in-browser (static) demo, and check it matches PyTorch.

The ONNX model takes an already-normalised 1x3x224x224 float tensor and returns 38 logits.
Resizing, cropping and ImageNet normalisation happen in JavaScript (space_static/app.js).

Run: python scripts/export_onnx.py
"""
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
ONNX_PATH = OUT_DIR / "model.onnx"
N_CHECK = 5


def export(model, path):
    dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    torch.onnx.export(
        model, dummy, str(path),
        opset_version=17,
        input_names=["input"], output_names=["logits"],
        dynamo=False,  # classic exporter: one self-contained .onnx file, fixed input shape
    )


def check_against_pytorch(model, class_names, path):
    """Run the same 5 test images through PyTorch and ONNX Runtime and compare."""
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
    # also check 2 held-out negatives when the 39-class model is exported
    if config.NEG_CLASS in class_names and config.NEG_SPLIT_FILE.exists():
        hold = json.loads(config.NEG_SPLIT_FILE.read_text())["holdout"]
        picks += [config.NEG_DIR / hold[0][0], config.NEG_DIR / hold[-1][0]]

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_logit_diff, max_prob_diff, agree = 0.0, 0.0, 0
    for path in picks:
        x = preprocess(Image.open(path))
        with torch.no_grad():
            pt = model(x).numpy()[0]
        ox = sess.run(["logits"], {"input": x.numpy()})[0][0]
        pt_p, ox_p = softmax(pt), softmax(ox)
        max_logit_diff = max(max_logit_diff, float(np.abs(pt - ox).max()))
        max_prob_diff = max(max_prob_diff, float(np.abs(pt_p - ox_p).max()))
        agree += int(pt.argmax() == ox.argmax())
        name = f"{path.parent.name}/{path.name}"
        print(f"{name:60s} pytorch: {class_names[pt.argmax()]:40s} onnx: {class_names[ox.argmax()]}")
    print(f"\nTop-1 agreement: {agree}/{len(picks)}")
    print(f"Max abs difference  logits: {max_logit_diff:.2e}   probabilities: {max_prob_diff:.2e}")
    return max_logit_diff, max_prob_diff, agree, len(picks)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def main():
    OUT_DIR.mkdir(exist_ok=True)
    model, class_names, model_name = load_model(config.BEST_MODEL_PATH, device="cpu")
    print(f"Exporting {model_name} ({len(class_names)} classes) to {ONNX_PATH}")
    export(model, ONNX_PATH)
    (OUT_DIR / "class_names.json").write_text(json.dumps(class_names, indent=1))
    print(f"ONNX size: {ONNX_PATH.stat().st_size / 1024**2:.1f} MB")

    logit_diff, _, agree, n = check_against_pytorch(model, class_names, ONNX_PATH)
    if agree != n or logit_diff > 1e-3:
        sys.exit("ONNX output does not match PyTorch closely enough")


if __name__ == "__main__":
    main()

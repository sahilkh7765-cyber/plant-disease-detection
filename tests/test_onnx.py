"""ONNX export gives the same output as PyTorch (random weights, so no checkpoint needed)."""
import numpy as np
import pytest
import torch

ort = pytest.importorskip("onnxruntime")  # skip if the browser-export extras aren't installed

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from export_onnx import export  # noqa: E402

from src.model import build_model  # noqa: E402


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = build_model("efficientnet", 38, pretrained=False).eval()
    path = tmp_path / "model.onnx"
    export(model, path)

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(x).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input": x.numpy()})[0]

    assert got.shape == (1, 38)
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_static_space_has_a_file_per_model():
    from export_onnx import ONNX_FILES
    from src import config

    assert set(ONNX_FILES) == set(config.MODELS)
    onnx_names = [onnx for onnx, _ in ONNX_FILES.values()]
    assert len(set(onnx_names)) == len(onnx_names)  # A and C both have 38 classes: no shared .onnx
    for onnx, classes in ONNX_FILES.values():
        assert (config.ROOT / "space_static" / onnx).exists()
        assert (config.ROOT / "space_static" / classes).exists()


def test_shipped_model_c_onnx_matches_checkpoint():
    from src import config
    from src.predict import load_model

    model, class_names, _ = load_model(config.MODEL_38_FIELD_PATH, "cpu")
    torch.manual_seed(1)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(x).numpy()
    sess = ort.InferenceSession(str(config.ROOT / "space_static" / "model_38_field.onnx"),
                                providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"input": x.numpy()})[0]
    assert got.shape == (1, len(class_names)) == (1, 38)
    np.testing.assert_allclose(got, expected, atol=1e-3)
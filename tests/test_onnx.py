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

"""Basic sanity checks for model building, checkpoint loading and prediction.

Uses randomly initialised weights in a temp checkpoint, so it works on a clean clone
(no dataset, no trained model, no internet needed).
"""
import numpy as np
import pytest
import torch
from PIL import Image

from src.gradcam import explain
from src.model import build_model
from src.predict import load_model, predict

NUM_CLASSES = 38
CLASS_NAMES = [f"Plant{i}___disease{i}" for i in range(NUM_CLASSES)]


@pytest.fixture(params=["mobilenet", "resnet18", "efficientnet"])
def ckpt_path(request, tmp_path):
    model = build_model(request.param, NUM_CLASSES, pretrained=False)
    path = tmp_path / f"{request.param}.pth"
    torch.save({"model_name": request.param, "class_names": CLASS_NAMES, "state_dict": model.state_dict()}, path)
    return path


@pytest.fixture
def leaf_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))


def test_model_loads(ckpt_path):
    model, class_names, _ = load_model(ckpt_path)
    assert len(class_names) == NUM_CLASSES
    assert not model.training  # must be in eval mode for inference


def test_output_shape(ckpt_path):
    model, _, _ = load_model(ckpt_path)
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, NUM_CLASSES)


def test_probabilities_sum_to_one(ckpt_path):
    model, _, _ = load_model(ckpt_path)
    with torch.no_grad():
        probs = torch.softmax(model(torch.randn(1, 3, 224, 224)), dim=1)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_predict_top3(ckpt_path, leaf_image):
    model, class_names, _ = load_model(ckpt_path)
    top = predict(model, class_names, leaf_image, top_k=3)
    assert len(top) == 3
    probs = [p for _, p in top]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_gradcam_output(ckpt_path, leaf_image):
    model, _, model_name = load_model(ckpt_path)
    heatmap, idx = explain(model, model_name, leaf_image)
    assert heatmap.size == (224, 224)
    assert 0 <= idx < NUM_CLASSES

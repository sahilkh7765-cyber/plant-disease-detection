"""Tests for the two shipped checkpoints (Model A: 38 classes, Model B: 39) and the compare function.

These use the real files in models/ (tracked in git, ~16 MB each), so they also catch a broken
or swapped checkpoint before it gets deployed.
"""
import json

import numpy as np
import pytest
from PIL import Image

from src import config
from src.predict import (LOW_CONF_MESSAGE, REJECT_MESSAGE, compare_models, load_all_models,
                         warning_text)


@pytest.fixture(scope="module")
def models():
    return load_all_models("cpu")


@pytest.fixture
def image():
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))


def test_both_checkpoints_exist():
    assert config.MODEL_38_PATH.exists() and config.MODEL_39_PATH.exists()
    assert set(config.MODELS) == {"A", "B"}


def test_model_a_has_38_classes_without_reject(models):
    model, class_names, model_name = models["A"]
    assert model_name == "efficientnet"
    assert len(class_names) == 38
    assert config.NEG_CLASS not in class_names
    assert not model.training


def test_model_b_has_39_classes_with_reject_last(models):
    _, class_names, model_name = models["B"]
    assert model_name == "efficientnet"
    assert len(class_names) == 39
    assert class_names[-1] == config.NEG_CLASS
    # the 38 crop labels keep the same order in both models
    assert class_names[:38] == models["A"][1]


def test_compare_models_returns_both(models, image):
    out = compare_models(models, image, top_k=3)
    assert set(out) == {"A", "B"}
    for res in out.values():
        probs = [p for _, p in res["top"]]
        assert len(probs) == 3
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert res["warning"] in ("", LOW_CONF_MESSAGE, REJECT_MESSAGE)
    # Model A can never output the reject class
    assert all(name != config.NEG_CLASS for name, _ in out["A"]["top"])


def test_warning_text_cases():
    assert warning_text([(config.NEG_CLASS, 0.99), ("x", 0.01)]) == REJECT_MESSAGE
    assert warning_text([(config.NEG_CLASS, 0.40), ("x", 0.30)]) == REJECT_MESSAGE  # reject wins over low conf
    assert warning_text([("Tomato___healthy", 0.55), ("x", 0.45)]) == LOW_CONF_MESSAGE
    assert warning_text([("Tomato___healthy", 0.95), ("x", 0.05)]) == ""


@pytest.mark.parametrize("n", [38, 39])
def test_static_space_class_lists(n):
    path = config.ROOT / "space_static" / f"class_names_{n}.json"
    names = json.loads(path.read_text())
    assert len(names) == n
    assert (config.NEG_CLASS in names) == (n == 39)

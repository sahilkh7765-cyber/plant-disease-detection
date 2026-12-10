"""Tests for the shipped checkpoints (A: 38 classes, B: 39, C: 38 field-tuned) and the compare function.

These use the real files in models/ (tracked in git, ~16 MB each), so they also catch a broken
or swapped checkpoint before it gets deployed.
"""
import json

import numpy as np
import pytest
import torch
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


def test_all_checkpoints_exist():
    for _, path in config.MODELS.values():
        assert path.exists(), path
    assert set(config.MODELS) == {"A", "B", "C"}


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


def test_model_c_is_a_separate_38_class_model(models):
    model, class_names, model_name = models["C"]
    assert model_name == "efficientnet"
    assert not model.training
    # same 38 labels in the same order as Model A, so A and C can be compared directly
    assert class_names == models["A"][1]
    assert config.NEG_CLASS not in class_names
    # but different weights (catches a copied Model A file)
    a, c = models["A"][0].state_dict(), model.state_dict()
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_compare_models_returns_all(models, image):
    out = compare_models(models, image, top_k=3)
    assert set(out) == {"A", "B", "C"}
    for res in out.values():
        probs = [p for _, p in res["top"]]
        assert len(probs) == 3
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert res["warning"] in ("", LOW_CONF_MESSAGE, REJECT_MESSAGE)
    # the 38-class models can never output the reject class
    for key in ("A", "C"):
        assert all(name != config.NEG_CLASS for name, _ in out[key]["top"])


def test_compare_models_subset(models, image):
    # the app runs only the chosen model(s)
    out = compare_models({"C": models["C"]}, image, top_k=1)
    assert set(out) == {"C"} and len(out["C"]["top"]) == 1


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

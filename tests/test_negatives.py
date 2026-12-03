"""Checks for the negative-class split (synthetic data, so no download needed)."""
from collections import Counter

from src.dataset import split_negatives

N_LEAF, N_CLASSES = 54305, 38  # real PlantVillage numbers -> cap = round(3 * 54305 / 38) = 4287


def fake_negatives(n=6000):
    sources = ["coco"] * (n // 2) + ["dtd"] * (n // 4) + ["folio"] * (n - n // 2 - n // 4)
    return [f"{s}/{i}.jpg" for i, s in enumerate(sources)], sources


def test_holdout_cap_and_ratios():
    paths, sources = fake_negatives()
    s = split_negatives(paths, sources, N_LEAF, N_CLASSES)
    assert len(s["holdout"]) == 500
    assert s["cap"] == 4287
    used = len(s["train"]) + len(s["val"]) + len(s["test"])
    assert used == 4287
    assert abs(len(s["train"]) / used - 0.70) < 0.01
    assert abs(len(s["test"]) / used - 0.15) < 0.01


def test_no_overlap_between_sets():
    paths, sources = fake_negatives()
    s = split_negatives(paths, sources, N_LEAF, N_CLASSES)
    sets = [set(p for p, _ in s[k]) for k in ["train", "val", "test", "holdout"]]
    assert sum(map(len, sets)) == len(set().union(*sets))  # nothing appears twice


def test_stratified_by_source_and_deterministic():
    paths, sources = fake_negatives()
    a = split_negatives(paths, sources, N_LEAF, N_CLASSES)
    b = split_negatives(paths, sources, N_LEAF, N_CLASSES)
    assert a == b  # same seed -> same split
    share = Counter(src for _, src in a["holdout"])["coco"] / 500
    assert abs(share - 0.5) < 0.02  # holdout keeps the source mix


def test_small_pool_is_not_capped():
    paths, sources = fake_negatives(2000)
    s = split_negatives(paths, sources, N_LEAF, N_CLASSES)
    assert len(s["train"]) + len(s["val"]) + len(s["test"]) == 1500

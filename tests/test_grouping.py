"""Grouped split helpers: near-duplicate groups must never be split across train/val/test."""
import numpy as np
from PIL import Image

from src.grouping import grouped_split, hamming_pairs, phash, union_find_groups


def test_phash_same_for_resized_copy_and_different_for_other_image():
    rng = np.random.default_rng(0)
    a = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).resize((256, 256))
    b = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).resize((256, 256))
    assert bin(phash(a) ^ phash(a.resize((200, 200)))).count("1") <= 4
    assert bin(phash(a) ^ phash(b)).count("1") > 10


def test_hamming_pairs_finds_close_hashes_only():
    # each pair is (i, j, distance)
    pairs = {tuple(p) for p in hamming_pairs([0b0000, 0b0001, 0b1111_0000_1111], max_dist=1)}
    assert pairs == {(0, 1, 1)}


def test_union_find_chains_pairs_into_one_group():
    groups = union_find_groups(5, [(0, 1), (1, 2)])
    assert groups[0] == groups[1] == groups[2]
    assert len({groups[0], groups[3], groups[4]}) == 3


def test_no_group_crosses_splits():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(4), 100)
    groups = rng.integers(0, 120, size=len(labels))  # random multi-image groups
    train, val, test = grouped_split(labels, groups, seed=42)
    assert sorted(train + val + test) == list(range(len(labels)))  # every image exactly once
    sets = [set(groups[train]), set(groups[val]), set(groups[test])]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])

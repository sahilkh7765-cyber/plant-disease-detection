"""Near-duplicate grouping for a leak-free ("grouped") split.

PlantVillage often has several almost identical photos of the same leaf. With a random split they can land in
both train and test, which inflates test accuracy. Here every image gets a 64-bit perceptual hash, near-identical
images (small Hamming distance, same class) are merged into one group, and whole groups are assigned to splits.

Limitation: a perceptual hash only catches near-identical photos; the same leaf photographed from another angle
is not linked.
"""
import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold


def phash(img, hash_size=8, highfreq=4):
    """Classic DCT perceptual hash -> Python int with hash_size**2 bits."""
    size = hash_size * highfreq
    grey = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    low = dctn(grey, type=2, norm="ortho")[:hash_size, :hash_size]
    bits = (low > np.median(low.flatten()[1:])).flatten()  # skip the DC term for the median
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_pairs(hashes, max_dist, chunk=512):
    """All index pairs (i < j) with Hamming distance <= max_dist. hashes: uint64 array."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    out = []
    for start in range(0, len(hashes), chunk):
        block = hashes[start:start + chunk]
        d = np.bitwise_count(block[:, None] ^ hashes[None, :])  # popcount of XOR = Hamming distance
        ii, jj = np.nonzero(d <= max_dist)
        ii = ii + start
        keep = ii < jj
        out.extend(zip(ii[keep].tolist(), jj[keep].tolist(), d[ii[keep] - start, jj[keep]].tolist()))
    return out


def union_find_groups(n, pairs):
    """Connected components of the pair graph -> group id per index."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving keeps the trees flat
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots]


def grouped_split(labels, groups, seed, n_folds=20, val_folds=3, test_folds=3):
    """Stratified, grouped ~70/15/15 split: whole groups go to train, val or test. Returns index lists."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.empty(len(labels), dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        fold_of[test_idx] = k
    first_val, first_test = n_folds - val_folds - test_folds, n_folds - test_folds
    train = np.nonzero(fold_of < first_val)[0].tolist()
    val = np.nonzero((fold_of >= first_val) & (fold_of < first_test))[0].tolist()
    test = np.nonzero(fold_of >= first_test)[0].tolist()
    return train, val, test

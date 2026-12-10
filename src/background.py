"""Leaf masks (simple colour thresholding, numpy/scipy only) and background replacement for training.

PlantVillage leaves sit on a grey/white background. The mask uses chromaticity (colour with brightness divided
out): the distance from the border's chromaticity, Otsu threshold, holes filled (dark lesions inside the leaf stay
in), specks removed, largest piece kept. A shadow keeps the background's hue, so it is not picked up.
Earlier versions (checked on the contact sheet and dropped): plain RGB distance from the border colour often kept the
shadow instead of the leaf; plain chroma lost dark bluish-green leaves. This version still fails on dark, glossy
leaves (e.g. most Peach healthy), which end up as small fragments and are rejected by the coverage rule below.
A mask is rejected (never used for pasting) when it covers <15% or >95% of the image, when more than half of the
image border is "leaf" (a leaf filling the frame, as with many corn photos, has no background to replace), or when
its solidity (area / convex hull area) is below 0.90 (holes, diagonal cuts, missing middles, lost diseased tissue).
Solidity also rejects some correct masks of naturally lobed or serrated leaves; that is reported per class.
"""
import random

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import ConvexHull

MIN_COVER, MAX_COVER = 0.15, 0.95  # below 0.15 the masks on the check sheet were fragments
MAX_BORDER_LEAF = 0.5
MIN_SOLIDITY = 0.90  # coverage alone let through masks with holes / cuts / missing middles
BORDER_MAX_CHROMA = 40.0  # a neutral grey/white background has max-min channel difference well below this
MIN_CHROM_DIST = 2.0  # floor for the Otsu threshold on chromaticity distance (x100)
DARK_BG = 40.0  # border median below this in every channel = black background
NEAR_BLACK = 25  # pixels with all of R, G, B below this are treated as black background


def otsu(values):
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def leaf_mask(img):
    """PIL RGB image -> PIL 'L' mask (255 = leaf)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    if bg.max() - bg.min() > BORDER_MAX_CHROMA:
        # border is not a neutral background (e.g. a corn leaf filling the frame): nothing to replace
        return Image.new("L", img.size, 0)
    # chromaticity (colour without brightness): a shadow keeps the background's hue, a leaf does not
    chrom = a / (a.sum(axis=2, keepdims=True) + 1.0)
    dist = np.linalg.norm(chrom - bg / (bg.sum() + 1.0), axis=2) * 100
    fg = dist > max(otsu(dist), MIN_CHROM_DIST)
    if bg.max() < DARK_BG:
        # black lab background (mostly corn rust photos): near-black pixels have noisy chromaticity and left a
        # dark fringe around the leaf, so drop them before cleaning (holes inside the leaf are filled again below)
        fg &= ~(a < NEAR_BLACK).all(axis=2)
    fg = ndimage.binary_opening(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    lab, n = ndimage.label(fg)
    if n > 1:
        sizes = ndimage.sum(fg, lab, range(1, n + 1))
        fg = lab == (np.argmax(sizes) + 1)
    return Image.fromarray((fg * 255).astype(np.uint8))


def dark_background(img):
    """True for photos taken on a black lab background (mostly Corn common rust). Even after removing near-black
    pixels, their masks left a thin dark halo after pasting, so they are never pasted."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    return bool(np.median(border, axis=0).max() < DARK_BG)


def coverage(mask):
    return float(np.asarray(mask).mean() / 255)


def border_leaf_fraction(mask):
    m = np.asarray(mask) > 127
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    return float(border.mean())


def solidity(mask):
    """Mask area / convex hull area. Holes, diagonal cuts and missing chunks make it drop well below 1."""
    m = np.asarray(mask) > 127
    if m.sum() < 10:
        return 0.0
    edge = m & ~ndimage.binary_erosion(m)  # the hull only needs boundary pixels
    pts = np.argwhere(edge).astype(float)
    # pixel squares, not pixel centres, so a perfect square mask gets solidity 1
    pts = np.concatenate([pts + d for d in ([0, 0], [0, 1], [1, 0], [1, 1])])
    return float(m.sum() / ConvexHull(pts).volume)  # in 2-D, .volume is the area


def mask_stats(mask):
    return {"coverage": coverage(mask), "border_leaf": border_leaf_fraction(mask), "solidity": solidity(mask)}


def mask_ok(mask=None, stats=None):
    """Usable for background replacement? Pass the mask, or precomputed mask_stats()."""
    s = stats or mask_stats(mask)
    return (MIN_COVER <= s["coverage"] <= MAX_COVER and s["border_leaf"] <= MAX_BORDER_LEAF
            and s["solidity"] >= MIN_SOLIDITY)


def paste_on_background(img, mask, bg):
    """Leaf (img, mask) composited onto a random crop of bg, same size as img. Mask edge feathered by 1 px."""
    w, h = img.size
    bg = bg.convert("RGB")
    scale = max(w / bg.width, h / bg.height)
    if scale > 1:
        bg = bg.resize((int(bg.width * scale) + 1, int(bg.height * scale) + 1))
    x = random.randint(0, bg.width - w)
    y = random.randint(0, bg.height - h)
    bg = bg.crop((x, y, x + w, y + h))
    soft = mask.filter(ImageFilter.GaussianBlur(1))
    return Image.composite(img.convert("RGB"), bg, soft)


class BackgroundPaste:
    """Training transform: with probability p, replace the PlantVillage background by a random negative image.
    Expects (img, mask) to be looked up by the dataset; applied before the usual augmentations."""

    def __init__(self, bg_paths, p=0.5):
        self.bg_paths = list(bg_paths)
        self.p = p

    def __call__(self, img, mask):
        if mask is None or random.random() >= self.p:
            return img
        return paste_on_background(img, mask, Image.open(random.choice(self.bg_paths)))

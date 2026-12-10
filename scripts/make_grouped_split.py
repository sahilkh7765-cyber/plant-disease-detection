"""Build the leaf-grouped split (outputs/split_grouped.json). The original outputs/split.json is never touched.

Step 1 (no --threshold): hash all images (cached), print the distance histogram and save a contact sheet of
         image pairs at several Hamming distances, so the threshold can be chosen by eye.
Step 2: python scripts/make_grouped_split.py --threshold T  -> groups + grouped 70/15/15 split.

Also stores the "leak-free" part of the ORIGINAL test split: original test images whose group has no member
in the original train split. That is the honest number for the old Model A, which was trained on the random split.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.dataset import make_split, scan_images  # noqa: E402
from src.grouping import grouped_split, hamming_pairs, phash, union_find_groups  # noqa: E402

HASH_CACHE = config.OUTPUT_DIR / "phash_plantvillage.json"
SHEET = config.OUTPUT_DIR / "grouping_pairs_contact_sheet.jpg"
MAX_SCAN = 14  # collect pairs up to this distance for the histogram / sheet


def load_hashes(paths):
    if HASH_CACHE.exists():
        cached = json.loads(HASH_CACHE.read_text())
        if cached["paths"] == paths:
            return [int(h, 16) for h in cached["hashes"]]
    hashes = [phash(Image.open(config.DATA_DIR / p)) for p in tqdm(paths, desc="hashing")]
    HASH_CACHE.write_text(json.dumps({"paths": paths, "hashes": [f"{h:016x}" for h in hashes]}))
    return hashes


def pairs_by_class(hashes, labels, max_dist):
    """Near-duplicate pairs, only compared within the same class (different classes are never the same leaf)."""
    hashes = np.array(hashes, dtype=np.uint64)
    labels = np.array(labels)
    pairs = []
    for c in np.unique(labels):
        idx = np.nonzero(labels == c)[0]
        for i, j, d in hamming_pairs(hashes[idx], max_dist):
            pairs.append((int(idx[i]), int(idx[j]), d))
    return pairs


def contact_sheet(paths, pairs, dists=(0, 2, 4, 6, 8, 10, 12, 14), per=5, tile=110):
    rng = random.Random(config.SEED)
    sheet = Image.new("RGB", (len(dists) * (2 * tile + 12), per * (tile + 4) + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for col, d in enumerate(dists):
        cand = [p for p in pairs if p[2] == d]
        x = col * (2 * tile + 12)
        draw.text((x + 4, 4), f"dist {d} ({len(cand)} pairs)", fill="black")
        for row, (i, j, _) in enumerate(rng.sample(cand, min(per, len(cand)))):
            for k, idx in enumerate((i, j)):
                im = Image.open(config.DATA_DIR / paths[idx]).convert("RGB").resize((tile, tile))
                sheet.paste(im, (x + k * tile, 24 + row * (tile + 4)))
    sheet.save(SHEET, quality=90)
    print(f"Contact sheet: {SHEET}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, help="Hamming distance <= T counts as the same leaf")
    args = parser.parse_args()

    paths, labels, class_names = scan_images()
    hashes = load_hashes(paths)
    pairs = pairs_by_class(hashes, labels, MAX_SCAN)
    hist = Counter(d for _, _, d in pairs)
    print("pairs per Hamming distance (same class):", {d: hist[d] for d in range(MAX_SCAN + 1)})

    if args.threshold is None:
        contact_sheet(paths, pairs)
        return

    groups = union_find_groups(len(paths), [(i, j) for i, j, d in pairs if d <= args.threshold])
    sizes = Counter(Counter(groups).values())
    multi = sum(s * n for s, n in sizes.items() if s > 1)
    print(f"threshold {args.threshold}: {len(set(groups))} groups for {len(paths)} images; "
          f"{multi} images ({multi / len(paths):.1%}) are in a group of 2+; largest group {max(sizes)}")

    tr, va, te = grouped_split(labels, groups, config.SEED)
    # every group must sit in exactly one split
    where = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        for i in idx:
            assert where.setdefault(groups[i], name) == name, "a group crosses splits"

    # leak-free part of the ORIGINAL random test split (for the old Model A)
    orig = make_split()
    pos = {p: k for k, p in enumerate(paths)}
    train_groups = {groups[pos[p]] for p, _ in orig["train"]}
    leakfree = [[p, y] for p, y in orig["test"] if groups[pos[p]] not in train_groups]

    pick = lambda idx: [[paths[i], labels[i]] for i in idx]  # noqa: E731
    split = {"class_names": class_names, "threshold": args.threshold, "seed": config.SEED,
             "train": pick(tr), "val": pick(va), "test": pick(te),
             "groups": {paths[i]: g for i, g in enumerate(groups)},
             "leakfree_original_test": leakfree}
    config.GROUPED_SPLIT_FILE.write_text(json.dumps(split))
    print(f"grouped split: train {len(tr)} | val {len(va)} | test {len(te)}")
    print(f"original test: {len(orig['test'])} images, leak-free (no near-duplicate in original train): {len(leakfree)}")
    print(f"Wrote {config.GROUPED_SPLIT_FILE}")


if __name__ == "__main__":
    main()

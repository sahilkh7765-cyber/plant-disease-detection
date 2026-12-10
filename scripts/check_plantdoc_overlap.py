"""Near-duplicate checks for PlantDoc (same perceptual hash and threshold as the grouped split).

1. PlantDoc train (= my field-val) vs PlantDoc test: field-val images that are near-duplicates of a test image
   are marked exclude=1 in data/plantdoc/manifest.csv, so choosing a config on field-val can't peek at the test.
2. PlantDoc (train + test) vs test_images/: only REPORTED, so I know whether the final informal check is
   contaminated. The photos in test_images/ are not used for anything else.
Run: python scripts/check_plantdoc_overlap.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.grouping import phash  # noqa: E402

THRESHOLD = 4  # same as the grouped split


def min_dist(a, b):
    """For each hash in a, the smallest Hamming distance to any hash in b."""
    a = np.array(a, dtype=np.uint64)
    b = np.array(b, dtype=np.uint64)
    return np.bitwise_count(a[:, None] ^ b[None, :]).min(axis=1)


def main():
    manifest = config.PLANTDOC_DIR / "manifest.csv"
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    hashes = [phash(Image.open(config.PLANTDOC_DIR / r["path"])) for r in rows]
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]

    d = min_dist([hashes[i] for i in train], [hashes[i] for i in test])
    dup = {train[k] for k in np.nonzero(d <= THRESHOLD)[0]}
    exact = int((d == 0).sum())
    print(f"PlantDoc train vs test: {len(dup)} of {len(train)} train images are near-duplicates (<= {THRESHOLD}) of a "
          f"test image ({exact} identical hashes) -> excluded from field-val")

    # field-val images that are near-duplicates of my informal photos are also excluded, so the config choice
    # can't depend on those photos and the final informal check stays independent
    photos = sorted(p for p in (config.ROOT / "test_images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in photos:
        h = np.uint64(phash(Image.open(p)))
        dists = np.bitwise_count(np.array(hashes, dtype=np.uint64) ^ h)
        close = [i for i in np.nonzero(dists <= THRESHOLD)[0] if rows[i]["split"] == "train"]
        dup.update(close)
        where = ", ".join(f"{rows[i]['split']} '{rows[i]['plantdoc_class']}' (dist {dists[i]})" for i in np.nonzero(dists <= THRESHOLD)[0])
        print(f"test_images/{p.name:30s} closest PlantDoc distance {dists.min()}" + (f"  <- matches {where}" if where else ""))

    for i, r in enumerate(rows):
        r["exclude"] = "1" if i in dup else "0"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"field-val: {sum(r['split'] == 'train' and r['exclude'] == '0' for r in rows)} images | "
          f"field-test: {len(test)} images")


if __name__ == "__main__":
    main()

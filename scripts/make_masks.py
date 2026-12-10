"""Compute leaf masks for the grouped TRAIN split (data/masks/, git-ignored), a class-balanced paste plan, and a
contact sheet of 30 random ACCEPTED masks for checking them by eye.

Run: python scripts/make_masks.py
Outputs:
  data/masks/<class>/<image>.png   the masks (cached; delete the folder to recompute)
  data/masks/coverage.csv          per image: coverage, border_leaf, solidity, ok
  data/masks/paste_plan.json       per class: share of usable masks and the paste probability for those images
  outputs/masks_contact_sheet.jpg  original | mask overlay (magenta = background) | composite, accepted masks only

Class-balanced pasting: mask quality differs a lot per class (dark glossy leaves and frame-filling corn leaves
mostly fail). A uniform paste probability would mean some classes almost never get a new background, and the
model could learn "cluttered background = not that class". So each class gets the paste probability that makes
~TARGET of its training images pasted, where its usable masks allow it.
"""
import csv
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.background import dark_background, leaf_mask, mask_ok, mask_stats, paste_on_background  # noqa: E402
from src.dataset import make_negative_split  # noqa: E402

SHEET = config.OUTPUT_DIR / "masks_contact_sheet.jpg"
PLAN_FILE = config.MASK_DIR / "paste_plan.json"
BG_SOURCES = {"coco", "dtd", "flowers102"}  # cluttered backgrounds; Folio/Swedish are plain leaves
TARGET = 0.35  # share of each class's training images that get a new background
# a thin dark halo remained on these masks even after removing near-black pixels (checked on a 12-image sheet)
NO_PASTE_CLASSES = {"Corn_(maize)___Common_rust_"}


def mask_path(rel):
    return (config.MASK_DIR / rel).with_suffix(".png")


def one(rel):
    out = mask_path(rel)
    if out.exists():
        m = Image.open(out)
    else:
        m = leaf_mask(Image.open(config.DATA_DIR / rel))
        out.parent.mkdir(parents=True, exist_ok=True)
        m.save(out)
    s = mask_stats(m)
    dark = dark_background(Image.open(config.DATA_DIR / rel))
    ok = mask_ok(stats=s) and not dark and rel.split("/")[0] not in NO_PASTE_CLASSES
    return {"path": rel, **{k: round(v, 4) for k, v in s.items()}, "dark_bg": int(dark), "ok": int(ok)}


def background_paths():
    """Training part of the negatives only (the 500 held-out negatives are never used)."""
    neg = make_negative_split()
    return [str(config.NEG_DIR / p) for p, src in neg["train"] if src in BG_SOURCES]


def paste_plan(rows):
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        cls = r["path"].split("/")[0]
        per[cls][0] += 1
        per[cls][1] += r["ok"]
    plan = {}
    for cls, (n, ok) in sorted(per.items()):
        usable = ok / n
        p = min(1.0, TARGET / usable) if ok else 0.0  # applied only to images with a usable mask
        plan[cls] = {"n": n, "usable": round(usable, 4), "p_if_usable": round(p, 4),
                     "expected_pasted_share": round(usable * p, 4)}
    return {"target": TARGET, "per_class": plan}


def contact_sheet(accepted, n=30, tile=150):
    rng = random.Random(config.SEED)
    random.seed(config.SEED)
    picks = rng.sample(accepted, n)
    bgs = background_paths()
    cols = 3
    sheet = Image.new("RGB", (cols * (3 * tile + 16), (n // cols) * (tile + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(picks):
        rel = r["path"]
        img = Image.open(config.DATA_DIR / rel).convert("RGB")
        m = Image.open(mask_path(rel))
        overlay = Image.composite(img, Image.blend(img, Image.new("RGB", img.size, (255, 0, 255)), 0.6), m)
        comp = paste_on_background(img, m, Image.open(rng.choice(bgs)))
        x, y = (k % cols) * (3 * tile + 16), (k // cols) * (tile + 18)
        for j, im in enumerate((img, overlay, comp)):
            sheet.paste(im.resize((tile, tile)), (x + j * tile, y + 16))
        name = rel.split("/")[0].replace("_(maize)", "").replace("_(including_sour)", "")[:30]
        draw.text((x + 2, y + 2), f"{name}  cov {r['coverage']:.2f} sol {r['solidity']:.2f}", fill="black")
    sheet.save(SHEET, quality=90)
    print(f"Contact sheet, 30 random ACCEPTED masks (magenta = background): {SHEET}")


def main():
    train = [p for p, _ in json.loads(config.GROUPED_SPLIT_FILE.read_text())["train"]]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(tqdm(ex.map(one, train, chunksize=64), total=len(train), desc="masks"))
    with open(config.MASK_DIR / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["ok"] for r in rows)
    print(f"{len(rows)} masks: {ok} accepted ({ok / len(rows):.1%}), {len(rows) - ok} rejected")

    plan = paste_plan(rows)
    PLAN_FILE.write_text(json.dumps(plan, indent=1))
    print(f"\nClass-balanced paste plan (target {TARGET:.0%} of each class pasted):")
    print(f"{'class':52s} {'n':>5s} {'usable':>7s} {'p':>5s} {'pasted':>7s}")
    for cls, c in sorted(plan["per_class"].items(), key=lambda kv: kv[1]["expected_pasted_share"]):
        short = "  <- below target" if c["expected_pasted_share"] < TARGET - 1e-6 else ""
        print(f"{cls:52s} {c['n']:5d} {c['usable']:7.2f} {c['p_if_usable']:5.2f} {c['expected_pasted_share']:7.2f}{short}")
    contact_sheet([r for r in rows if r["ok"]])


if __name__ == "__main__":
    main()

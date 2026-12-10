"""Contact sheet of N random ACCEPTED masks from one class (for checking a class-specific mask problem).

Example: python scripts/mask_class_sheet.py "Corn_(maize)___Common_rust_" --n 12
"""
import argparse
import csv
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.background import paste_on_background  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_masks import background_paths, mask_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cls")
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()
    rows = [r for r in csv.DictReader(open(config.MASK_DIR / "coverage.csv", encoding="utf-8"))
            if r["ok"] == "1" and r["path"].startswith(args.cls + "/")]
    rng = random.Random(config.SEED)
    random.seed(config.SEED)
    picks = rng.sample(rows, min(args.n, len(rows)))
    bgs = background_paths()
    tile, cols = 200, 2
    sheet = Image.new("RGB", (cols * (3 * tile + 16), ((len(picks) + 1) // cols) * (tile + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(picks):
        img = Image.open(config.DATA_DIR / r["path"]).convert("RGB")
        m = Image.open(mask_path(r["path"]))
        overlay = Image.composite(img, Image.blend(img, Image.new("RGB", img.size, (255, 0, 255)), 0.6), m)
        # a light background makes any dark fringe easy to see
        comp = paste_on_background(img, m, Image.new("RGB", img.size, (235, 235, 235)))
        comp2 = paste_on_background(img, m, Image.open(rng.choice(bgs)))
        x, y = (k % cols) * (3 * tile + 16), (k // cols) * (tile + 18)
        for j, im in enumerate((overlay, comp, comp2)):
            sheet.paste(im.resize((tile, tile)), (x + j * tile, y + 16))
        draw.text((x + 2, y + 2), f"{r['path']}  sol {float(r['solidity']):.2f}", fill="black")
    out = config.OUTPUT_DIR / f"masks_sheet_{args.cls.split('___')[1].strip('_')}.jpg"
    sheet.save(out, quality=92)
    print(f"{len(rows)} accepted masks in {args.cls}; sheet: {out}")


if __name__ == "__main__":
    main()

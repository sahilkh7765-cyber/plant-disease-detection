"""Small INFORMAL field-photo test: run Model A (38 classes) and Model B (39 classes) on the photos
in test_images/ and write outputs/field_test.csv.

This is not a benchmark: a handful of copyrighted web photos (one per class, chosen by availability),
kept only on my machine (test_images/ is git-ignored). True labels come from the filename.

Run: python scripts/field_test.py
"""
import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.predict import compare_models, is_low_confidence, load_all_models, load_model, predict, pretty  # noqa: E402

PHOTO_DIR = config.ROOT / "test_images"
OUT_CSV = config.OUTPUT_DIR / "field_test.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# filename prefix -> exact class name. Explicit on purpose: an unknown name is skipped, never guessed.
PREFIX_TO_CLASS = {
    "apple_scab": "Apple___Apple_scab",
    "corn_common_rust": "Corn_(maize)___Common_rust_",
    "grape_black_rot": "Grape___Black_rot",
    "pepper_bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "potato_early_blight": "Potato___Early_blight",
    "potato_late_blight": "Potato___Late_blight",
    "strawberry_leaf_scorch": "Strawberry___Leaf_scorch",
    "tomato_septoria": "Tomato___Septoria_leaf_spot",
    "not_a_leaf": config.NEG_CLASS,
    "sports_car": config.NEG_CLASS,
}


def true_label(filename):
    stem = Path(filename).stem.lower()
    for prefix, cls in PREFIX_TO_CLASS.items():
        if stem == prefix or stem.startswith(prefix + "_"):
            return cls
    return None


def outcome(pred, truth):
    """correct / rejected (said 'Not a leaf' for a real crop photo) / wrong."""
    if pred == truth:
        return "correct"
    if pred == config.NEG_CLASS:
        return "rejected"
    return "wrong"


def candidate_test(ckpt, temperature):
    """Model A vs one candidate 38-class checkpoint (e.g. the field-optimised Model C) on the same photos."""
    model_a, names_a, _ = load_all_models("cpu")["A"]
    model_c, names_c, _ = load_model(ckpt, "cpu")
    rows = []
    for path in sorted(p for p in PHOTO_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        truth = true_label(path.name)
        if truth is None:
            print(f"skipped (no label from filename): {path.name}")
            continue
        img = Image.open(path)
        row = {"file": path.name, "true_label": truth}
        for key, (m, names, t) in {"A": (model_a, names_a, 1.0), "C": (model_c, names_c, temperature)}.items():
            top = predict(m, names, img, top_k=1, temperature=t)
            row[f"{key}_top1"], row[f"{key}_conf"] = top[0][0], f"{top[0][1]:.4f}"
            row[f"{key}_low_conf"] = is_low_confidence(top)
            row[f"{key}_outcome"] = outcome(top[0][0], truth)
        rows.append(row)
        print(f"{path.name:30s} true: {pretty(truth):30s} "
              f"A: {pretty(row['A_top1'])} {float(row['A_conf']):.1%} [{row['A_outcome']}]{' (warn)' if row['A_low_conf'] else ''}   "
              f"C: {pretty(row['C_top1'])} {float(row['C_conf']):.1%} [{row['C_outcome']}]{' (warn)' if row['C_low_conf'] else ''}")
    out = config.OUTPUT_DIR / "field_test_candidate.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    crops = [r for r in rows if r["true_label"] != config.NEG_CLASS]
    for key in ("A", "C"):
        print(f"Crop photos n={len(crops)}: {key} correct {sum(r[f'{key}_outcome'] == 'correct' for r in crops)}, "
              f"low-confidence warnings {sum(r[f'{key}_low_conf'] for r in crops)}")
    print(f"Informal test, not a benchmark. Wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", help="compare Model A with this 38-class checkpoint instead of A vs B")
    parser.add_argument("--temperature", type=float, default=1.0, help="temperature for the candidate")
    args = parser.parse_args()
    if args.candidate:
        candidate_test(args.candidate, args.temperature)
        return

    photos = sorted(p for p in PHOTO_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    models = load_all_models("cpu")
    rows, skipped = [], []
    for path in photos:
        truth = true_label(path.name)
        if truth is None:
            skipped.append(path.name)
            continue
        res = compare_models(models, Image.open(path), top_k=1)
        row = {"file": path.name, "true_label": truth}
        for key in ("A", "B"):
            name, p = res[key]["top"][0]
            row[f"{key}_top1"] = name
            row[f"{key}_conf"] = f"{p:.4f}"
            row[f"{key}_low_conf"] = is_low_confidence(res[key]["top"])
            row[f"{key}_outcome"] = outcome(name, truth)
        rows.append(row)

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['file']:30s} true: {pretty(r['true_label']):34s} "
              f"A: {pretty(r['A_top1'])} {float(r['A_conf']):.1%} [{r['A_outcome']}]   "
              f"B: {pretty(r['B_top1'])} {float(r['B_conf']):.1%} [{r['B_outcome']}]")

    # counts only (small informal test, not a benchmark)
    crops = [r for r in rows if r["true_label"] != config.NEG_CLASS]
    negs = [r for r in rows if r["true_label"] == config.NEG_CLASS]

    def count(group, key, what):
        return sum(r[f"{key}_outcome"] == what for r in group)

    print(f"\nInformal field test (not a benchmark). Wrote {OUT_CSV}")
    print(f"Crop photos n={len(crops)}: "
          f"A correct {count(crops, 'A', 'correct')}, A wrong {count(crops, 'A', 'wrong')} "
          f"(A low-confidence warnings {sum(r['A_low_conf'] for r in crops)}); "
          f"B correct {count(crops, 'B', 'correct')}, B rejected {count(crops, 'B', 'rejected')}, "
          f"B wrong {count(crops, 'B', 'wrong')}")
    if negs:
        print(f"Non-leaf photos n={len(negs)}: B rejected {count(negs, 'B', 'correct')}; "
              f"A named a disease {len(negs)} (A low-confidence warnings {sum(r['A_low_conf'] for r in negs)})")
    if skipped:
        print(f"Skipped (no label from filename): {', '.join(skipped)}")


if __name__ == "__main__":
    main()

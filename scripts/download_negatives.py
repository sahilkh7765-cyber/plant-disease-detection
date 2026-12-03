"""Download and prepare images for the 39th class "Not a leaf / unsupported". No login needed.

Every image is converted to RGB, resized so the short side is 256 and center-cropped to 256x256
(the same format as the PlantVillage images), then saved as data/negatives/<source>/<id>.jpg.
Anything showing one of the 14 supported crops is excluded. A manifest.csv records the source,
original file and licence of every image. Nothing here is committed (data/ is git-ignored).

Run: python scripts/download_negatives.py            (all sources)
     python scripts/download_negatives.py --only coco
"""
import argparse
import csv
import io
import json
import random
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

RAW = config.NEG_DIR / "_raw"
SIZE = config.RESIZE_SIZE  # 256, same as the leaf images

# how many images to keep per source (Flavia was planned but SourceForge refuses downloads, see README)
TARGETS = {"coco": 2500, "dtd": 1200, "flowers102": 1600, "folio": None, "swedish": None}  # None = all eligible

LICENCES = {
    "coco": "COCO images: individual Flickr licences (see COCO annotations); annotations CC BY 4.0",
    "dtd": "DTD (via HF mirror tanganke/dtd): 'made available to the computer vision community for research "
           "purposes' (no formal licence)",
    "flowers102": "Oxford Flowers-102 (via HF mirror nkirschi/oxford-flowers): no licence stated (research dataset)",
    "folio": "Folio (UCI, Pudaruth 2015): CC BY 4.0",
    "swedish": "Swedish Leaf (Soderkvist 2001): no licence stated (citation requested)",
    "flavia": "Flavia: no licence stated",
}
BACKGROUND = {"coco": "messy scene", "dtd": "texture", "flowers102": "natural", "folio": "plain", "swedish": "plain"}

# words that mean one of the 14 supported crops may be in the picture
CROP_WORDS = ["tomato", "potato", "corn", "maize", "pepper", "grape", "apple", "orange", "citrus", "peach", "cherry",
              "strawberr", "raspberr", "blueberr", "soybean", "soy bean", "squash", "pumpkin", "zucchini", "lemon", "lime"]
COCO_CROP_CATS = {"apple", "orange", "broccoli", "potted plant"}
# Folio species dropped to be safe: citrus, capsicum, cherry/apple names, and Solanum relatives of tomato/potato
FOLIO_EXCLUDE = ["orange", "pimento", "cherry", "apple", "sweet potato", "eggplant"]
SWEDISH_SPECIES = {5: "Alnus incana", 7: "Salix alba Sericea", 11: "Salix sinerea"}  # 3 smallest downloads


def download(url, dst):
    """Download with resume support, so a broken connection doesn't restart a 1 GB file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    done = dst.stat().st_size if dst.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "plant-disease-detection/1.0"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # range not satisfiable = already complete
            return dst
        raise
    if done and resp.status != 206:  # server ignored the range, start over
        done = 0
    total = int(resp.headers.get("Content-Length", 0)) + done
    with open(dst, "ab" if done else "wb") as f, tqdm(total=total, initial=done, unit="B", unit_scale=True,
                                                     desc=dst.name, leave=False) as bar:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            bar.update(len(chunk))
    return dst


def to_square_256(img):
    """RGB, short side -> 256, center crop 256x256: identical format to the stored PlantVillage images."""
    img = img.convert("RGB")
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    return img.crop((left, top, left + SIZE, top + SIZE))


def save_all(source, items, rows):
    """items: list of (original_name, callable returning a PIL image)."""
    out_dir = config.NEG_DIR / source
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (orig, load) in enumerate(tqdm(items, desc=f"{source}: resize+save")):
        path = out_dir / f"{source}_{i:05d}.jpg"
        to_square_256(load()).save(path, quality=95)
        rows.append({"path": f"{source}/{path.name}", "source": source, "original": orig,
                     "background": BACKGROUND[source], "licence": LICENCES[source]})


def sample(items, n, rng):
    if n is None or n >= len(items):
        return items
    return rng.sample(items, n)


def even_per_group(groups, n, rng):
    """Take about n items spread evenly over groups (texture / flower classes)."""
    per = -(-n // len(groups))
    picked = [x for g in sorted(groups) for x in rng.sample(groups[g], min(per, len(groups[g])))]
    return rng.sample(picked, min(n, len(picked)))


# ---------------------------------------------------------------- sources
def coco(rng):
    img_zip = download("http://images.cocodataset.org/zips/val2017.zip", RAW / "coco" / "val2017.zip")
    ann_zip = download("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                       RAW / "coco" / "annotations_trainval2017.zip")
    with zipfile.ZipFile(ann_zip) as z:
        inst = json.loads(z.read("annotations/instances_val2017.json"))
        caps = json.loads(z.read("annotations/captions_val2017.json"))

    cat_names = {c["id"]: c["name"] for c in inst["categories"]}
    bad = {a["image_id"] for a in inst["annotations"] if cat_names[a["category_id"]] in COCO_CROP_CATS}
    pattern = re.compile("|".join(CROP_WORDS))
    bad |= {c["image_id"] for c in caps["annotations"] if pattern.search(c["caption"].lower())}
    files = sorted(im["file_name"] for im in inst["images"] if im["id"] not in bad)
    print(f"coco: {len(inst['images'])} images, {len(bad)} excluded (crop categories or crop words in captions), "
          f"{len(files)} eligible")

    z = zipfile.ZipFile(img_zip)
    chosen = sample(files, TARGETS["coco"], rng)
    return [(f, lambda f=f: Image.open(io.BytesIO(z.read(f"val2017/{f}")))) for f in chosen]


def label_names(repo_id, schema_meta):
    """Class names from the parquet's HF metadata, or (some uploads have none) from the dataset-viewer API."""
    if schema_meta and b"huggingface" in schema_meta:
        return json.loads(schema_meta[b"huggingface"])["info"]["features"]["label"]["names"]
    url = f"https://datasets-server.huggingface.co/info?dataset={repo_id}"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.loads(r.read())["dataset_info"]
    return next(iter(info.values()))["features"]["label"]["names"]


def hf_parquet_rows(repo_id, expected_rows):
    """All (image bytes, label name) rows of a public HF parquet dataset, checked against the official count.
    Used for DTD and Flowers-102: the official Oxford server only gave ~80-100 KB/s (hours)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    rows, names = [], None
    for fname in sorted(f for f in list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")):
        path = hf_hub_download(repo_id, fname, repo_type="dataset", local_dir=RAW / repo_id.replace("/", "__"))
        names = label_names(repo_id, pq.read_schema(path).metadata)
        t = pq.read_table(path, columns=["image", "label"]).to_pydict()
        rows += [(img["bytes"], names[lab]) for img, lab in zip(t["image"], t["label"])]
    if len(rows) != expected_rows:
        raise ValueError(f"{repo_id}: {len(rows)} images, official dataset has {expected_rows}")
    return rows, names


def grouped(rows):
    groups = {}
    for i, (_, label) in enumerate(rows):
        groups.setdefault(label, []).append(i)
    return groups


def dtd(rng):
    rows, names = hf_parquet_rows("tanganke/dtd", expected_rows=5640)
    groups = grouped(rows)
    print(f"dtd: {len(rows)} images in {len(groups)} texture classes (mirror tanganke/dtd)")
    chosen = even_per_group(groups, TARGETS["dtd"], rng)
    return [(f"{rows[i][1]}/{i}", lambda i=i: Image.open(io.BytesIO(rows[i][0]))) for i in chosen]


def flowers102(rng):
    rows, names = hf_parquet_rows("nkirschi/oxford-flowers", expected_rows=8189)
    groups = grouped(rows)
    print(f"flowers102: {len(rows)} images in {len(groups)} classes (mirror nkirschi/oxford-flowers)")
    print(f"flowers102 class names: {sorted(groups)}")
    chosen = even_per_group(groups, TARGETS["flowers102"], rng)
    return [(f"{rows[i][1]}/{i}", lambda i=i: Image.open(io.BytesIO(rows[i][0]))) for i in chosen]


def folio(rng):
    zpath = download("https://archive.ics.uci.edu/static/public/338/folio.zip", RAW / "folio" / "folio.zip")
    out = RAW / "folio" / "extracted"
    if not out.exists():
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            print("folio.zip contains:", names)
            rar = next(n for n in names if n.lower().endswith("folio leaf dataset.rar"))
            z.extract(rar, RAW / "folio")
        seven = Path(r"C:\Program Files\7-Zip\7z.exe")
        subprocess.run([str(seven), "x", "-y", f"-o{out}", str(RAW / "folio" / rar)], check=True,
                       stdout=subprocess.DEVNULL)

    imgs = [p for p in out.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    species = sorted({p.parent.name for p in imgs})
    dropped = [s for s in species if any(w in s.lower() for w in FOLIO_EXCLUDE)]
    print(f"folio: {len(imgs)} images, {len(species)} species folders: {species}")
    print(f"folio: dropped species (crop-related): {dropped}")
    keep = sorted(p for p in imgs if p.parent.name not in dropped)
    return [(f"{p.parent.name}/{p.name}", lambda p=p: Image.open(p)) for p in sample(keep, TARGETS["folio"], rng)]


def swedish(rng):
    items = []
    for num, name in SWEDISH_SPECIES.items():
        zpath = download(f"https://cvl.isy.liu.se/research/datasets/swedish-leaf/leaf{num}.zip",
                         RAW / "swedish" / f"leaf{num}.zip")
        z = zipfile.ZipFile(zpath)
        members = sorted(n for n in z.namelist() if n.lower().endswith((".tif", ".tiff", ".jpg", ".png")))
        print(f"swedish: leaf{num} ({name}): {len(members)} images")
        items += [(f"leaf{num}/{m}", lambda z=z, m=m: Image.open(io.BytesIO(z.read(m)))) for m in members]
    return sample(items, TARGETS["swedish"], rng)


SOURCES = {"coco": coco, "dtd": dtd, "flowers102": flowers102, "folio": folio, "swedish": swedish}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(SOURCES), nargs="*")
    args = parser.parse_args()

    manifest = config.NEG_DIR / "manifest.csv"
    rows = []
    if manifest.exists() and args.only:  # keep other sources' rows when redoing just one
        rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8")) if r["source"] not in args.only]

    failed = {}
    for name in args.only or SOURCES:
        rng = random.Random(config.SEED)  # same picks no matter which sources run
        try:
            save_all(name, SOURCES[name](rng), rows)
        except Exception as e:  # report and continue with the other sources
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"FAILED {name}: {failed[name]}")

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "source", "original", "background", "licence"])
        w.writeheader()
        w.writerows(rows)

    counts = {}
    for r in rows:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print("\nImages per source:", counts, "| total:", len(rows))
    if failed:
        print("Failed sources:", failed)


if __name__ == "__main__":
    main()

"""Download PlantDoc (real field / web photos, CC BY 4.0) as a FIELD EVALUATION set for the 38-class model.

Source: https://github.com/pratikkayal/PlantDoc-Dataset (Singh et al., "PlantDoc: A Dataset for Visual Plant
Disease Detection", CODS-COMAD 2020). Licence: Creative Commons Attribution 4.0.

Only the PlantDoc classes that match one of our 38 PlantVillage classes are kept. Nothing here is ever trained on:
- PlantDoc "train" -> field-val (used only to compare configs)
- PlantDoc "test"  -> field-test (evaluated once, at the end)

Writes data/plantdoc/{train,test}/... (git-ignored) and data/plantdoc/manifest.csv.
Run: python scripts/download_plantdoc.py
"""
import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

ZIP_URL = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
OUT_DIR = config.PLANTDOC_DIR
ZIP_PATH = OUT_DIR / "PlantDoc-Dataset-master.zip"

# PlantDoc folder -> PlantVillage class. (*) = judgement call, listed in the README.
PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",  # (*) apple rust in the US is mostly cedar-apple rust
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",  # (*) PlantDoc just says "leaf spot"
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",  # (*) assumed healthy
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",  # (*) PlantDoc doesn't say northern/southern
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",  # (*)
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",  # (*)
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
    # "Tomato two spotted spider mites leaf" has only 2 train images and none in test -> dropped
}


def download():
    if ZIP_PATH.exists():
        print(f"Using existing {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.0f} MB)")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ZIP_PATH.with_suffix(".part")
    req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "plant-disease-student-project"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if done % (50 << 20) < (1 << 20):
                print(f"  {done / 1e6:.0f} MB", flush=True)
    tmp.rename(ZIP_PATH)  # only a complete download gets the final name


def extract():
    rows, bad, skipped = [], 0, set()
    with zipfile.ZipFile(ZIP_PATH) as z:
        for info in z.infolist():
            parts = info.filename.split("/")  # PlantDoc-Dataset-master/<split>/<class>/<file>
            if info.is_dir() or len(parts) != 4 or parts[1] not in ("train", "test"):
                continue
            split, folder, name = parts[1], parts[2], parts[3]
            if folder not in PLANTDOC_TO_PV:
                skipped.add(folder)
                continue
            data = z.read(info)
            try:
                img = Image.open(io.BytesIO(data))
                img.load()
            except Exception:
                bad += 1  # unreadable files are reported, not silently fixed
                continue
            # store as RGB JPEG with a hash-based name (some PlantDoc names are very long / odd)
            out = OUT_DIR / split / folder / f"{hashlib.sha1(data).hexdigest()[:16]}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                img.convert("RGB").save(out, quality=95)
            rows.append({"path": str(out.relative_to(OUT_DIR)).replace("\\", "/"), "split": split,
                         "plantdoc_class": folder, "label": PLANTDOC_TO_PV[folder], "original": name})
    with open(OUT_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "test"):
        print(f"{s}: {sum(r['split'] == s for r in rows)} images kept")
    print(f"unreadable: {bad} | skipped folders: {sorted(skipped)}")


if __name__ == "__main__":
    download()
    extract()

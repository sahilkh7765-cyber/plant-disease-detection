"""Download PlantVillage (color, 38 classes) from a public Hugging Face mirror, no login needed.

Mirror: BrandonFors/Plant-Diseases-PlantVillage-Dataset (CC0, parquet, 54,305 images).
We merge its train/test splits and make our own stratified split later in src/dataset.py.
Images are saved as data/plantvillage/<class>/<idx>.jpg, resized so the short side is 256 px.

Run: python scripts/download_data.py
"""
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, RESIZE_SIZE  # noqa: E402

REPO_ID = "BrandonFors/Plant-Diseases-PlantVillage-Dataset"
EXPECTED_CLASSES = 38
EXPECTED_IMAGES = 54305


def get_class_names(parquet_path):
    # class names are stored in the HF features metadata of the parquet schema
    meta = pq.read_schema(parquet_path).metadata[b"huggingface"]
    return json.loads(meta)["info"]["features"]["label"]["names"]


def resize_short_side(img, size):
    w, h = img.size
    scale = size / min(w, h)
    if scale >= 1:  # PlantVillage images are 256x256 already, don't upscale
        return img
    return img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)


def main():
    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".parquet"))
    print("Parquet files:", files)

    class_names = None
    idx = 0
    for fname in files:
        path = hf_hub_download(REPO_ID, fname, repo_type="dataset")
        names = get_class_names(path)
        if class_names is None:
            class_names = names
        assert names == class_names, "class lists differ between parquet files"

        pf = pq.ParquetFile(path)
        n_batches = -(-pf.metadata.num_rows // 256)  # ceil division
        for batch in tqdm(pf.iter_batches(batch_size=256), desc=fname, total=n_batches):
            rows = batch.to_pydict()
            for img_dict, label in zip(rows["image"], rows["label"]):
                out_dir = DATA_DIR / class_names[label]
                out_dir.mkdir(parents=True, exist_ok=True)
                img = Image.open(io.BytesIO(img_dict["bytes"])).convert("RGB")
                resize_short_side(img, RESIZE_SIZE).save(out_dir / f"{idx:06d}.jpg", quality=95)
                idx += 1

    n_classes = sum(1 for d in DATA_DIR.iterdir() if d.is_dir())
    print(f"Saved {idx} images in {n_classes} classes to {DATA_DIR}")
    if n_classes != EXPECTED_CLASSES or idx != EXPECTED_IMAGES:
        print(f"WARNING: expected {EXPECTED_CLASSES} classes / {EXPECTED_IMAGES} images")


if __name__ == "__main__":
    main()

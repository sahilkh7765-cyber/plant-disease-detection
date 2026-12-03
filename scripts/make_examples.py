"""Copy a few test-split images to examples/ and save Grad-CAM figures to docs/ for the README.

Run after training: python scripts/make_examples.py
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.gradcam import explain  # noqa: E402
from src.predict import load_model, predict, pretty  # noqa: E402

# one image each from a few visually different classes (test split only, never seen in training)
WANTED = ["Tomato___Early_blight", "Apple___Cedar_apple_rust", "Corn_(maize)___Common_rust_",
          "Grape___Black_rot", "Potato___healthy"]


def main():
    split = json.loads(config.SPLIT_FILE.read_text())
    names = split["class_names"]
    picks = {}
    for rel, label in split["test"]:
        if names[label] in WANTED and names[label] not in picks:
            picks[names[label]] = rel

    ex_dir, docs_dir = config.ROOT / "examples", config.ROOT / "docs"
    ex_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)

    model, class_names, model_name = load_model(config.BEST_MODEL_PATH)
    fig, axes = plt.subplots(2, len(WANTED), figsize=(3 * len(WANTED), 6.4))
    for col, cls in enumerate(WANTED):
        dst = ex_dir / f"{cls.split('___')[0].split('_')[0].lower()}_{col}.jpg"
        shutil.copy(config.DATA_DIR / picks[cls], dst)
        img = Image.open(dst)
        top = predict(model, class_names, img, top_k=1)[0]
        cam, _ = explain(model, model_name, img)
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"True: {pretty(cls)}", fontsize=8)
        axes[1, col].imshow(cam)
        axes[1, col].set_title(f"Pred: {pretty(top[0])} ({top[1]:.1%})", fontsize=8)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(docs_dir / "gradcam_examples.png", dpi=110)
    print("Saved examples to", ex_dir, "and figure to", docs_dir / "gradcam_examples.png")


if __name__ == "__main__":
    main()

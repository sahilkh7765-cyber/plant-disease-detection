"""Evaluate a trained model on the held-out test split, and compare all models.

Example: python -m src.evaluate --model mobilenet
Compare: python -m src.evaluate --compare
"""
import argparse
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src import config
from src.dataset import get_loaders
from src.predict import load_model
from src.train import run_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def collect_predictions(model, loader, device):
    preds, labels = [], []
    for x, y in tqdm(loader, desc="test", leave=False):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        preds.append(out.argmax(1).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(preds).numpy()


CPU_THREADS = 2  # same as the free Hugging Face CPU Space (2 vCPU)


@torch.no_grad()
def cpu_latency_ms(model, n_warmup=10, n_runs=100):
    """Median single-image latency on CPU, which is what the HF Space will run on."""
    # pin threads explicitly: torch's default can change after CUDA/DataLoader use
    torch.set_num_threads(CPU_THREADS)
    model = model.to("cpu").eval()
    x = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    for _ in range(n_warmup):
        model(x)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def plot_confusion(cm, class_names, path):
    fig, ax = plt.subplots(figsize=(14, 12))
    # row-normalise so small classes are readable
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)  # avoid 0/0 for empty classes
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(model_name, subset=None):
    out_dir = run_dir(model_name, subset)
    ckpt_path = out_dir / "best.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_model(ckpt_path, device=device)

    loaders, _ = get_loaders(subset=subset)
    y_true, y_pred = collect_predictions(model, loaders["test"], device)

    labels = list(range(len(class_names)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)
    plot_confusion(confusion_matrix(y_true, y_pred, labels=labels), class_names, out_dir / "confusion_matrix.png")

    train_meta = json.loads((out_dir / "train_meta.json").read_text())
    metrics = {
        "model": model_name,
        "test_images": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "size_mb": ckpt_path.stat().st_size / 1024**2,
        "cpu_ms_per_image": cpu_latency_ms(model),
        "cpu_threads": CPU_THREADS,
        "train_time_min": train_meta["train_time_sec"] / 60,
        "epochs": train_meta["epochs"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def compare(subset=None):
    rows = []
    for name in config.MODEL_NAMES:
        path = run_dir(name, subset) / "metrics.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
        else:
            print(f"Skipping {name}: no metrics.json (run evaluate first)")
    df = pd.DataFrame(rows)
    df.to_csv(config.OUTPUT_DIR / "comparison.csv", index=False)

    # markdown table to paste into the README
    lines = [f"| Model | Test accuracy | Macro F1 | Size (MB) | CPU ms / image ({CPU_THREADS} threads) "
             "| Training time (min) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['size_mb']:.1f} | "
                     f"{r['cpu_ms_per_image']:.1f} | {r['train_time_min']:.1f} |")
    table = "\n".join(lines)
    (config.OUTPUT_DIR / "comparison.md").write_text(table + "\n")
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=config.MODEL_NAMES)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    if args.compare:
        compare(args.subset)
    elif args.model:
        evaluate(args.model, args.subset)
    else:
        parser.error("give --model NAME or --compare")


if __name__ == "__main__":
    main()

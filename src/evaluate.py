"""Evaluate a trained model on the held-out test split, and compare all models.

Example: python -m src.evaluate --model mobilenet
Compare: python -m src.evaluate --compare
39-class run: python -m src.evaluate --model efficientnet --negatives
Rejection:  python -m src.evaluate --rejection efficientnet_neg   then   --compare-neg
"""
import argparse
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src import config
from src.dataset import get_loaders, make_loader, make_negative_split, make_split
from src.predict import load_model, predict, pretty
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


def evaluate(model_name, subset=None, negatives=False):
    out_dir = run_dir(model_name, subset, negatives)
    ckpt_path = out_dir / "best.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_model(ckpt_path, device=device)

    loaders, _ = get_loaders(subset=subset, negatives=negatives)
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


@torch.no_grad()
def collect_probs(model, loader, device):
    """Full-precision softmax outputs (thresholds are applied to these, as in the deployed app)."""
    probs, labels = [], []
    for x, y in tqdm(loader, desc="probs", leave=False):
        probs.append(torch.softmax(model(x.to(device, non_blocking=True)).float(), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def rejection_report(run_name):
    """Leaf accuracy + rejection metrics for one run (old 38-class or new 39-class model).

    - leaves: the original 8,146-image test split; a leaf predicted as "Not a leaf" counts as wrong
    - negatives: the 500 held-out negatives, never used for training or validation
    - "low confidence" = top-1 probability < config.LOW_CONF (what the app warns about)
    """
    out_dir = config.OUTPUT_DIR / run_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_model(out_dir / "best.pth", device=device)
    neg_idx = class_names.index(config.NEG_CLASS) if config.NEG_CLASS in class_names else -1
    n_leaf_classes = len(make_split()["class_names"])

    leaf_items = [tuple(x) for x in make_split()["test"]]
    neg_split = make_negative_split()
    hold_items = [(str(config.NEG_DIR / p), neg_idx) for p, _ in neg_split["holdout"]]
    hold_sources = np.array([s for _, s in neg_split["holdout"]])

    p_leaf, y_leaf = collect_probs(model, make_loader(leaf_items, train=False), device)
    p_neg, _ = collect_probs(model, make_loader(hold_items, train=False), device)
    pred_leaf, conf_leaf = p_leaf.argmax(1), p_leaf.max(1)
    pred_neg, conf_neg = p_neg.argmax(1), p_neg.max(1)

    low = config.LOW_CONF
    by_class = pred_neg == neg_idx
    by_conf = conf_neg < low
    report = {
        "run": run_name,
        "num_classes": len(class_names),
        "leaf_test_images": int(len(y_leaf)),
        "leaf_accuracy": float((pred_leaf == y_leaf).mean()),
        "leaf_macro_f1": float(f1_score(y_leaf, pred_leaf, average="macro", labels=list(range(n_leaf_classes)),
                                        zero_division=0)),
        "leaf_false_reject_rate": float((pred_leaf == neg_idx).mean()),
        "leaf_low_conf_rate": float((conf_leaf < low).mean()),
        "leaf_flagged_rate": float(((pred_leaf == neg_idx) | (conf_leaf < low)).mean()),
        "holdout_negatives": int(len(pred_neg)),
        "neg_reject_by_class": float(by_class.mean()),
        "neg_reject_by_low_conf": float(by_conf.mean()),
        "neg_reject_either": float((by_class | by_conf).mean()),
        "neg_confident_wrong": float((~by_class & ~by_conf).mean()),  # crop class with >= 0.70: the bad case
        "per_source": {
            s: {"n": int((hold_sources == s).sum()),
                "reject_by_class": float(by_class[hold_sources == s].mean()),
                "reject_either": float((by_class | by_conf)[hold_sources == s].mean())}
            for s in sorted(set(hold_sources))
        },
        "photos": {},
    }

    # the two internet photos (local only, git-ignored)
    cpu_model, _, _ = load_model(out_dir / "best.pth", device="cpu")
    for path in sorted((config.ROOT / "test_images").glob("*.jpg")):
        top = predict(cpu_model, class_names, Image.open(path), top_k=3)
        report["photos"][path.name] = [(pretty(n), round(p, 4)) for n, p in top]

    (out_dir / "rejection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def compare_negatives(old_run="efficientnet", new_run="efficientnet_neg"):
    old, new = (json.loads((config.OUTPUT_DIR / r / "rejection.json").read_text()) for r in (old_run, new_run))
    pct = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    rows = [
        ("Leaf test accuracy (8,146 images, 38 classes)", "leaf_accuracy", pct),
        ("Leaf macro F1 (38 classes)", "leaf_macro_f1", lambda v: f"{v:.4f}"),
        ("Leaves predicted 'Not a leaf' (false reject)", "leaf_false_reject_rate", pct),
        (f"Leaves with top-1 < {config.LOW_CONF:.2f} (warning shown)", "leaf_low_conf_rate", pct),
        ("Held-out negatives predicted 'Not a leaf'", "neg_reject_by_class", pct),
        (f"Held-out negatives with top-1 < {config.LOW_CONF:.2f}", "neg_reject_by_low_conf", pct),
        ("Held-out negatives rejected or warned (either)", "neg_reject_either", pct),
        (f"Held-out negatives confidently called a crop (>= {config.LOW_CONF:.2f})", "neg_confident_wrong", pct),
    ]
    lines = ["| Metric | Old (38 classes) | New (39 classes) |", "|---|---|---|"]
    lines += [f"| {label} | {fmt(old[k])} | {fmt(new[k])} |" for label, k, fmt in rows]
    table = "\n".join(lines)
    (config.OUTPUT_DIR / "comparison_negatives.md").write_text(table + "\n")
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=config.MODEL_NAMES)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--negatives", action="store_true", help="evaluate the 39-class run")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--rejection", metavar="RUN", help="rejection metrics for outputs/RUN, e.g. efficientnet_neg")
    parser.add_argument("--compare-neg", action="store_true", help="old vs new rejection table")
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    if args.compare:
        compare(args.subset)
    elif args.compare_neg:
        compare_negatives()
    elif args.rejection:
        rejection_report(args.rejection)
    elif args.model:
        evaluate(args.model, args.subset, args.negatives)
    else:
        parser.error("give --model NAME, --rejection RUN, --compare or --compare-neg")


if __name__ == "__main__":
    main()

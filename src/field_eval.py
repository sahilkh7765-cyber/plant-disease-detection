"""Evaluation for the field-photo optimisation of the 38-class model.

Eval sets (all with the normal eval transform: resize 256, center-crop 224):
- pv_test_grouped   PlantVillage, grouped split test (near-duplicates kept in one split)
- pv_val_grouped    PlantVillage, grouped split val (used for temperature T_pv)
- pv_test_original  PlantVillage, original random split test
- pv_test_leakfree  original test images with no near-duplicate in the original train split
- field_val         PlantDoc "train" images (never trained on; used ONLY to compare configs / fit T_field)
- field_test        PlantDoc "test" images (evaluated once, at the end)

Logits are cached per checkpoint in <run dir>/logits_<set>.npz, so metrics can be recomputed cheaply.
"""
import csv
import json

import numpy as np
import torch
from sklearn.metrics import f1_score

from src import config
from src.dataset import make_loader, make_split
from src.predict import load_model

EVAL_SETS = ["pv_test_grouped", "pv_val_grouped", "pv_test_original", "pv_test_leakfree", "field_val", "field_test"]
N_BINS = 15


def plantdoc_items(split, class_names):
    """(absolute path, PlantVillage label index) for PlantDoc 'train' (field-val) or 'test' (field-test)."""
    manifest = config.PLANTDOC_DIR / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} missing. Run: python scripts/download_plantdoc.py")
    index = {n: i for i, n in enumerate(class_names)}
    rows = csv.DictReader(open(manifest, encoding="utf-8"))
    return [(str(config.PLANTDOC_DIR / r["path"]), index[r["label"]]) for r in rows
            if r["split"] == split and r.get("exclude", "") != "1"]


def eval_items(name):
    """Items for one eval set; labels use the 38 PlantVillage class indices."""
    if name.startswith("field_"):
        return plantdoc_items("train" if name == "field_val" else "test", make_split()["class_names"])
    if name == "pv_test_original":
        split = make_split()
        return [tuple(x) for x in split["test"]]
    grouped = json.loads(config.GROUPED_SPLIT_FILE.read_text())
    key = {"pv_test_grouped": "test", "pv_val_grouped": "val", "pv_test_leakfree": "leakfree_original_test"}[name]
    return [tuple(x) for x in grouped[key]]


@torch.no_grad()
def collect_logits(model, items, device, batch_size=128, workers=None):
    # workers can be lowered when RAM is tight; preprocessing is the same either way
    workers = config.NUM_WORKERS if workers is None else workers
    loader = make_loader(items, train=False, batch_size=batch_size, num_workers=workers)
    outs, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outs.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy()


def get_logits(ckpt_path, set_name, device=None, workers=None):
    """Cached logits + labels for one checkpoint on one eval set."""
    cache = ckpt_path.parent / f"logits_{set_name}.npz"
    if cache.exists() and cache.stat().st_mtime > ckpt_path.stat().st_mtime:
        d = np.load(cache)
        return d["logits"], d["labels"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_model(ckpt_path, device)
    assert len(class_names) == 38, "field optimisation is for the 38-class model only"
    logits, labels = collect_logits(model, eval_items(set_name), device, workers=workers)
    np.savez_compressed(cache, logits=logits, labels=labels)
    return logits, labels


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, labels, n_bins=N_BINS):
    """Expected calibration error: weighted gap between confidence and accuracy over equal-width bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(total)


def metrics(logits, labels, temperature=1.0, low_conf=config.LOW_CONF):
    probs = softmax(logits, temperature)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == labels
    flagged = conf < low_conf
    present = sorted(set(labels.tolist()))  # macro F1 over the classes that actually occur in this set
    return {
        "n": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
        "ece": ece(probs, labels),
        "correct_flagged": float(flagged[correct].mean()) if correct.any() else None,  # want low
        "wrong_flagged": float(flagged[~correct].mean()) if (~correct).any() else None,  # want high
    }


def fit_temperature(logits, labels):
    """Single temperature T > 0 minimising NLL on the given (validation) logits."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # optimise log T so T stays positive
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())

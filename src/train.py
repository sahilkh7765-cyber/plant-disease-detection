"""Fine-tune a pretrained CNN on PlantVillage.

Example: python -m src.train --model mobilenet --epochs 5
Smoke test: python -m src.train --model mobilenet --epochs 1 --subset 500
"""
import argparse
import json
import random
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from src import config
from src.dataset import get_loaders
from src.model import build_model

matplotlib.use("Agg")  # no GUI needed, we only save PNGs
import matplotlib.pyplot as plt  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(model_name, subset, negatives=False, run_name=None):
    # keep smoke-test, negative-class and optimisation runs separate so they never overwrite the original runs
    if run_name:
        return config.OUTPUT_DIR / (f"opt_{run_name}" + ("_subset" if subset else ""))
    name = model_name + ("_neg" if negatives else "") + ("_subset" if subset else "")
    return config.OUTPUT_DIR / name


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise just evaluates."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "val"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def plot_history(df, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(df.epoch, df.train_loss, label="train")
    ax1.plot(df.epoch, df.val_loss, label="val")
    ax1.set_title("Loss")
    ax2.plot(df.epoch, df.train_acc, label="train")
    ax2.plot(df.epoch, df.val_acc, label="val")
    ax2.set_title("Accuracy")
    for ax in (ax1, ax2):
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mobilenet", choices=config.MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--subset", type=int, default=None, help="train on N images only (smoke test)")
    parser.add_argument("--negatives", action="store_true", help="add the 39th 'Not a leaf' class")
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    # field-photo optimisation of the 38-class model (each experiment changes one of these)
    parser.add_argument("--split", default="original", choices=["original", "grouped"])
    parser.add_argument("--aug", default="base", choices=["base", "strong"])
    parser.add_argument("--bg-paste", action="store_true", help="class-balanced background replacement")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--run-name", help="saves to outputs/opt_<run-name>/")
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS, help="DataLoader workers (fewer = less RAM)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | model: {args.model} | epochs: {args.epochs} | subset: {args.subset} | "
          f"negatives: {args.negatives} | split: {args.split} | aug: {args.aug} | bg-paste: {args.bg_paste} | "
          f"label smoothing: {args.label_smoothing} | seed: {args.seed}")

    loaders, class_names = get_loaders(args.batch_size, args.subset, num_workers=args.workers, negatives=args.negatives,
                                       split_name=args.split,
                                       aug=args.aug, bg_paste=args.bg_paste)
    print(f"train {len(loaders['train'].dataset)} | val {len(loaders['val'].dataset)} | "
          f"test {len(loaders['test'].dataset)} | classes {len(class_names)}")

    model = build_model(args.model, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out_dir = run_dir(args.model, args.subset, args.negatives, args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc, history = 0.0, []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch}/{args.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}  [{time.time() - start:.0f}s]")

        if va_acc > best_acc:
            best_acc = va_acc
            ckpt = {"model_name": args.model, "class_names": class_names, "state_dict": model.state_dict()}
            torch.save(ckpt, out_dir / "best.pth")

    train_time = time.time() - start
    df = pd.DataFrame(history)
    df.to_csv(out_dir / "history.csv", index=False)
    plot_history(df, out_dir / "history.png")
    meta = {"model": args.model, "epochs": args.epochs, "subset": args.subset, "negatives": args.negatives,
            "num_classes": len(class_names), "batch_size": args.batch_size, "split": args.split, "aug": args.aug,
            "bg_paste": args.bg_paste, "label_smoothing": args.label_smoothing, "seed": args.seed,
            "lr": args.lr, "best_val_acc": best_acc, "train_time_sec": train_time, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done in {train_time / 60:.1f} min. Best val acc {best_acc:.4f}. Saved to {out_dir}")


if __name__ == "__main__":
    main()

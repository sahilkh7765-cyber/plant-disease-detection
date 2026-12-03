"""Stratified 70/15/15 split and DataLoaders for PlantVillage."""
import csv
import json

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config


def get_transforms(train):
    norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        norm,
    ])


def scan_images(data_dir=config.DATA_DIR):
    """Return (relative paths, labels, class_names) with classes in sorted order."""
    class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    paths, labels = [], []
    for label, name in enumerate(class_names):
        for p in sorted((data_dir / name).glob("*.jpg")):
            paths.append(f"{name}/{p.name}")
            labels.append(label)
    return paths, labels, class_names


def make_split(seed=config.SEED):
    """Stratified 70/15/15 split, cached to disk so every model sees the same images."""
    if config.SPLIT_FILE.exists():
        return json.loads(config.SPLIT_FILE.read_text())

    paths, labels, class_names = scan_images()
    if not paths:
        raise FileNotFoundError(f"No images in {config.DATA_DIR}. Run: python scripts/download_data.py")

    # first carve off 30%, then split that half/half into val and test
    hold = config.VAL_FRAC + config.TEST_FRAC
    tr_p, rest_p, tr_y, rest_y = train_test_split(paths, labels, test_size=hold, stratify=labels, random_state=seed)
    va_p, te_p, va_y, te_y = train_test_split(
        rest_p, rest_y, test_size=config.TEST_FRAC / hold, stratify=rest_y, random_state=seed
    )
    split = {
        "class_names": class_names,
        "train": list(zip(tr_p, tr_y)),
        "val": list(zip(va_p, va_y)),
        "test": list(zip(te_p, te_y)),
    }
    config.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SPLIT_FILE.write_text(json.dumps(split))
    return split


def take_subset(items, n, seed=config.SEED):
    """Stratified sample of n items, for quick smoke tests."""
    if n is None or n >= len(items):
        return items
    labels = [y for _, y in items]
    # need at least one sample per class for stratify to work
    n = max(n, len(set(labels)))
    sub, _ = train_test_split(items, train_size=n, stratify=labels, random_state=seed)
    return sub


class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel_path, label = self.items[i]
        # negatives are stored as absolute paths; joining an absolute path just returns it
        img = Image.open(config.DATA_DIR / rel_path).convert("RGB")
        return self.transform(img), label


# ---------------------------------------------------------------- negative class
def split_negatives(paths, sources, n_leaf_images, n_leaf_classes, seed=config.SEED,
                    holdout=config.NEG_HOLDOUT, cap_factor=config.NEG_CAP_FACTOR):
    """Hold out `holdout` negatives first, cap the rest at cap_factor x the average leaf class,
    then split 70/15/15. Every step is stratified by source so each set has the same mix."""
    idx = list(range(len(paths)))
    rest, hold = train_test_split(idx, test_size=holdout, stratify=sources, random_state=seed)

    cap = round(cap_factor * n_leaf_images / n_leaf_classes)
    if len(rest) > cap:
        rest, _ = train_test_split(rest, train_size=cap, stratify=[sources[i] for i in rest], random_state=seed)

    hold_frac = config.VAL_FRAC + config.TEST_FRAC
    tr, other = train_test_split(rest, test_size=hold_frac, stratify=[sources[i] for i in rest], random_state=seed)
    va, te = train_test_split(other, test_size=config.TEST_FRAC / hold_frac,
                              stratify=[sources[i] for i in other], random_state=seed)
    pick = lambda ids: [(paths[i], sources[i]) for i in sorted(ids)]  # noqa: E731
    return {"cap": cap, "train": pick(tr), "val": pick(va), "test": pick(te), "holdout": pick(hold)}


def make_negative_split():
    """Negative-class split, cached like the leaf split. The leaf split.json is never touched."""
    if config.NEG_SPLIT_FILE.exists():
        return json.loads(config.NEG_SPLIT_FILE.read_text())
    manifest = config.NEG_DIR / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} missing. Run: python scripts/download_negatives.py")

    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    leaf = make_split()
    n_leaf = sum(len(leaf[k]) for k in ["train", "val", "test"])
    split = split_negatives([r["path"] for r in rows], [r["source"] for r in rows], n_leaf, len(leaf["class_names"]))
    config.NEG_SPLIT_FILE.write_text(json.dumps(split))
    return split


def negative_items(name):
    """(absolute path, label) pairs for one negative split; label = 38, right after the 38 crop classes."""
    neg = make_negative_split()
    label = len(make_split()["class_names"])
    return [(str(config.NEG_DIR / p), label) for p, _ in neg[name]]


def make_loader(items, train, batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS):
    return DataLoader(
        LeafDataset(items, get_transforms(train=train)),
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def get_loaders(batch_size=config.BATCH_SIZE, subset=None, num_workers=config.NUM_WORKERS, negatives=False):
    split = make_split()
    class_names = list(split["class_names"])
    if negatives:
        class_names.append(config.NEG_CLASS)
    loaders = {}
    for name in ["train", "val", "test"]:
        items = [tuple(x) for x in split[name]]
        if negatives:
            items += negative_items(name)
        if subset:
            # val/test get a proportional slice of the subset
            items = take_subset(items, subset if name == "train" else max(subset // 4, 1))
        loaders[name] = make_loader(items, name == "train", batch_size, num_workers)
    return loaders, class_names

"""Central settings so every script uses the same paths, seed and hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "plantvillage"
OUTPUT_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
SPLIT_FILE = OUTPUT_DIR / "split.json"
# Two EfficientNet-B0 checkpoints are shipped side by side (see README "Two models and what went wrong")
MODEL_38_PATH = MODELS_DIR / "model_38.pth"  # Model A: 38 crop classes, always names a disease
MODEL_39_PATH = MODELS_DIR / "model_39.pth"  # Model B: + "Not a leaf / unsupported"
MODEL_38_FIELD_PATH = MODELS_DIR / "model_38_field.pth"  # Model C: 38 classes, field-tuned experiment (README)
MODELS = {
    "A": ("Model A: 38 classes", MODEL_38_PATH),
    "B": ("Model B: 39 classes (rejects non-leaves)", MODEL_39_PATH),
    "C": ("Model C: 38 classes, field-tuned experiment", MODEL_38_FIELD_PATH),
}
BEST_MODEL_PATH = MODEL_39_PATH  # default for the CLI scripts

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15

IMG_SIZE = 224
RESIZE_SIZE = 256  # images are stored at 256 px, then cropped to 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 64  # fits easily in 8 GB VRAM with mixed precision
NUM_WORKERS = 4
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 5

MODEL_NAMES = ["mobilenet", "resnet18", "efficientnet"]

# 39th class: "Not a leaf / unsupported" (non-leaf images and leaves of unsupported plants)
NEG_DIR = ROOT / "data" / "negatives"
NEG_CLASS = "Not_a_leaf"  # appended last, so the 38 crop labels keep indices 0-37
NEG_PRETTY = "Not a leaf / unsupported"
NEG_SPLIT_FILE = OUTPUT_DIR / "split_negatives.json"
NEG_HOLDOUT = 500  # never used for training or validation
NEG_CAP_FACTOR = 3  # negatives capped at 3x the average leaf class size
LOW_CONF = 0.70  # below this top-1 probability the app shows a warning

# Field-photo optimisation of the 38-class model (Model C)
GROUPED_SPLIT_FILE = OUTPUT_DIR / "split_grouped.json"  # near-duplicates kept in one split
PLANTDOC_DIR = ROOT / "data" / "plantdoc"  # real field photos, evaluation only (never trained on)
MASK_DIR = ROOT / "data" / "masks"  # leaf masks for background replacement

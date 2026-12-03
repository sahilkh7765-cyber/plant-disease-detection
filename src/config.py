"""Central settings so every script uses the same paths, seed and hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "plantvillage"
OUTPUT_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
SPLIT_FILE = OUTPUT_DIR / "split.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"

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

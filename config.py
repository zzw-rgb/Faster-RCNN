from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "VOC"
CLASSES_PATH = DATASET_DIR / "classes.txt"

WEIGHTS_DIR = PROJECT_ROOT / "weights"
RESNET_WEIGHTS_DIR = WEIGHTS_DIR / "resnet"
DEFAULT_MODEL_PATH = WEIGHTS_DIR / "best_epoch_weights.pth"

IMAGE_DIR = PROJECT_ROOT / "img"
OUTPUT_DIR = PROJECT_ROOT / "img_out"
MAP_OUTPUT_DIR = PROJECT_ROOT / "map_out"

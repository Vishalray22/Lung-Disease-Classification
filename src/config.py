"""Shared paths and image settings for the lung X-ray project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SPLIT_DIR = OUTPUT_DIR / "splits"
SPLIT_FILE = SPLIT_DIR / "split_indices.npz"
IMAGE_SIZE = 224
RANDOM_SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def create_output_dirs() -> None:
    """Create project output folders when a command needs them."""
    for path in (
        OUTPUT_DIR,
        CHECKPOINT_DIR,
        SPLIT_DIR,
        OUTPUT_DIR / "plots",
        OUTPUT_DIR / "gradcam",
    ):
        path.mkdir(parents=True, exist_ok=True)

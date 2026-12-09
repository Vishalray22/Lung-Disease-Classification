"""Copy only X-ray images from the Kaggle dataset into ImageFolder folders."""

import shutil
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT_DIR / "raw" / "COVID-19_Radiography_Dataset"
DESTINATION_ROOT = ROOT_DIR / "data"
CLASS_NAMES = ("COVID", "Normal", "Lung_Opacity", "Viral Pneumonia")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def prepare_data() -> dict[str, int]:
    """Copy the source class image folders, excluding masks and other files."""
    counts = {}
    for class_name in CLASS_NAMES:
        source_dir = SOURCE_ROOT / class_name / "images"
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"Expected image folder not found: {source_dir}. "
                "Check the extracted Kaggle dataset layout."
            )
        destination_dir = DESTINATION_ROOT / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        image_files = sorted(
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for source_path in image_files:
            shutil.copy2(source_path, destination_dir / source_path.name)
        counts[class_name] = len(image_files)
        print(f"{class_name}: {counts[class_name]} images copied")
    return counts


if __name__ == "__main__":
    prepare_data()

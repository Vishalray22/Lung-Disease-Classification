"""Generate Grad-CAM overlays for every held-out test image."""

import argparse
from pathlib import Path

import torch

from config import DATA_DIR, OUTPUT_DIR, create_output_dirs
from dataset import create_datasets
from utils import (
    get_device,
    inference_transform,
    load_checkpoint,
    make_gradcam,
    overlay_gradcam,
)
from train import MODEL_NAMES


def generate_gradcam(model_name: str, data_dir: Path = DATA_DIR) -> int:
    create_output_dirs()
    device = get_device()
    _train_set, _val_set, test_set, class_names, _targets = create_datasets(data_dir)
    model, checkpoint_classes, _checkpoint = load_checkpoint(model_name, device)
    if class_names != checkpoint_classes:
        raise ValueError("Dataset classes do not match the saved model checkpoint.")

    output_root = OUTPUT_DIR / "gradcam" / model_name
    saved_count = 0
    for sample_index in range(len(test_set)):
        image_path, true_index = test_set.dataset.samples[test_set.indices[sample_index]]
        from PIL import Image

        original = Image.open(image_path).convert("RGB")
        input_tensor = inference_transform()(original).unsqueeze(0).to(device)
        with torch.enable_grad():
            logits = model(input_tensor)
            predicted_index = int(logits.argmax(dim=1).item())
            heatmap = make_gradcam(model, input_tensor, predicted_index)
        category = "correct" if predicted_index == true_index else "misclassified"
        class_dir = output_root / category / class_names[true_index]
        class_dir.mkdir(parents=True, exist_ok=True)
        output_path = class_dir / f"{sample_index:06d}_{Path(image_path).name}"
        overlay_gradcam(original, heatmap).save(output_path)
        saved_count += 1

    print(f"Saved {saved_count} test-image overlays under {output_root}")
    return saved_count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_gradcam(args.model, args.data_dir)

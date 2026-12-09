"""Utilities shared by training, evaluation, Grad-CAM, and the app."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from config import (
    CHECKPOINT_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
)
from models import build_model


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_checkpoint_path(model_name: str, checkpoint_dir: Path = CHECKPOINT_DIR) -> Path:
    return checkpoint_dir / f"{model_name}_best.pth"


def load_checkpoint(model_name: str, device: torch.device):
    """Load the selected model checkpoint and its class mapping."""
    checkpoint_path = get_checkpoint_path(model_name)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train this model first."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_name") != model_name:
        raise ValueError(f"Checkpoint does not contain model '{model_name}'.")
    class_names = checkpoint.get("class_names")
    if not class_names:
        raise ValueError("Checkpoint is missing its class-name mapping.")
    model = build_model(model_name, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, checkpoint


def inference_transform() -> transforms.Compose:
    """Preprocess one RGB image in the same way as evaluation images."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def make_gradcam(model: nn.Module, image_tensor: torch.Tensor, class_index: int):
    """Return a normalized Grad-CAM heatmap for one model input."""
    target_layer = next(
        (module for module in reversed(list(model.modules())) if isinstance(module, nn.Conv2d)),
        None,
    )
    if target_layer is None:
        raise ValueError("Grad-CAM needs a model containing a convolution layer.")

    activations = []
    gradients = []

    def save_activation(_module, _inputs, output):
        activations.append(output)
        output.register_hook(gradients.append)

    activation_handle = target_layer.register_forward_hook(save_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image_tensor)
        if class_index < 0 or class_index >= logits.shape[1]:
            raise ValueError(f"Invalid Grad-CAM class index: {class_index}")
        logits[0, class_index].backward()
        activation = activations[0]
        gradient = gradients[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * activation).sum(dim=1, keepdim=True).relu()
        heatmap = torch.nn.functional.interpolate(
            heatmap,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        heatmap = heatmap.detach()
        maximum = heatmap.max()
        if maximum > 0:
            heatmap = heatmap / maximum
        return heatmap.cpu().numpy()
    finally:
        activation_handle.remove()


def overlay_gradcam(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Blend a colorized heatmap with the original image."""
    import matplotlib

    original = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    color_map = matplotlib.colormaps["jet"]
    colored = (color_map(heatmap)[..., :3] * 255).astype(np.uint8)
    heat_image = Image.fromarray(colored).resize(original.size)
    return Image.blend(original, heat_image, alpha=0.4)

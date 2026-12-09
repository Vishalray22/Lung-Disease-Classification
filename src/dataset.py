"""ImageFolder datasets and reproducible stratified data splits."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import (
    DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
    SPLIT_FILE,
)


def get_transforms(augment: bool = False) -> transforms.Compose:
    """Build the training or evaluation image transformations."""
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if augment:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def load_split_indices(
    targets: list[int], split_file: Path = SPLIT_FILE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved indices or create a deterministic stratified 70/15/15 split."""
    target_array = np.asarray(targets)
    if split_file.exists():
        with np.load(split_file) as saved:
            train_indices = saved["train"]
            val_indices = saved["validation"]
            test_indices = saved["test"]
        combined = np.concatenate((train_indices, val_indices, test_indices))
        if (
            len(combined) == len(target_array)
            and len(np.unique(combined)) == len(target_array)
            and np.array_equal(np.sort(combined), np.arange(len(target_array)))
        ):
            return train_indices, val_indices, test_indices

    indices = np.arange(len(target_array))
    try:
        train_indices, remainder = train_test_split(
            indices,
            test_size=0.30,
            random_state=RANDOM_SEED,
            stratify=target_array,
        )
        val_indices, test_indices = train_test_split(
            remainder,
            test_size=0.50,
            random_state=RANDOM_SEED,
            stratify=target_array[remainder],
        )
    except ValueError as error:
        raise ValueError(
            "A stratified 70/15/15 split needs enough images in every class. "
            "Add more images or check the class folders."
        ) from error

    split_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        split_file,
        train=train_indices,
        validation=val_indices,
        test=test_indices,
    )
    return train_indices, val_indices, test_indices


def create_datasets(
    data_dir: Path = DATA_DIR,
) -> tuple[Subset, Subset, Subset, list[str], np.ndarray]:
    """Create train/validation/test subsets, with augmentation only for training."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}. Run prepare_data.py first."
        )

    training_images = datasets.ImageFolder(
        root=str(data_dir), transform=get_transforms(augment=True)
    )
    evaluation_images = datasets.ImageFolder(
        root=str(data_dir), transform=get_transforms(augment=False)
    )
    if training_images.classes != evaluation_images.classes:
        raise RuntimeError("Training and evaluation class mappings do not match.")

    train_indices, val_indices, test_indices = load_split_indices(
        training_images.targets
    )
    return (
        Subset(training_images, train_indices.tolist()),
        Subset(evaluation_images, val_indices.tolist()),
        Subset(evaluation_images, test_indices.tolist()),
        training_images.classes,
        np.asarray(training_images.targets),
    )


def create_loaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 16,
    device: torch.device | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str], np.ndarray]:
    """Create loaders; workers are kept at zero for reliable Windows execution."""
    train_set, val_set, test_set, classes, targets = create_datasets(data_dir)
    use_pin_memory = device is not None and device.type == "cuda"
    loaders = (
        DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=use_pin_memory,
        ),
        DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_pin_memory,
        ),
        DataLoader(
            test_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_pin_memory,
        ),
    )
    return (*loaders, classes, targets)

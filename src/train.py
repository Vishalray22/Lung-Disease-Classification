"""Train a selected model and save its best checkpoint and learning curves."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from config import CHECKPOINT_DIR, DATA_DIR, OUTPUT_DIR, create_output_dirs
from dataset import create_loaders
from models import build_model
from utils import get_device, set_seed


MODEL_NAMES = ("baseline", "resnet18", "densenet121", "efficientnet_b0")


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training or validation epoch."""
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size
    if sample_count == 0:
        raise ValueError("A data split is empty; check the dataset size.")
    return loss_sum / sample_count, correct / sample_count


def save_curves(history: dict[str, list[float]], model_name: str) -> Path:
    """Save loss and accuracy curves as a single PNG."""
    plot_dir = OUTPUT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["validation_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["validation_accuracy"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.legend()
        axis.grid(True, alpha=0.3)
    figure.suptitle(f"{model_name} training curves")
    figure.tight_layout()
    output_path = plot_dir / f"{model_name}_training_curves.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def train_model(
    model_name: str,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    batch_size: int | None = None,
    data_dir: Path = DATA_DIR,
    patience: int = 5,
) -> dict:
    """Train one model, stopping early when validation loss stops improving."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Choose one of: {', '.join(MODEL_NAMES)}")
    if epochs < 1 or learning_rate <= 0 or patience < 1:
        raise ValueError("Epochs, learning rate, and patience must be positive.")

    set_seed()
    device = get_device()
    if batch_size is None:
        batch_size = 32 if device.type == "cuda" else 16
    create_output_dirs()
    train_loader, val_loader, _test_loader, class_names, targets = create_loaders(
        data_dir, batch_size=batch_size, device=device
    )
    train_indices = np.load(
        OUTPUT_DIR / "splits" / "split_indices.npz"
    )["train"]
    train_targets = targets[train_indices]
    class_counts = np.bincount(train_targets, minlength=len(class_names))
    if np.any(class_counts == 0):
        raise ValueError("Each class must have training images.")
    class_weights = len(train_targets) / (len(class_names) * class_counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )

    model = build_model(model_name, len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }
    best_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(val_accuracy)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"validation loss {val_loss:.4f}, accuracy {val_accuracy:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "best_validation_loss": best_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    curves_path = save_curves(history, model_name)
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Training curves: {curves_path}")
    return {
        "model_name": model_name,
        "checkpoint_path": checkpoint_path,
        "history": history,
        "device": str(device),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train_model(
        model_name=arguments.model,
        epochs=arguments.epochs,
        learning_rate=arguments.lr,
        batch_size=arguments.batch_size,
        data_dir=arguments.data_dir,
    )

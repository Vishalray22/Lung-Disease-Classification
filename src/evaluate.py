"""Evaluate a saved model on the held-out test split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from config import DATA_DIR, OUTPUT_DIR, create_output_dirs
from dataset import create_loaders
from utils import get_device, load_checkpoint
from train import MODEL_NAMES


def evaluate_model(model_name: str, data_dir: Path = DATA_DIR) -> dict:
    create_output_dirs()
    device = get_device()
    _train_loader, _val_loader, test_loader, class_names, _targets = create_loaders(
        data_dir, batch_size=32 if device.type == "cuda" else 16, device=device
    )
    model, checkpoint_classes, _checkpoint = load_checkpoint(model_name, device)
    if class_names != checkpoint_classes:
        raise ValueError(
            "Dataset class order differs from the checkpoint. Retrain the model "
            "or restore the matching dataset."
        )

    true_labels = []
    predicted_labels = []
    probabilities = []
    with torch.inference_mode():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1).cpu().numpy())
            predicted_labels.extend(logits.argmax(dim=1).cpu().numpy())
            true_labels.extend(labels.numpy())

    if not true_labels:
        raise ValueError("The test split is empty.")
    labels = np.arange(len(class_names))
    accuracy = accuracy_score(true_labels, predicted_labels)
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    try:
        macro_auc = roc_auc_score(
            true_labels,
            np.asarray(probabilities),
            labels=labels,
            multi_class="ovr",
            average="macro",
        )
    except ValueError as error:
        raise ValueError(
            "Macro ROC-AUC could not be computed; ensure the test split contains "
            "at least one image from every class."
        ) from error

    report["accuracy"] = {"precision": accuracy, "recall": accuracy, "f1-score": accuracy, "support": len(true_labels)}
    report_frame = pd.DataFrame.from_dict(report, orient="index")
    report_frame["macro_roc_auc"] = np.nan
    report_frame.loc["macro avg", "macro_roc_auc"] = macro_auc
    report_frame.index.name = "class_or_average"
    report_path = OUTPUT_DIR / f"{model_name}_classification_report.csv"
    report_frame.to_csv(report_path)

    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=labels,
        yticks=labels,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{model_name} confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    confusion_path = OUTPUT_DIR / f"{model_name}_confusion_matrix.png"
    figure.savefig(confusion_path, dpi=150)
    plt.close(figure)

    result = {
        "model": model_name,
        "accuracy": float(accuracy),
        "macro_roc_auc": float(macro_auc),
        "class_report": report,
        "confusion_matrix": matrix,
        "report_path": report_path,
        "confusion_matrix_path": confusion_path,
    }
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Macro ROC-AUC: {macro_auc:.4f}")
    for class_name in class_names:
        print(
            f"{class_name}: recall="
            f"{report[class_name]['recall']:.4f}"
        )
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {confusion_path}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args.model, args.data_dir)

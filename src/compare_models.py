"""Train and compare all project models on the same saved data split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR, OUTPUT_DIR, create_output_dirs
from evaluate import evaluate_model
from train import MODEL_NAMES, train_model


def compare_models(
    epochs: int = 10,
    learning_rate: float = 1e-4,
    batch_size: int | None = None,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    create_output_dirs()
    results = []
    for model_name in MODEL_NAMES:
        print(f"\n===== Training {model_name} =====")
        train_model(
            model_name,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            data_dir=data_dir,
        )
        metrics = evaluate_model(model_name, data_dir)
        row = {
            "model": model_name,
            "test_accuracy": metrics["accuracy"],
            "macro_roc_auc": metrics["macro_roc_auc"],
        }
        for class_name, class_metrics in metrics["class_report"].items():
            if isinstance(class_metrics, dict) and "recall" in class_metrics:
                row[f"{class_name}_recall"] = class_metrics["recall"]
                row[f"{class_name}_f1"] = class_metrics["f1-score"]
        results.append(row)

    frame = pd.DataFrame(results)
    csv_path = OUTPUT_DIR / "model_comparison.csv"
    frame.to_csv(csv_path, index=False)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(frame["model"], frame["test_accuracy"], color="steelblue")
    axis.set(
        title="Test accuracy by model",
        xlabel="Model",
        ylabel="Accuracy",
        ylim=(0, 1),
    )
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    chart_path = OUTPUT_DIR / "model_comparison.png"
    figure.savefig(chart_path, dpi=150)
    plt.close(figure)
    print(f"Comparison CSV: {csv_path}")
    print(f"Comparison chart: {chart_path}")
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare_models(args.epochs, args.lr, args.batch_size, args.data_dir)

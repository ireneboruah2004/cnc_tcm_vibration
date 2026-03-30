from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASS_NAMES = ["fresh", "worn", "end_of_life"]


def load_report(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_confusion_matrix(cm_csv: Path, title: str, out_png: Path) -> None:
    df = pd.read_csv(cm_csv, index_col=0)
    arr = df.values.astype(np.int64)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_yticks(np.arange(len(df.index)))
    ax.set_xticklabels(df.columns, rotation=30, ha="right")
    ax.set_yticklabels(df.index)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_loss_curves(histories: Dict[str, List[Dict[str, float]]], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for model_name, history in histories.items():
        epochs = [int(row["epoch"]) for row in history]
        train_loss = [float(row["train_loss"]) for row in history]
        val_loss = [float(row["val_loss"]) for row in history]

        ax.plot(epochs, train_loss, marker="o", linewidth=1.8, label=f"{model_name} train")
        ax.plot(epochs, val_loss, marker="s", linewidth=1.8, linestyle="--", label=f"{model_name} val")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss Curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def build_comparison_table(raw_report: Dict[str, object], spec_report: Dict[str, object], out_csv: Path, out_md: Path) -> None:
    rows = [
        {
            "model": "raw1d",
            "best_epoch": int(raw_report["best_epoch"]),
            "best_val_loss": float(raw_report["best_val_loss"]),
            "test_loss": float(raw_report["test_loss"]),
            "test_accuracy": float(raw_report["test_metrics"]["accuracy"]),
            "test_macro_f1": float(raw_report["test_metrics"]["macro_f1"]),
        },
        {
            "model": "spec2d",
            "best_epoch": int(spec_report["best_epoch"]),
            "best_val_loss": float(spec_report["best_val_loss"]),
            "test_loss": float(spec_report["test_loss"]),
            "test_accuracy": float(spec_report["test_metrics"]["accuracy"]),
            "test_macro_f1": float(spec_report["test_metrics"]["macro_f1"]),
        },
    ]

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    md_lines = [
        "| Model | Best Epoch | Best Val Loss | Test Loss | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['best_epoch']} | {row['best_val_loss']:.4f} | {row['test_loss']:.4f} | {row['test_accuracy']:.4f} | {row['test_macro_f1']:.4f} |"
        )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    raw_dir = root / "models" / "results_raw1d"
    spec_dir = root / "models" / "results_spec2d"
    exp_dir = root / "docs" / "experiments"

    raw_report = load_report(raw_dir / "report.json")
    spec_report = load_report(spec_dir / "report.json")

    plot_confusion_matrix(
        raw_dir / "confusion_matrix.csv",
        title="Confusion Matrix - raw1d",
        out_png=exp_dir / "confusion_matrix_raw1d.png",
    )
    plot_confusion_matrix(
        spec_dir / "confusion_matrix.csv",
        title="Confusion Matrix - spec2d",
        out_png=exp_dir / "confusion_matrix_spec2d.png",
    )

    plot_loss_curves(
        {
            "raw1d": raw_report["history"],
            "spec2d": spec_report["history"],
        },
        out_png=exp_dir / "loss_curves.png",
    )

    build_comparison_table(
        raw_report,
        spec_report,
        out_csv=exp_dir / "comparison_table.csv",
        out_md=exp_dir / "comparison_table.md",
    )

    summary_md = exp_dir / "experiment_results.md"
    summary = [
        "# Experiment Results",
        "",
        "## Setup",
        "- Dataset: synthetic CNC vibration (`data/tcm_results_synth/tcm_manifest.csv`)",
        "- Split strategy: grouped split by run_id (train/val/test = 0.5/0.25/0.25)",
        "- Task: 3-class wear classification (fresh, worn, end_of_life)",
        "",
        "## Accuracy",
        f"- raw1d test accuracy: {float(raw_report['test_metrics']['accuracy']):.4f}",
        f"- spec2d test accuracy: {float(spec_report['test_metrics']['accuracy']):.4f}",
        "",
        "## Comparison Table",
        "See `docs/experiments/comparison_table.md`.",
        "",
        "## Confusion Matrix",
        "- ![Raw1D Confusion Matrix](confusion_matrix_raw1d.png)",
        "- ![Spec2D Confusion Matrix](confusion_matrix_spec2d.png)",
        "",
        "## Loss Curves",
        "- ![Loss Curves](loss_curves.png)",
    ]

    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")

    print("Generated experiment artifacts in:", exp_dir)


if __name__ == "__main__":
    main()

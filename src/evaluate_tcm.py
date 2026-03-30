from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tcm_config import CLASS_NAMES
from tcm_data import TCMDataset, WearClassMapper, grouped_train_val_test_split, load_manifest_csv
from tcm_metrics import accuracy, confusion_matrix, macro_f1, mae, per_class_recall, r2_score, rmse
from tcm_models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained TCM model")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-json", type=str, default="outputs/tcm_eval_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt["args"]

    manifest = load_manifest_csv(args.manifest_csv)
    train_df, val_df, test_df = grouped_train_val_test_split(
        manifest,
        group_col=train_args["group_col"],
        val_fraction=train_args["val_fraction"],
        test_fraction=train_args["test_fraction"],
        seed=train_args["seed"],
    )

    eval_df = val_df if args.split == "val" else test_df
    mapper = WearClassMapper()

    mode = "raw" if train_args["model"] == "raw1d" else "spec"
    ds = TCMDataset(
        eval_df,
        mode=mode,
        target_type=train_args["target"],
        fs_hz=train_args["fs"],
        window_size=train_args["window_size"],
        overlap=train_args["overlap"],
        bandpass_hz=(train_args["band_low"], train_args["band_high"]),
        mapper=mapper,
        train_augment=False,
        seed=train_args["seed"],
        vb_norm_max=train_args["vb_norm_max"],
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(
        model_name=train_args["model"],
        in_channels=ckpt["in_channels"],
        n_outputs=ckpt["n_outputs"],
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    target_type = train_args["target"]
    criterion: nn.Module = nn.CrossEntropyLoss() if target_type == "classification" else nn.MSELoss()

    total_loss = 0.0
    preds_all = []
    targets_all = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = criterion(out, y if target_type == "classification" else y.float())
            total_loss += loss.item() * x.size(0)
            preds_all.append(out.detach().cpu().numpy())
            targets_all.append(y.detach().cpu().numpy())

    pred_np = np.concatenate(preds_all, axis=0)
    y_np = np.concatenate(targets_all, axis=0)
    avg_loss = total_loss / len(loader.dataset)

    if target_type == "classification":
        y_pred = np.argmax(pred_np, axis=1)
        y_true = y_np.astype(int)
        cm = confusion_matrix(y_true, y_pred, n_classes=len(CLASS_NAMES))
        recalls = per_class_recall(y_true, y_pred, n_classes=len(CLASS_NAMES))
        metrics = {
            "loss": avg_loss,
            "accuracy": accuracy(y_true, y_pred),
            "macro_f1": macro_f1(y_true, y_pred, n_classes=len(CLASS_NAMES)),
            "per_class_recall": {CLASS_NAMES[i]: float(recalls[i]) for i in range(len(CLASS_NAMES))},
            "confusion_matrix": cm.tolist(),
        }
    else:
        y_true = y_np.reshape(-1)
        y_pred = pred_np.reshape(-1)
        metrics = {
            "loss": avg_loss,
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }

    output_path = Path(args.save_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved evaluation report to", output_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

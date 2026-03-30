from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from tcm_config import CLASS_NAMES, TCMDefaults, WearThresholds
from tcm_data import (
    TCMDataset,
    WearClassMapper,
    compute_class_weights,
    grouped_train_val_test_split,
    load_manifest_csv,
)
from tcm_metrics import accuracy, confusion_matrix, macro_f1, mae, per_class_recall, r2_score, rmse
from tcm_models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train deep-learning TCM model on CNC vibration")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="models/tcm")
    parser.add_argument("--model", type=str, default="spec2d", choices=["raw1d", "spec2d"])
    parser.add_argument("--target", type=str, default="classification", choices=["classification", "regression"])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fs", type=int, default=TCMDefaults.fs_hz)
    parser.add_argument("--window-size", type=int, default=TCMDefaults.window_size)
    parser.add_argument("--overlap", type=float, default=TCMDefaults.overlap)
    parser.add_argument("--band-low", type=float, default=TCMDefaults.bandpass_hz[0])
    parser.add_argument("--band-high", type=float, default=TCMDefaults.bandpass_hz[1])
    parser.add_argument("--group-col", type=str, default="run_id")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--vb-norm-max", type=float, default=0.5)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_type: str,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    outputs_all = []
    targets_all = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = criterion(out, y if target_type == "classification" else y.float())
            total_loss += loss.item() * x.size(0)
            outputs_all.append(out.detach().cpu())
            targets_all.append(y.detach().cpu())

    outputs = torch.cat(outputs_all, dim=0).numpy()
    targets = torch.cat(targets_all, dim=0).numpy()
    avg_loss = total_loss / len(loader.dataset)

    if target_type == "classification":
        preds = np.argmax(outputs, axis=1)
        y_true = targets.astype(int)
        metrics = {
            "accuracy": accuracy(y_true, preds),
            "macro_f1": macro_f1(y_true, preds, n_classes=len(CLASS_NAMES)),
        }
        return avg_loss, metrics, y_true, preds

    y_pred = outputs.reshape(-1)
    y_true = targets.reshape(-1)
    metrics = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }
    return avg_loss, metrics, y_true, y_pred


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest_csv(args.manifest_csv)
    mapper = WearClassMapper(WearThresholds())

    train_df, val_df, test_df = grouped_train_val_test_split(
        manifest,
        group_col=args.group_col,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    mode = "raw" if args.model == "raw1d" else "spec"
    band = (args.band_low, args.band_high)

    train_ds = TCMDataset(
        train_df,
        mode=mode,
        target_type=args.target,
        fs_hz=args.fs,
        window_size=args.window_size,
        overlap=args.overlap,
        bandpass_hz=band,
        mapper=mapper,
        train_augment=True,
        seed=args.seed,
        vb_norm_max=args.vb_norm_max,
    )
    val_ds = TCMDataset(
        val_df,
        mode=mode,
        target_type=args.target,
        fs_hz=args.fs,
        window_size=args.window_size,
        overlap=args.overlap,
        bandpass_hz=band,
        mapper=mapper,
        train_augment=False,
        seed=args.seed,
        vb_norm_max=args.vb_norm_max,
    )
    test_ds = TCMDataset(
        test_df,
        mode=mode,
        target_type=args.target,
        fs_hz=args.fs,
        window_size=args.window_size,
        overlap=args.overlap,
        bandpass_hz=band,
        mapper=mapper,
        train_augment=False,
        seed=args.seed,
        vb_norm_max=args.vb_norm_max,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    sample_x, _ = train_ds[0]
    in_channels = int(sample_x.shape[0]) if args.model == "raw1d" else 3
    n_outputs = len(CLASS_NAMES) if args.target == "classification" else 1

    model = build_model(
        model_name=args.model,
        in_channels=in_channels,
        n_outputs=n_outputs,
        pretrained=not args.no_pretrained,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.target == "classification":
        train_class_ids = train_df["vb_mm"].apply(mapper.class_id).tolist()
        class_weights = compute_class_weights(train_class_ids, n_classes=len(CLASS_NAMES)).to(device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.MSELoss()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y if args.target == "classification" else y.float())
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        val_loss, val_metrics, _, _ = evaluate_epoch(model, val_loader, criterion, device, args.target)

        epoch_log = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics,
        }
        history.append(epoch_log)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "in_channels": in_channels,
                    "n_outputs": n_outputs,
                    "class_names": CLASS_NAMES,
                },
                out_dir / "best.pt",
            )
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                break

        print(f"Epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} metrics={val_metrics}")

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_metrics, y_true, y_pred = evaluate_epoch(model, test_loader, criterion, device, args.target)

    report: Dict[str, object] = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
        "splits": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "group_col": args.group_col,
            "train_groups": sorted(train_df[args.group_col].astype(str).unique().tolist()),
            "val_groups": sorted(val_df[args.group_col].astype(str).unique().tolist()),
            "test_groups": sorted(test_df[args.group_col].astype(str).unique().tolist()),
        },
    }

    if args.target == "classification":
        cm = confusion_matrix(y_true.astype(int), y_pred.astype(int), n_classes=len(CLASS_NAMES))
        recalls = per_class_recall(y_true.astype(int), y_pred.astype(int), n_classes=len(CLASS_NAMES))
        report["confusion_matrix"] = cm.tolist()
        report["per_class_recall"] = {CLASS_NAMES[i]: float(recalls[i]) for i in range(len(CLASS_NAMES))}
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(out_dir / "confusion_matrix.csv")

    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Training complete. Best checkpoint:", out_dir / "best.pt")
    print("Evaluation report:", out_dir / "report.json")


if __name__ == "__main__":
    main()

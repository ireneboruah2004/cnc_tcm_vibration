from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from tcm_config import CLASS_NAMES, TCMDefaults
from tcm_data import TCMDataset, WearClassMapper, compute_class_weights, load_manifest_csv
from tcm_metrics import accuracy, macro_f1, mae, r2_score, rmse
from tcm_models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grouped k-fold training for TCM")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="models/tcm_kfold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--group-col", type=str, default="run_id")
    parser.add_argument("--model", type=str, default="spec2d", choices=["raw1d", "spec2d"])
    parser.add_argument("--target", type=str, default="classification", choices=["classification", "regression"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fs", type=int, default=TCMDefaults.fs_hz)
    parser.add_argument("--window-size", type=int, default=TCMDefaults.window_size)
    parser.add_argument("--overlap", type=float, default=TCMDefaults.overlap)
    parser.add_argument("--band-low", type=float, default=TCMDefaults.bandpass_hz[0])
    parser.add_argument("--band-high", type=float, default=TCMDefaults.bandpass_hz[1])
    parser.add_argument("--vb-norm-max", type=float, default=0.5)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_group_folds(groups: List[str], k: int, seed: int) -> List[List[str]]:
    if k < 2:
        raise ValueError("k must be >= 2")
    if len(groups) < k:
        raise ValueError("Number of unique groups must be >= number of folds")

    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)

    folds: List[List[str]] = [[] for _ in range(k)]
    for i, g in enumerate(shuffled):
        folds[i % k].append(g)
    return folds


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_type: str,
) -> Tuple[float, Dict[str, float]]:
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
        return avg_loss, {
            "accuracy": accuracy(y_true, preds),
            "macro_f1": macro_f1(y_true, preds, n_classes=len(CLASS_NAMES)),
        }

    y_pred = outputs.reshape(-1)
    y_true = targets.reshape(-1)
    return avg_loss, {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest_csv(args.manifest_csv)
    if args.group_col not in manifest.columns:
        raise SystemExit(f"Group column not in manifest: {args.group_col}")

    groups = sorted(manifest[args.group_col].astype(str).unique().tolist())
    folds = build_group_folds(groups, k=args.folds, seed=args.seed)

    mapper = WearClassMapper()
    band = (args.band_low, args.band_high)
    mode = "raw" if args.model == "raw1d" else "spec"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_results: List[Dict[str, float | int]] = []

    for fold_idx, val_groups in enumerate(folds, start=1):
        fold_dir = out_dir / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        val_mask = manifest[args.group_col].astype(str).isin(val_groups)
        train_df = manifest[~val_mask].reset_index(drop=True)
        val_df = manifest[val_mask].reset_index(drop=True)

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
            seed=args.seed + fold_idx,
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
            seed=args.seed + fold_idx,
            vb_norm_max=args.vb_norm_max,
        )

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

        sample_x, _ = train_ds[0]
        in_channels = int(sample_x.shape[0]) if args.model == "raw1d" else 3
        n_outputs = len(CLASS_NAMES) if args.target == "classification" else 1

        model = build_model(args.model, in_channels=in_channels, n_outputs=n_outputs, pretrained=not args.no_pretrained).to(device)

        if args.target == "classification":
            train_class_ids = train_df["vb_mm"].apply(mapper.class_id).tolist()
            class_weights = compute_class_weights(train_class_ids, n_classes=len(CLASS_NAMES)).to(device)
            criterion: nn.Module = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.MSELoss()

        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_loss = float("inf")
        best_metrics: Dict[str, float] = {}
        best_epoch = -1
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad(set_to_none=True)
                out = model(x)
                loss = criterion(out, y if args.target == "classification" else y.float())
                loss.backward()
                optimizer.step()

            scheduler.step()
            val_loss, val_metrics = evaluate_epoch(model, val_loader, criterion, device, args.target)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = dict(val_metrics)
                best_epoch = epoch
                patience_counter = 0
                torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, fold_dir / "best.pt")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    break

        fold_result: Dict[str, float | int] = {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val_loss) if np.isfinite(best_val_loss) else -1.0,
        }
        for k, v in best_metrics.items():
            if np.isfinite(v):
                fold_result[k] = float(v)
        fold_results.append(fold_result)

        print(f"Fold {fold_idx}/{args.folds} complete: {fold_result}")

    summary: Dict[str, object] = {"folds": fold_results}

    numeric_keys = sorted({k for row in fold_results for k, v in row.items() if isinstance(v, float)})
    aggregate: Dict[str, Dict[str, float]] = {}
    for key in numeric_keys:
        vals = np.array([float(r[key]) for r in fold_results if key in r], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        aggregate[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    summary["aggregate"] = aggregate

    with open(out_dir / "kfold_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved k-fold report:", out_dir / "kfold_report.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

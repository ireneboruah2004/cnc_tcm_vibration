from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_LABEL_COLS = ["file", "vb_mm"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PHM-style vibration files to TCM manifest CSV")
    parser.add_argument("--signals-root", type=str, required=True, help="Root directory containing raw signal files")
    parser.add_argument("--labels-csv", type=str, required=True, help="CSV with columns: file,vb_mm[,run_id,tool_id]")
    parser.add_argument("--output-dir", type=str, default="data/phm2010_prepared")
    parser.add_argument("--default-run-id", type=str, default="run01")
    parser.add_argument("--default-tool-id", type=str, default="toolA")
    parser.add_argument("--delimiter", type=str, default=",", help="Delimiter for text/csv signal files")
    return parser.parse_args()


def load_signal(path: Path, delimiter: str) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        sig = np.load(path)
    elif suffix in {".csv", ".txt", ".dat"}:
        try:
            sig = np.loadtxt(path, delimiter=delimiter)
        except ValueError:
            sig = np.loadtxt(path)
    else:
        raise ValueError(f"Unsupported signal file format: {path}")

    if sig.ndim == 1:
        sig = sig[:, None]
    if sig.ndim != 2:
        raise ValueError(f"Signal must be 1D/2D array. Found shape {sig.shape} in {path}")

    return sig.astype(np.float32)


def main() -> None:
    args = parse_args()
    signals_root = Path(args.signals_root).expanduser().resolve()
    labels_csv = Path(args.labels_csv).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if not signals_root.exists():
        raise SystemExit(f"Signals root not found: {signals_root}")
    if not labels_csv.exists():
        raise SystemExit(f"Labels CSV not found: {labels_csv}")

    labels = pd.read_csv(labels_csv)
    missing = [c for c in REQUIRED_LABEL_COLS if c not in labels.columns]
    if missing:
        raise SystemExit(f"Labels CSV missing columns: {', '.join(missing)}")

    signals_out = out_dir / "signals"
    signals_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in labels.iterrows():
        rel_file = str(row["file"])
        vb_mm = float(row["vb_mm"])

        src = Path(rel_file)
        src = src if src.is_absolute() else (signals_root / src)
        src = src.expanduser().resolve()

        if not src.exists():
            raise SystemExit(f"Missing source signal for row {i}: {src}")

        dst = signals_out / f"{src.stem}.npy"
        if src.suffix.lower() == ".npy":
            shutil.copy2(src, dst)
        else:
            sig = load_signal(src, delimiter=args.delimiter)
            np.save(dst, sig)

        run_id = str(row["run_id"]) if "run_id" in labels.columns else args.default_run_id
        tool_id = str(row["tool_id"]) if "tool_id" in labels.columns else args.default_tool_id

        out_row = {
            "signal_path": str(dst),
            "vb_mm": vb_mm,
            "run_id": run_id,
            "tool_id": tool_id,
        }

        for col in ["spindle_rpm", "feed_mm_min", "depth_of_cut_mm"]:
            if col in labels.columns:
                out_row[col] = row[col]

        rows.append(out_row)

    manifest = pd.DataFrame(rows)
    manifest_path = out_dir / "tcm_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Saved manifest: {manifest_path}")
    print(f"Saved converted signals in: {signals_out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic CNC vibration dataset for TCM pipeline testing")
    parser.add_argument("--output-dir", type=str, default="data/tcm_synth")
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--passes-per-run", type=int, default=30)
    parser.add_argument("--signal-length", type=int, default=20000)
    parser.add_argument("--fs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def synth_wave(length: int, fs: int, vb_mm: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float32) / float(fs)

    # Base spindle harmonics with wear-driven high-frequency energy increase.
    f1 = rng.uniform(90.0, 160.0)
    f2 = 2.0 * f1
    wear_gain = 1.0 + (vb_mm * 4.0)

    base = 0.6 * np.sin(2.0 * np.pi * f1 * t) + 0.35 * np.sin(2.0 * np.pi * f2 * t)

    chatter_f = rng.uniform(1200.0, 2800.0)
    chatter = 0.15 * wear_gain * np.sin(2.0 * np.pi * chatter_f * t)

    impulsive = np.zeros_like(t)
    n_impulses = int(5 + vb_mm * 30)
    impulse_idx = rng.integers(200, length - 200, size=n_impulses)
    for idx in impulse_idx:
        width = rng.integers(8, 24)
        amp = rng.uniform(0.8, 1.6) * wear_gain
        span = np.arange(-width, width + 1)
        pulse = amp * np.exp(-(span**2) / (2.0 * (0.25 * width) ** 2))
        left = max(0, idx - width)
        right = min(length, idx + width + 1)
        p_left = width - (idx - left)
        p_right = p_left + (right - left)
        impulsive[left:right] += pulse[p_left:p_right]

    noise = rng.normal(0.0, 0.08 * wear_gain, size=length)

    x = base + 0.8 * chatter + impulsive + noise
    y = 0.9 * base + 0.6 * chatter + 0.8 * impulsive + rng.normal(0.0, 0.08 * wear_gain, size=length)
    z = 0.7 * base + 1.1 * chatter + 0.9 * impulsive + rng.normal(0.0, 0.08 * wear_gain, size=length)

    signal = np.stack([x, y, z], axis=1).astype(np.float32)
    return signal


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.output_dir)
    sig_dir = out_dir / "signals"
    sig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run_idx in range(args.runs):
        run_id = f"run{run_idx + 1:02d}"
        spindle_rpm = int(rng.choice([5000, 6000, 7000, 8000]))
        feed_mm_min = int(rng.choice([250, 300, 350, 400]))
        doc_mm = float(rng.choice([0.4, 0.5, 0.6, 0.8]))

        vb_start = float(rng.uniform(0.02, 0.08))
        vb_end = float(rng.uniform(0.26, 0.45))

        for pass_idx in range(args.passes_per_run):
            alpha = pass_idx / max(1, args.passes_per_run - 1)
            vb_mm = vb_start * (1.0 - alpha) + vb_end * alpha

            sig = synth_wave(args.signal_length, args.fs, vb_mm, rng)
            path = sig_dir / f"{run_id}_pass{pass_idx + 1:03d}.npy"
            np.save(path, sig)

            rows.append(
                {
                    "signal_path": str(path.resolve()),
                    "vb_mm": round(vb_mm, 4),
                    "run_id": run_id,
                    "tool_id": "toolA",
                    "spindle_rpm": spindle_rpm,
                    "feed_mm_min": feed_mm_min,
                    "depth_of_cut_mm": doc_mm,
                }
            )

    manifest = pd.DataFrame(rows)
    manifest_path = out_dir / "tcm_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Synthetic signals saved to: {sig_dir}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from tcm_config import CLASS_NAMES, TCMDefaults, WearThresholds
from tcm_preprocessing import (
    add_gaussian_noise,
    build_window_starts,
    normalize_window,
    random_amplitude_scale,
    random_time_shift,
    remove_dc,
    safe_bandpass,
    stft_log_spectrogram,
)


REQUIRED_COLUMNS = ["signal_path", "vb_mm", "run_id"]


@dataclass(frozen=True)
class SampleIndex:
    row_idx: int
    start: int


class WearClassMapper:
    def __init__(self, thresholds: WearThresholds | None = None) -> None:
        self.thresholds = thresholds or WearThresholds()

    def class_id(self, vb_mm: float) -> int:
        if vb_mm < self.thresholds.fresh_max_mm:
            return 0
        if vb_mm <= self.thresholds.worn_max_mm:
            return 1
        return 2


def load_manifest_csv(path: str) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in manifest.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Manifest is missing required columns: {missing_str}")

    manifest = manifest.copy()
    manifest["signal_path"] = manifest["signal_path"].apply(lambda p: str(Path(p).expanduser().resolve()))
    return manifest


def grouped_train_val_test_split(
    df: pd.DataFrame,
    group_col: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if group_col not in df.columns:
        raise ValueError(f"Grouping column not found: {group_col}")

    groups = df[group_col].astype(str).unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    n_groups = len(groups)
    if n_groups < 3:
        raise ValueError("At least 3 unique groups are required for train/val/test split.")

    n_test = max(1, int(round(n_groups * test_fraction)))
    n_val = max(1, int(round(n_groups * val_fraction)))

    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test : n_test + n_val])
    train_groups = set(groups[n_test + n_val :])

    # Keep at least one group in each split.
    if len(train_groups) == 0 and len(val_groups) > 1:
        moved = next(iter(val_groups))
        val_groups.remove(moved)
        train_groups.add(moved)
    if len(train_groups) == 0 and len(test_groups) > 1:
        moved = next(iter(test_groups))
        test_groups.remove(moved)
        train_groups.add(moved)

    train_df = df[df[group_col].astype(str).isin(train_groups)].reset_index(drop=True)
    val_df = df[df[group_col].astype(str).isin(val_groups)].reset_index(drop=True)
    test_df = df[df[group_col].astype(str).isin(test_groups)].reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("Grouped split produced an empty partition. Add more runs or adjust fractions.")

    return train_df, val_df, test_df


def compute_class_weights(class_ids: Sequence[int], n_classes: int) -> torch.Tensor:
    class_ids_np = np.asarray(class_ids)
    total = len(class_ids_np)
    weights = np.zeros(n_classes, dtype=np.float32)
    for c in range(n_classes):
        count = np.sum(class_ids_np == c)
        weights[c] = (total / (n_classes * count)) if count > 0 else 0.0
    return torch.tensor(weights, dtype=torch.float32)


class TCMDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        df: pd.DataFrame,
        mode: str,
        target_type: str,
        fs_hz: int = TCMDefaults.fs_hz,
        window_size: int = TCMDefaults.window_size,
        overlap: float = TCMDefaults.overlap,
        bandpass_hz: Tuple[float, float] = TCMDefaults.bandpass_hz,
        mapper: WearClassMapper | None = None,
        train_augment: bool = False,
        seed: int = 42,
        vb_norm_max: float = 0.5,
    ) -> None:
        super().__init__()
        if mode not in {"raw", "spec"}:
            raise ValueError("mode must be one of: raw, spec")
        if target_type not in {"classification", "regression"}:
            raise ValueError("target_type must be one of: classification, regression")

        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.target_type = target_type
        self.fs_hz = fs_hz
        self.window_size = window_size
        self.overlap = overlap
        self.bandpass_hz = bandpass_hz
        self.mapper = mapper or WearClassMapper(WearThresholds())
        self.train_augment = train_augment
        self.rng = np.random.default_rng(seed)
        self.vb_norm_max = vb_norm_max

        self.defaults = TCMDefaults()
        self._signal_cache: Dict[str, np.ndarray] = {}
        self.sample_index: List[SampleIndex] = self._build_sample_index()

    def _load_signal(self, signal_path: str) -> np.ndarray:
        if signal_path in self._signal_cache:
            return self._signal_cache[signal_path]

        sig = np.load(signal_path)
        if sig.ndim == 1:
            sig = sig[:, None]
        if sig.ndim != 2:
            raise ValueError(f"Signal must be 1D or 2D array in file: {signal_path}")

        sig = sig.astype(np.float32)
        self._signal_cache[signal_path] = sig
        return sig

    def _build_sample_index(self) -> List[SampleIndex]:
        index: List[SampleIndex] = []
        for row_idx, row in self.df.iterrows():
            sig = self._load_signal(str(row["signal_path"]))
            starts = build_window_starts(len(sig), self.window_size, self.overlap)
            for s in starts:
                index.append(SampleIndex(row_idx=row_idx, start=int(s)))
        if not index:
            raise ValueError("No windows created. Check fs/window_size and signal lengths.")
        return index

    def __len__(self) -> int:
        return len(self.sample_index)

    def _preprocess_channel(self, x: np.ndarray) -> np.ndarray:
        x = remove_dc(x)
        x = safe_bandpass(x, self.fs_hz, self.bandpass_hz)
        if self.train_augment:
            snr_db = self.rng.uniform(self.defaults.snr_db_range[0], self.defaults.snr_db_range[1])
            x = add_gaussian_noise(x, snr_db=snr_db, rng=self.rng)
            x = random_amplitude_scale(x, self.defaults.amp_scale_range, self.rng)
            x = random_time_shift(x, self.defaults.time_shift_fraction, self.rng)
        x = normalize_window(x)
        return x.astype(np.float32)

    def _to_raw_tensor(self, window: np.ndarray) -> torch.Tensor:
        # Torch Conv1D expects (channels, length).
        return torch.from_numpy(window.T)

    def _to_spec_tensor(self, window: np.ndarray) -> torch.Tensor:
        specs = []
        for ch in range(window.shape[1]):
            specs.append(
                stft_log_spectrogram(
                    window[:, ch],
                    fs_hz=self.fs_hz,
                    nperseg=self.defaults.stft_nperseg,
                    noverlap=self.defaults.stft_noverlap,
                )
            )

        spec_arr = np.stack(specs, axis=0)
        spec_tensor = torch.from_numpy(spec_arr).float()

        # Map to RGB-like channels for ImageNet backbones.
        if spec_tensor.shape[0] == 1:
            spec_tensor = spec_tensor.repeat(3, 1, 1)
        elif spec_tensor.shape[0] == 2:
            third = 0.5 * (spec_tensor[0:1] + spec_tensor[1:2])
            spec_tensor = torch.cat([spec_tensor, third], dim=0)
        elif spec_tensor.shape[0] > 3:
            spec_tensor = spec_tensor[:3]

        spec_tensor = spec_tensor.unsqueeze(0)
        spec_tensor = F.interpolate(
            spec_tensor,
            size=(self.defaults.spec_size, self.defaults.spec_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Per-channel standardization.
        mean = spec_tensor.mean(dim=(1, 2), keepdim=True)
        std = spec_tensor.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (spec_tensor - mean) / std

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.sample_index[idx]
        row = self.df.iloc[sample.row_idx]

        sig = self._load_signal(str(row["signal_path"]))
        window = sig[sample.start : sample.start + self.window_size]
        processed = np.stack([self._preprocess_channel(window[:, ch]) for ch in range(window.shape[1])], axis=1)

        if self.mode == "raw":
            x = self._to_raw_tensor(processed)
        else:
            x = self._to_spec_tensor(processed)

        if self.target_type == "classification":
            target = torch.tensor(self.mapper.class_id(float(row["vb_mm"])), dtype=torch.long)
        else:
            y = float(row["vb_mm"]) / self.vb_norm_max
            target = torch.tensor([y], dtype=torch.float32)

        return x, target


def class_names() -> List[str]:
    return list(CLASS_NAMES)

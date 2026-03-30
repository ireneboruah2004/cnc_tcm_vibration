from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class WearThresholds:
    fresh_max_mm: float = 0.1
    worn_max_mm: float = 0.3


@dataclass(frozen=True)
class TCMDefaults:
    fs_hz: int = 20000
    window_size: int = 4096
    overlap: float = 0.5
    bandpass_hz: Tuple[float, float] = (1000.0, 10000.0)
    stft_nperseg: int = 256
    stft_noverlap: int = 128
    spec_size: int = 224
    snr_db_range: Tuple[float, float] = (20.0, 30.0)
    amp_scale_range: Tuple[float, float] = (0.9, 1.1)
    time_shift_fraction: float = 0.1


CLASS_NAMES = ["fresh", "worn", "end_of_life"]

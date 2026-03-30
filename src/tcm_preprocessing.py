from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft


def remove_dc(signal: np.ndarray) -> np.ndarray:
    return signal - np.mean(signal)


def safe_bandpass(
    signal: np.ndarray,
    fs_hz: int,
    band_hz: Tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    low_hz, high_hz = band_hz
    nyquist = fs_hz / 2.0
    low = max(1.0, low_hz)
    high = min(high_hz, nyquist * 0.98)
    if low >= high:
        return signal

    sos = butter(order, [low, high], btype="band", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, signal)


def build_window_starts(length: int, window_size: int, overlap: float) -> Iterable[int]:
    if length < window_size:
        return []

    stride = max(1, int(window_size * (1.0 - overlap)))
    return range(0, length - window_size + 1, stride)


def normalize_window(window: np.ndarray) -> np.ndarray:
    std = np.std(window)
    if std < 1e-8:
        return np.zeros_like(window)
    return (window - np.mean(window)) / std


def add_gaussian_noise(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_power = np.mean(signal**2)
    if signal_power < 1e-12:
        return signal
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def random_amplitude_scale(signal: np.ndarray, scale_range: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    scale = rng.uniform(scale_range[0], scale_range[1])
    return signal * scale


def random_time_shift(signal: np.ndarray, shift_fraction: float, rng: np.random.Generator) -> np.ndarray:
    max_shift = int(len(signal) * shift_fraction)
    if max_shift <= 0:
        return signal
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(signal, shift)


def stft_log_spectrogram(
    signal: np.ndarray,
    fs_hz: int,
    nperseg: int,
    noverlap: int,
) -> np.ndarray:
    _, _, zxx = stft(signal, fs=fs_hz, nperseg=nperseg, noverlap=noverlap, boundary=None)
    mag = np.abs(zxx)
    return np.log1p(mag)

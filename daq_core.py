"""Pure numerical and configuration helpers for the NI DAQ application.

This module intentionally has no Qt or NI-DAQmx imports so it can be tested on a
computer that does not have the device or NI drivers installed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.signal import get_window, stft


USB_6451_INPUT_RANGES = (10.0, 5.0, 2.5, 0.2)
USB_6451_MAX_RATE_PER_CHANNEL = 1_000_000.0
USB_6451_SIMULTANEOUS_ADCS = 8
USB_6451_SINGLE_ENDED_CHANNELS = 16
USB_6451_DIFFERENTIAL_CHANNELS = 8


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    input_ranges: tuple[float, ...]
    single_ended_channels: int
    differential_channels: int
    max_rate: float
    aggregate_rate: bool
    simultaneous_adcs: int
    terminal_modes: tuple[str, ...]


DEVICE_PROFILES = {
    "NI USB-6451": DeviceProfile(
        name="NI USB-6451",
        input_ranges=USB_6451_INPUT_RANGES,
        single_ended_channels=16,
        differential_channels=8,
        max_rate=1_000_000.0,
        aggregate_rate=False,
        simultaneous_adcs=8,
        terminal_modes=(
            "Default (recommended)",
            "Differential",
            "RSE",
            "NRSE",
            "Pseudodifferential",
        ),
    ),
    "NI USB-6003": DeviceProfile(
        name="NI USB-6003",
        input_ranges=(10.0,),
        single_ended_channels=8,
        differential_channels=4,
        max_rate=100_000.0,
        aggregate_rate=True,
        simultaneous_adcs=1,
        terminal_modes=("Default (recommended)", "Differential", "RSE"),
    ),
}


@dataclass(frozen=True)
class AcquisitionConfig:
    device_name: str
    channels: tuple[int, ...]
    requested_rate: float
    voltage_range: float
    terminal_mode: str
    device_model: str = "NI USB-6451"


def get_device_profile(name: str) -> DeviceProfile:
    try:
        return DEVICE_PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported DAQ model: {name}.") from exc


def maximum_rate_per_channel(profile: DeviceProfile, channel_count: int) -> float:
    if channel_count < 1:
        return 0.0
    if profile.aggregate_rate:
        return profile.max_rate / channel_count
    return profile.max_rate


def validate_acquisition_config(config: AcquisitionConfig) -> list[str]:
    """Validate hard limits and return non-fatal hardware notes.

    NI-DAQmx remains the authority for channel combinations and rate coercion.
    Unlike the previous application, this does not impose an incorrect aggregate
    1 MS/s limit across all channels.
    """
    if not config.device_name.strip():
        raise ValueError("The NI-DAQmx device name is empty.")
    if not config.channels:
        raise ValueError("Select at least one analog input channel.")
    if len(set(config.channels)) != len(config.channels):
        raise ValueError("The channel list contains duplicates.")
    profile = get_device_profile(config.device_model)
    channel_limit = (
        profile.differential_channels
        if config.terminal_mode == "Differential"
        else profile.single_ended_channels
    )
    if any(ch < 0 or ch >= channel_limit for ch in config.channels):
        raise ValueError(
            f"{profile.name} with {config.terminal_mode} supports ai0 through ai{channel_limit - 1}."
        )
    if not np.isfinite(config.requested_rate) or config.requested_rate <= 0:
        raise ValueError("The sampling rate must be greater than zero.")
    rate_limit = maximum_rate_per_channel(profile, len(config.channels))
    if config.requested_rate > rate_limit:
        if profile.aggregate_rate:
            raise ValueError(
                f"{profile.name} has a {profile.max_rate:,.0f} S/s aggregate limit. "
                f"With {len(config.channels)} channels, use at most {rate_limit:,.3f} S/s/ch."
            )
        raise ValueError(
            f"{profile.name} supports at most {rate_limit:,.0f} samples/s per channel."
        )
    if config.voltage_range not in profile.input_ranges:
        allowed = ", ".join(f"±{value:g} V" for value in profile.input_ranges)
        raise ValueError(f"Unsupported {profile.name} input range. Available ranges: {allowed}.")
    if config.terminal_mode not in profile.terminal_modes:
        raise ValueError(f"{config.terminal_mode} is not available for {profile.name}.")

    notes: list[str] = []
    if profile.name == "NI USB-6451" and len(config.channels) > profile.simultaneous_adcs:
        notes.append(
            "More than eight single-ended inputs use the USB-6451 multiplexed mode. "
            "NI-DAQmx will validate the selected channel combination and coerce the "
            "rate if required."
        )
    if profile.aggregate_rate and len(config.channels) > 1:
        notes.append(
            f"{profile.name} uses one multiplexed ADC. The {profile.max_rate:,.0f} S/s "
            "maximum is shared by all active channels."
        )
    return notes


def apply_calibration(
    raw_data: np.ndarray,
    channels: Sequence[int],
    gains: Sequence[float],
    offsets: Sequence[float],
) -> np.ndarray:
    """Return a calibrated copy of a channels x samples array."""
    data = np.asarray(raw_data, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != len(channels):
        raise ValueError("Calibration data shape does not match the selected channels.")
    channel_gains = np.asarray([gains[ch] for ch in channels], dtype=np.float64)[:, None]
    channel_offsets = np.asarray([offsets[ch] for ch in channels], dtype=np.float64)[:, None]
    return data * channel_gains + channel_offsets


def raw_saturation_mask(
    raw_data: np.ndarray, voltage_range: float, threshold: float = 0.98
) -> np.ndarray:
    """Return one saturation flag per channel, always using uncalibrated volts."""
    data = np.asarray(raw_data)
    if data.ndim != 2:
        raise ValueError("Expected a channels x samples array.")
    if not 0 < threshold <= 1:
        raise ValueError("Saturation threshold must be in the interval (0, 1].")
    return np.any(np.abs(data) >= abs(voltage_range) * threshold, axis=1)


def one_sided_amplitude_spectrum(
    signal: np.ndarray,
    sampling_rate: float,
    nfft: int,
    window_name: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a coherent-gain-corrected, one-sided amplitude spectrum."""
    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    y = y[np.isfinite(y)]
    if y.size < 2:
        raise ValueError("At least two finite samples are required for an FFT.")
    if sampling_rate <= 0 or nfft < 2:
        raise ValueError("Sampling rate and FFT size must be positive.")

    used = min(y.size, int(nfft))
    y = y[-used:]
    y = y - np.mean(y)
    if window_name.lower() == "none":
        window = np.ones(used)
    else:
        window = get_window(window_name.lower(), used, fftbins=True)
    coherent_sum = float(np.sum(window))
    if coherent_sum == 0:
        raise ValueError("The selected FFT window has zero coherent gain.")

    spectrum = np.abs(np.fft.rfft(y * window, n=int(nfft))) * (2.0 / coherent_sum)
    spectrum[0] *= 0.5
    if int(nfft) % 2 == 0:
        spectrum[-1] *= 0.5
    frequency = np.fft.rfftfreq(int(nfft), d=1.0 / sampling_rate)
    return frequency, spectrum


def compute_stft_db(
    signal: np.ndarray,
    sampling_rate: float,
    nperseg: int,
    overlap_percent: int,
    window_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a real-signal STFT and return frequency, time and dBV matrix."""
    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    y = y[np.isfinite(y)]
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero.")
    if nperseg < 16 or y.size < nperseg:
        raise ValueError("Not enough samples for the selected STFT segment size.")
    overlap_percent = int(overlap_percent)
    if not 0 <= overlap_percent < 100:
        raise ValueError("STFT overlap must be between 0 and 99 percent.")
    noverlap = min(nperseg - 1, int(nperseg * overlap_percent / 100))
    window = "hann" if window_name.lower() == "none" else window_name.lower()

    frequency, relative_time, zxx = stft(
        y,
        fs=sampling_rate,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        detrend="constant",
        return_onesided=True,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )
    magnitude = np.abs(zxx)
    if magnitude.shape[0] > 2:
        magnitude[1:-1, :] *= 2.0
    db = 20.0 * np.log10(np.maximum(magnitude, np.finfo(float).tiny))
    return frequency, relative_time, db


def minmax_decimate(
    x: np.ndarray, y: np.ndarray, max_output_points: int = 6000
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a trace while retaining the minimum and maximum of each bucket."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional arrays of equal length.")
    if x.size <= max_output_points or max_output_points < 4:
        return x, y

    bucket_count = max(1, max_output_points // 2)
    bucket_size = int(np.ceil(x.size / bucket_count))
    indices: list[np.ndarray] = []
    for start in range(0, x.size, bucket_size):
        stop = min(x.size, start + bucket_size)
        block = y[start:stop]
        if block.size == 0:
            continue
        local = np.array([int(np.argmin(block)), int(np.argmax(block))]) + start
        indices.append(np.unique(np.sort(local)))
    selected = np.concatenate(indices)
    return x[selected], y[selected]


class BlockRingBuffer:
    """A bounded rolling buffer that stores NumPy blocks instead of Python rows."""

    def __init__(self, num_channels: int, max_samples: int):
        if num_channels < 1 or max_samples < 1:
            raise ValueError("Buffer dimensions must be positive.")
        self.num_channels = int(num_channels)
        self.max_samples = int(max_samples)
        self._blocks: deque[tuple[int, np.ndarray]] = deque()
        self.sample_count = 0

    def clear(self) -> None:
        self._blocks.clear()
        self.sample_count = 0

    def set_limit(self, max_samples: int) -> None:
        self.max_samples = max(1, int(max_samples))
        self._trim()

    def append(self, start_sample: int, data: np.ndarray) -> None:
        block = np.asarray(data, dtype=np.float64)
        if block.ndim != 2 or block.shape[0] != self.num_channels:
            raise ValueError("Data block shape does not match the ring buffer.")
        if block.shape[1] == 0:
            return
        # The acquisition and writer treat blocks as immutable. Keep a reference
        # here rather than copying tens of megabytes every second.
        block.setflags(write=False)
        self._blocks.append((int(start_sample), block))
        self.sample_count += block.shape[1]
        self._trim()

    def _trim(self) -> None:
        while self._blocks and self.sample_count > self.max_samples:
            excess = self.sample_count - self.max_samples
            start, block = self._blocks[0]
            if excess >= block.shape[1]:
                self._blocks.popleft()
                self.sample_count -= block.shape[1]
            else:
                trimmed = block[:, excess:]
                trimmed.setflags(write=False)
                self._blocks[0] = (start + excess, trimmed)
                self.sample_count -= excess

    def recent(self, max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if not self._blocks:
            return np.empty(0, dtype=np.int64), np.empty((self.num_channels, 0))
        wanted = self.sample_count if max_samples is None else min(self.sample_count, int(max_samples))
        selected: list[tuple[int, np.ndarray]] = []
        collected = 0
        for start, block in reversed(self._blocks):
            selected.append((start, block))
            collected += block.shape[1]
            if collected >= wanted:
                break
        selected.reverse()
        sample_parts = [
            np.arange(start, start + block.shape[1], dtype=np.int64) for start, block in selected
        ]
        data = np.concatenate([block for _, block in selected], axis=1)
        samples = np.concatenate(sample_parts)
        if samples.size > wanted:
            samples = samples[-wanted:]
            data = data[:, -wanted:]
        return samples, data


def finite_float_sequence(values: Iterable[float], expected_length: int) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != expected_length or not all(np.isfinite(result)):
        raise ValueError("Calibration values must be finite and complete.")
    return result

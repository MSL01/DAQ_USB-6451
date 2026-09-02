"""Low-latency NI USB-6003/USB-6451 acquisition, logging and analysis.

The acquisition loop, disk writer and Qt presentation run independently. Raw
voltage blocks are immutable after capture so calibration is never applied twice.
"""

from __future__ import annotations

import csv
import json
import queue
import re
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nidaqmx
import numpy as np
import pyqtgraph as pg
from nidaqmx.constants import AcquisitionType, TaskMode, TerminalConfiguration
from nidaqmx.stream_readers import AnalogMultiChannelReader
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from daq_core import (
    AcquisitionConfig,
    BlockRingBuffer,
    DEVICE_PROFILES,
    apply_calibration,
    compute_stft_db,
    get_device_profile,
    maximum_rate_per_channel,
    minmax_decimate,
    one_sided_amplitude_spectrum,
    raw_saturation_mask,
    validate_acquisition_config,
)


APP_NAME = "NIDF DAQ - NI USB-6003 / USB-6451"
VERSION = "3.2.0"
MAX_CSV_BYTES = 500 * 1024 * 1024
MAX_DISPLAY_VALUES = 16_000_000  # about 128 MB of float64 data
REPLAY_SLIDER_STEPS = 100_000
TERMINAL_CONFIGS = {
    "Default (recommended)": TerminalConfiguration.DEFAULT,
    "Differential": TerminalConfiguration.DIFF,
    "RSE": TerminalConfiguration.RSE,
    "NRSE": TerminalConfiguration.NRSE,
    "Pseudodifferential": TerminalConfiguration.PSEUDO_DIFF,
}


def resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


def format_utc_offset(total_seconds: int) -> str:
    sign = "+" if total_seconds >= 0 else "-"
    absolute = abs(int(total_seconds))
    hours, remainder = divmod(absolute, 3600)
    minutes = remainder // 60
    return f"{sign}{hours:02d}:{minutes:02d}"


def local_timezone_choices() -> list[tuple[str, int]]:
    offset = datetime.now().astimezone().utcoffset()
    local_offset = int(offset.total_seconds()) if offset is not None else 0
    plus_three = local_offset + 3 * 3600
    return [
        (f"Local time (UTC{format_utc_offset(local_offset)})", local_offset),
        (f"Local time +3 h (UTC{format_utc_offset(plus_three)})", plus_three),
    ]


def default_channel_name(channel: int) -> str:
    return f"Channel {channel}"


def normalize_recording_name(value: str) -> tuple[str, bool]:
    """Return a Windows-safe stem and whether the user supplied it."""
    requested = value.strip()
    if requested.lower().endswith(".csv"):
        requested = requested[:-4].rstrip()
    if not requested:
        return "daq_data", False
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", requested).rstrip(" .")
    if not sanitized:
        raise ValueError("The recording file name does not contain any valid characters.")
    return sanitized, True


def validate_channel_name_map(values: dict[int, str]) -> dict[int, str]:
    result = {
        channel: str(values.get(channel, "")).strip() or default_channel_name(channel)
        for channel in range(16)
    }
    folded = [name.casefold() for name in result.values()]
    if len(set(folded)) != len(folded):
        raise ValueError("Every channel name must be unique.")
    reserved = {"datetime", "sample_index", "time_s", "data", "time (s)"}
    conflicts = [name for name in result.values() if name.casefold() in reserved]
    if conflicts:
        raise ValueError(
            "Channel names cannot use reserved CSV fields: " + ", ".join(conflicts)
        )
    return result


class CSVBlockWriter:
    """Bounded producer/consumer CSV writer using vectorized block output."""

    _STOP = object()

    def __init__(
        self,
        output_directory: Path,
        base_name: str,
        device_model: str,
        channels: list[int],
        voltage_range: float,
        terminal_mode: str,
        save_calibrated: bool,
        gains: list[float],
        offsets: list[float],
        timestamp_offset_seconds: int,
        timestamp_zone_label: str,
        channel_names: dict[int, str] | None = None,
        queue_blocks: int = 64,
    ):
        self.output_directory = Path(output_directory)
        self.base_name, self.custom_base_name = normalize_recording_name(base_name)
        self.device_model = device_model
        self.channels = list(channels)
        self.voltage_range = float(voltage_range)
        self.terminal_mode = terminal_mode
        self.save_calibrated = bool(save_calibrated)
        self.gains = list(gains)
        self.offsets = list(offsets)
        self.timestamp_offset_seconds = int(timestamp_offset_seconds)
        self.timestamp_zone_label = timestamp_zone_label
        provided_names = channel_names or {}
        self.channel_names = {
            channel: str(provided_names.get(channel, default_channel_name(channel)))
            for channel in self.channels
        }
        self.queue: queue.Queue[object] = queue.Queue(maxsize=max(4, queue_blocks))
        self.thread: threading.Thread | None = None
        self.handle = None
        self.files: list[Path] = []
        self.metadata_path: Path | None = None
        self.error: str | None = None
        self.total_samples = 0
        self.actual_rate = 0.0
        self.start_utc = ""
        self.actual_ranges: list[tuple[float, float]] = []
        self.file_index = 0
        self._timestamp_token = ""
        self._bytes_lock = threading.Lock()
        self._current_bytes = 0
        self._start_epoch_us = 0

    @property
    def current_bytes(self) -> int:
        with self._bytes_lock:
            return self._current_bytes

    @property
    def backlog_percent(self) -> int:
        return int(100 * self.queue.qsize() / self.queue.maxsize)

    def start_session(
        self,
        actual_rate: float,
        start_utc: datetime,
        actual_ranges: list[tuple[float, float]],
    ) -> None:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.actual_rate = float(actual_rate)
        self.start_utc = start_utc.astimezone(timezone.utc).isoformat(timespec="microseconds")
        self._start_epoch_us = int(round(start_utc.timestamp() * 1_000_000))
        self.actual_ranges = list(actual_ranges)
        self._timestamp_token = start_utc.astimezone().strftime("%Y%m%d_%H%M%S_%f")
        if self.custom_base_name:
            self.metadata_path = self.output_directory / f"{self.base_name}_metadata.json"
        else:
            self.metadata_path = self.output_directory / (
                f"{self.base_name}_{self._timestamp_token}_metadata.json"
            )
        if self.metadata_path.exists():
            raise FileExistsError(
                f"The session metadata file already exists: {self.metadata_path.name}. "
                "Choose another recording file name."
            )
        self._open_next_file()
        self.thread = threading.Thread(target=self._run, name="CSVBlockWriter", daemon=True)
        self.thread.start()

    def _metadata(self) -> dict:
        return {
            "application": APP_NAME,
            "version": VERSION,
            "device": self.device_model,
            "start_time_utc": self.start_utc,
            "sample_rate_s_per_channel": self.actual_rate,
            "channels": self.channels,
            "channel_names": {
                str(channel): self.channel_names[channel] for channel in self.channels
            },
            "requested_voltage_range_v": [-self.voltage_range, self.voltage_range],
            "actual_channel_ranges_v": self.actual_ranges,
            "terminal_configuration": self.terminal_mode,
            "timestamp_timezone": self.timestamp_zone_label,
            "timestamp_utc_offset": format_utc_offset(self.timestamp_offset_seconds),
            "saved_values": "calibrated" if self.save_calibrated else "raw_volts",
            "calibration_gain": {str(ch): self.gains[ch] for ch in self.channels},
            "calibration_offset": {str(ch): self.offsets[ch] for ch in self.channels},
            "total_samples_per_channel": self.total_samples,
            "segments": [path.name for path in self.files],
            "timestamp_reconstruction": "UTC = start_time_utc + sample_index / sample_rate_s_per_channel",
        }

    def _open_next_file(self) -> None:
        if self.handle is not None:
            self.handle.flush()
            self.handle.close()
        self.file_index += 1
        if self.custom_base_name:
            suffix = "" if self.file_index == 1 else f"_{self.file_index:03d}"
            path = self.output_directory / f"{self.base_name}{suffix}.csv"
        else:
            path = self.output_directory / (
                f"{self.base_name}_{self._timestamp_token}_{self.file_index:03d}.csv"
            )
        self.handle = path.open("x", newline="", encoding="utf-8")
        self.files.append(path)
        session_meta = self._metadata()
        self.handle.write("# " + json.dumps(session_meta, ensure_ascii=False, separators=(",", ":")) + "\n")
        headers = ["DateTime", "sample_index", "time_s"] + [
            self.channel_names[ch] for ch in self.channels
        ]
        csv.writer(self.handle, lineterminator="\n").writerow(headers)
        self.handle.flush()
        with self._bytes_lock:
            self._current_bytes = self.handle.tell()

    def submit(self, start_sample: int, raw_data: np.ndarray) -> bool:
        if self.error is not None or self.thread is None or not self.thread.is_alive():
            return False
        try:
            self.queue.put_nowait((int(start_sample), raw_data))
            return True
        except queue.Full:
            return False

    def _write_block(self, start_sample: int, raw_data: np.ndarray) -> None:
        data = raw_data
        if self.save_calibrated:
            data = apply_calibration(data, self.channels, self.gains, self.offsets)
        count = data.shape[1]
        sample_index = np.arange(start_sample, start_sample + count, dtype=np.int64)
        relative_time = sample_index.astype(np.float64) / self.actual_rate
        timestamp_us = (
            self._start_epoch_us
            + np.rint(relative_time * 1_000_000).astype(np.int64)
            + self.timestamp_offset_seconds * 1_000_000
        )
        date_values = np.datetime_as_string(timestamp_us.astype("datetime64[us]"), unit="us")
        date_values = np.char.add(date_values, format_utc_offset(self.timestamp_offset_seconds))
        matrix = np.empty((count, 3 + len(self.channels)), dtype=object)
        matrix[:, 0] = date_values
        matrix[:, 1] = sample_index
        matrix[:, 2] = relative_time
        matrix[:, 3:] = data.T
        formats = ["%s", "%d", "%.9f"] + ["%.9g"] * len(self.channels)
        np.savetxt(self.handle, matrix, delimiter=",", fmt=formats)
        self.total_samples = max(self.total_samples, start_sample + count)
        self.handle.flush()
        with self._bytes_lock:
            self._current_bytes = self.handle.tell()
        if self.current_bytes >= MAX_CSV_BYTES:
            self._open_next_file()

    def _run(self) -> None:
        try:
            while True:
                item = self.queue.get()
                try:
                    if item is self._STOP:
                        break
                    start_sample, raw_data = item
                    self._write_block(start_sample, raw_data)
                finally:
                    self.queue.task_done()
        except Exception:
            self.error = traceback.format_exc()
        finally:
            if self.handle is not None:
                try:
                    self.handle.flush()
                    self.handle.close()
                finally:
                    self.handle = None

    def close(self, timeout: float = 15.0) -> list[Path]:
        if self.thread is not None and self.thread.is_alive():
            while True:
                try:
                    self.queue.put(self._STOP, timeout=0.25)
                    break
                except queue.Full:
                    if not self.thread.is_alive():
                        break
            self.thread.join(timeout=timeout)
            if self.thread.is_alive() and self.error is None:
                self.error = "The CSV writer did not finish within the shutdown timeout."
        if self.metadata_path is not None:
            try:
                self.metadata_path.write_text(
                    json.dumps(self._metadata(), indent=2, ensure_ascii=False), encoding="utf-8"
                )
            except Exception:
                detail = "Could not write session metadata:\n" + traceback.format_exc()
                self.error = f"{self.error}\n{detail}" if self.error else detail
        result = list(self.files)
        if self.metadata_path is not None and self.metadata_path.exists():
            result.append(self.metadata_path)
        return result


class DAQReaderThread(QThread):
    data_ready = pyqtSignal(int, object)
    configured = pyqtSignal(float, int, object, str)
    buffer_status = pyqtSignal(int, int, int)
    error_occurred = pyqtSignal(str)

    def __init__(self, config: AcquisitionConfig, writer: CSVBlockWriter, parent=None):
        super().__init__(parent)
        self.config = config
        self.writer = writer
        self._stop_event = threading.Event()
        self.task = None

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        task = None
        try:
            task = nidaqmx.Task(new_task_name="NIDF_USB6451_AI")
            self.task = task
            terminal = TERMINAL_CONFIGS[self.config.terminal_mode]
            for channel in self.config.channels:
                task.ai_channels.add_ai_voltage_chan(
                    f"{self.config.device_name}/ai{channel}",
                    terminal_config=terminal,
                    min_val=-self.config.voltage_range,
                    max_val=self.config.voltage_range,
                )

            samples_per_read = max(
                1, min(20_000, int(round(self.config.requested_rate * 0.02)))
            )
            pc_buffer_size = max(
                samples_per_read * 20,
                min(2_000_000, int(round(self.config.requested_rate * 1.5))),
            )
            task.timing.cfg_samp_clk_timing(
                rate=self.config.requested_rate,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=pc_buffer_size,
            )
            task.in_stream.input_buf_size = pc_buffer_size
            task.control(TaskMode.TASK_COMMIT)

            actual_rate = float(task.timing.samp_clk_rate)
            actual_ranges = [
                (float(channel.ai_min), float(channel.ai_max)) for channel in task.ai_channels
            ]
            actual_buffer_size = int(task.in_stream.input_buf_size)
            reader = AnalogMultiChannelReader(task.in_stream)
            read_buffer = np.empty((len(self.config.channels), samples_per_read), dtype=np.float64)

            start_utc = datetime.now(timezone.utc)
            self.writer.start_session(actual_rate, start_utc, actual_ranges)
            task.start()
            self.configured.emit(
                actual_rate, actual_buffer_size, actual_ranges, start_utc.isoformat(timespec="microseconds")
            )

            total_samples = 0
            expected_seconds = samples_per_read / actual_rate
            timeout = min(2.0, max(0.25, expected_seconds + 0.5))
            while not self._stop_event.is_set():
                try:
                    samples_read = reader.read_many_sample(
                        read_buffer,
                        number_of_samples_per_channel=samples_per_read,
                        timeout=timeout,
                    )
                except nidaqmx.errors.DaqError as exc:
                    if self._stop_event.is_set():
                        break
                    if exc.error_code == -200284:  # read timeout; no data integrity loss
                        continue
                    if exc.error_code == -200279:
                        raise RuntimeError(
                            "NI-DAQmx error -200279: unread samples were overwritten. "
                            "Acquisition was stopped to avoid silently saving a discontinuous signal."
                        ) from exc
                    raise

                if samples_read <= 0:
                    continue
                block = read_buffer[:, :samples_read].copy()
                if not self.writer.submit(total_samples, block):
                    detail = self.writer.error or "the bounded storage queue is full"
                    raise RuntimeError(
                        "Storage cannot keep up with acquisition (" + detail + "). "
                        "Acquisition was stopped before data could be silently discarded."
                    )
                self.data_ready.emit(total_samples, block)
                total_samples += samples_read

                available = int(task.in_stream.avail_samp_per_chan)
                usage = min(100, int(100 * available / max(1, actual_buffer_size)))
                self.buffer_status.emit(usage, available, self.writer.backlog_percent)

        except Exception:
            self.error_occurred.emit(traceback.format_exc())
        finally:
            self._stop_event.set()
            if task is not None:
                try:
                    task.stop()
                except Exception:
                    pass
                try:
                    task.close()
                except Exception:
                    pass
            self.task = None


class ReplayReaderThread(QThread):
    """Stream an existing CSV into the same live-analysis pipeline."""

    metadata_ready = pyqtSignal(object, float, int, object)
    data_ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, float)
    error_occurred = pyqtSignal(str)

    def __init__(
        self, path: Path, speed: float, start_fraction: float = 0.0, parent=None
    ):
        super().__init__(parent)
        self.path = Path(path)
        self.speed = max(0.05, float(speed))
        self.start_fraction = min(1.0, max(0.0, float(start_fraction)))
        self.completed = False
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    def _wait_while_paused(self) -> bool:
        while self._pause_event.is_set() and not self._stop_event.is_set():
            self.msleep(50)
        return self._stop_event.is_set()

    def _sleep_playback_time(self, seconds: float) -> None:
        remaining = max(0.0, seconds)
        previous = time.monotonic()
        while remaining > 0 and not self._stop_event.is_set():
            if self._wait_while_paused():
                return
            now = time.monotonic()
            remaining -= max(0.0, now - previous)
            previous = now
            if remaining > 0:
                self.msleep(max(1, min(20, int(remaining * 1000))))

    def _read_header(self, handle) -> tuple[dict, list[str], int]:
        metadata: dict = {}
        header_lines = 0
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("The selected CSV does not contain a header.")
            header_lines += 1
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                try:
                    parsed = json.loads(stripped[1:].strip())
                    if isinstance(parsed, dict):
                        metadata.update(parsed)
                except json.JSONDecodeError:
                    pass
                continue
            parsed_header = next(csv.reader([stripped]))
            return metadata, [part.strip() for part in parsed_header], header_lines

    def _count_rows(self, header_lines: int) -> int:
        newline_count = 0
        with self.path.open("rb") as binary:
            while chunk := binary.read(4 * 1024 * 1024):
                newline_count += chunk.count(b"\n")
        return max(0, newline_count - header_lines)

    @staticmethod
    def _read_numeric_block(handle, use_columns: list[int], max_rows: int) -> np.ndarray:
        """Read sequentially without the iterator protocol that disables tell()."""
        lines: list[str] = []
        for _ in range(max_rows):
            line = handle.readline()
            if not line:
                break
            lines.append(line)
        if not lines:
            return np.empty((0, len(use_columns)), dtype=np.float64)
        return np.loadtxt(
            lines,
            delimiter=",",
            usecols=use_columns,
            ndmin=2,
        )

    def run(self) -> None:
        try:
            with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
                metadata, headers, header_lines = self._read_header(handle)
                sample_column = headers.index("sample_index") if "sample_index" in headers else None
                if "time_s" in headers:
                    time_column = headers.index("time_s")
                elif "Time (s)" in headers:
                    time_column = headers.index("Time (s)")
                else:
                    raise ValueError("CSV must contain a time_s or Time (s) column.")

                channel_columns: list[int] = []
                channels: list[int] = []
                metadata_channels = metadata.get("channels", [])
                metadata_names = metadata.get("channel_names", {})
                if isinstance(metadata_channels, list) and isinstance(metadata_names, dict):
                    expected = [
                        str(metadata_names.get(str(channel), ""))
                        for channel in metadata_channels
                    ]
                    if expected and all(name and name in headers for name in expected):
                        channels = [int(channel) for channel in metadata_channels]
                        channel_columns = [headers.index(name) for name in expected]
                if not channel_columns:
                    for index, name in enumerate(headers):
                        match = re.fullmatch(r"Channel[_ ](\d+)", name, flags=re.IGNORECASE)
                        if match:
                            channel_columns.append(index)
                            channels.append(int(match.group(1)))
                if not channel_columns:
                    excluded = {
                        index
                        for index, name in enumerate(headers)
                        if name in {"DateTime", "Data", "sample_index", "time_s", "Time (s)"}
                    }
                    channel_columns = [
                        index for index in range(len(headers)) if index not in excluded
                    ]
                    if isinstance(metadata_channels, list) and len(metadata_channels) == len(
                        channel_columns
                    ):
                        channels = [int(channel) for channel in metadata_channels]
                    else:
                        channels = list(range(len(channel_columns)))
                if not channel_columns:
                    raise ValueError("No signal columns were found in the selected CSV.")

                use_columns = (
                    ([sample_column] if sample_column is not None else [])
                    + [time_column]
                    + channel_columns
                )
                total_rows = self._count_rows(header_lines)
                first = self._read_numeric_block(handle, use_columns, 4096)
                if first.size == 0:
                    raise ValueError("The selected CSV contains no numeric samples.")

                sample_offset = 1 if sample_column is not None else 0
                first_times = first[:, sample_offset]
                rate = float(metadata.get("sample_rate_s_per_channel", 0) or 0)
                if rate <= 0 and first_times.size > 1:
                    differences = np.diff(first_times)
                    positive = differences[differences > 0]
                    if positive.size:
                        rate = float(1.0 / np.median(positive))
                if not np.isfinite(rate) or rate <= 0:
                    raise ValueError("Could not determine the sampling rate from this CSV.")

                metadata = dict(metadata)
                metadata["source_file"] = str(self.path)
                metadata["replay_mode"] = "Simulated real-time"
                requested_range = metadata.get("requested_voltage_range_v", [-10.0, 10.0])
                if isinstance(requested_range, (list, tuple)) and requested_range:
                    requested_range = requested_range[-1]
                metadata["voltage_range"] = abs(float(requested_range))
                stored_names = metadata.get("channel_names", {})
                if not isinstance(stored_names, dict):
                    stored_names = {}
                metadata["channel_names"] = {
                    str(channel): str(
                        stored_names.get(str(channel), headers[column])
                    )
                    for channel, column in zip(channels, channel_columns)
                }
                self.metadata_ready.emit(channels, rate, total_rows, metadata)

                block_rows = max(1, min(20_000, int(rate * 0.05)))
                start_row = min(
                    max(0, total_rows - 1),
                    int(round(self.start_fraction * max(0, total_rows - 1))),
                )
                rows_emitted = start_row
                if start_row < first.shape[0]:
                    first_block = first[start_row:]
                else:
                    for _ in range(start_row - first.shape[0]):
                        if not handle.readline():
                            break
                    first_block = None
                self.progress.emit(
                    int(round(REPLAY_SLIDER_STEPS * rows_emitted / max(1, total_rows))),
                    rows_emitted / rate,
                )
                while not self._stop_event.is_set():
                    if self._wait_while_paused():
                        break
                    if first_block is not None:
                        block = first_block
                        first_block = None
                    else:
                        block = self._read_numeric_block(handle, use_columns, block_rows)
                    if block.size == 0:
                        break
                    if sample_column is not None:
                        sample_indices = np.rint(block[:, 0]).astype(np.int64)
                        data_start = 2
                    else:
                        time_values = block[:, 0]
                        sample_indices = np.rint(time_values * rate).astype(np.int64)
                        data_start = 1
                    values = np.asarray(block[:, data_start:], dtype=np.float64).T
                    start_sample = int(sample_indices[0])
                    self.data_ready.emit(start_sample, values)
                    rows_emitted += values.shape[1]
                    position = min(
                        REPLAY_SLIDER_STEPS,
                        int(round(REPLAY_SLIDER_STEPS * rows_emitted / max(1, total_rows))),
                    )
                    elapsed_data = (sample_indices[-1] - sample_indices[0] + 1) / rate
                    signal_time = (sample_indices[-1] + 1) / rate
                    self.progress.emit(position, signal_time)

                    self._sleep_playback_time(elapsed_data / self.speed)
                self.completed = not self._stop_event.is_set()
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class NIUSB6451Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{VERSION}")
        self.setMinimumSize(1280, 800)
        self.logo_path = resource_path("img/logo.png")
        if self.logo_path.exists():
            self.setWindowIcon(QIcon(str(self.logo_path)))

        self.daq_thread: DAQReaderThread | None = None
        self.replay_thread: ReplayReaderThread | None = None
        self.writer: CSVBlockWriter | None = None
        self.ring: BlockRingBuffer | None = None
        self.active_channels: list[int] = []
        self.active_channel_names: dict[int, str] = {}
        self.channel_name_config: dict[int, str] = {}
        self.channel_name_config_path: Path | None = None
        self.actual_rate = 50_000.0
        self.voltage_range = 10.0
        self.total_samples = 0
        self.last_session_files: list[Path] = []
        self.last_error = ""
        self.stopping = False
        self.replay_file: Path | None = None
        self.replay_paused = False
        self.replay_seek_pending = False
        self.replay_total_rows = 0
        self.replay_duration_seconds = 0.0
        self.calibration_enabled = False
        self.calibration_gain = [1.0] * 16
        self.calibration_offset = [0.0] * 16
        self.fft_power_history: list[np.ndarray] = []
        self.fft_signature = None
        self.last_stats_sample = -1
        self.last_stft_sample = -1

        pg.setConfigOptions(antialias=False, imageAxisOrder="row-major")
        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")

        self.plot_timer = QTimer(self)
        self.plot_timer.setInterval(50)
        self.plot_timer.timeout.connect(self.update_live_views)
        self.stft_timer = QTimer(self)
        self.stft_timer.setInterval(250)
        self.stft_timer.timeout.connect(self.update_spectrogram)

        self.setup_ui()
        self.update_device_profile()
        self.refresh_devices()

    def setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(430)
        left_scroll.setMaximumWidth(500)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_scroll.setWidget(left)

        if self.logo_path.exists():
            logo = QLabel()
            pixmap = QPixmap(str(self.logo_path))
            logo.setPixmap(
                pixmap.scaled(310, 125, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
            left_layout.addWidget(logo)

        title = QLabel("Real-time Data Acquisition")
        title.setFont(QFont("Arial", 15, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(title)

        info_group = QGroupBox("Acquisition status")
        info = QGridLayout(info_group)
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color:#14833b;font-weight:bold")
        self.samples_label = QLabel("Samples/channel: 0")
        self.time_label = QLabel("Time: 0.000 s")
        self.rate_label = QLabel("Actual rate: --")
        self.range_status_label = QLabel("Actual range: --")
        self.daq_buffer_label = QLabel("DAQ buffer: 0%")
        self.writer_buffer_label = QLabel("Disk queue: 0%")
        self.storage_label = QLabel("Storage: 0 MB")
        self.saturation_label = QLabel("Saturation: none")
        for row, widget in enumerate(
            [
                self.status_label,
                self.samples_label,
                self.time_label,
                self.rate_label,
                self.range_status_label,
                self.daq_buffer_label,
                self.writer_buffer_label,
                self.storage_label,
                self.saturation_label,
            ]
        ):
            info.addWidget(widget, row, 0)
        left_layout.addWidget(info_group)

        setup_group = QGroupBox("NI DAQ setup")
        setup_form = QFormLayout(setup_group)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["NI USB-6451", "NI USB-6003"])
        self.model_combo.currentTextChanged.connect(self.update_device_profile)
        setup_form.addRow("DAQ model:", self.model_combo)
        device_row = QWidget()
        device_layout = QHBoxLayout(device_row)
        device_layout.setContentsMargins(0, 0, 0, 0)
        self.device_combo = QComboBox()
        self.device_combo.setEditable(True)
        self.device_combo.currentIndexChanged.connect(self.auto_select_model_from_device)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_devices)
        device_layout.addWidget(self.device_combo, 1)
        device_layout.addWidget(self.refresh_btn)
        setup_form.addRow("NI-DAQmx device:", device_row)

        self.rate_spin = QDoubleSpinBox()
        self.rate_spin.setRange(1, 1_000_000)
        self.rate_spin.setDecimals(0)
        self.rate_spin.setSingleStep(10_000)
        self.rate_spin.setValue(50_000)
        self.rate_spin.setSuffix(" S/s/ch")
        setup_form.addRow("Sampling rate:", self.rate_spin)

        self.range_combo = QComboBox()
        for value in (10.0, 5.0, 2.5, 0.2):
            self.range_combo.addItem(f"±{value:g} V", value)
        self.range_combo.setToolTip(
            "The four hardware ranges supported by USB-6451. Use ±10 V for signals "
            "above 5 V and verify the selected terminal configuration and grounding."
        )
        setup_form.addRow("Input range:", self.range_combo)

        self.terminal_combo = QComboBox()
        self.terminal_combo.setToolTip(
            "Default lets NI-DAQmx choose a supported mode. Differential is preferred "
            "for floating/noisy sources; RSE requires a correct AI GND reference."
        )
        setup_form.addRow("Terminal mode:", self.terminal_combo)

        self.window_spin = QDoubleSpinBox()
        self.window_spin.setRange(0.05, 30.0)
        self.window_spin.setDecimals(2)
        self.window_spin.setValue(2.0)
        self.window_spin.setSuffix(" s")
        setup_form.addRow("Signal window:", self.window_spin)
        left_layout.addWidget(setup_group)

        storage_group = QGroupBox("Storage")
        storage_form = QFormLayout(storage_group)
        output_row = QWidget()
        output_layout = QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        default_output = Path.home() / "Documents" / "NI_USB_6451_Data"
        self.output_edit = QLineEdit(str(default_output))
        self.output_btn = QPushButton("...")
        self.output_btn.clicked.connect(self.choose_output_directory)
        output_layout.addWidget(self.output_edit, 1)
        output_layout.addWidget(self.output_btn)
        self.base_name_edit = QLineEdit()
        self.base_name_edit.setPlaceholderText("daq_data")
        self.base_name_edit.setToolTip(
            "Optional exact CSV file name, without the extension. Leave blank to use "
            "the default timestamped daq_data name. Existing named files are never overwritten."
        )
        self.timezone_combo = QComboBox()
        for label, offset_seconds in local_timezone_choices():
            self.timezone_combo.addItem(label, offset_seconds)
        storage_form.addRow("Output folder:", output_row)
        storage_form.addRow("Recording file name:", self.base_name_edit)
        storage_form.addRow("Date/time zone:", self.timezone_combo)
        note = QLabel(
            "Data are saved automatically while acquisition is running. "
            "The copy button only duplicates an already saved session."
        )
        note.setWordWrap(True)
        storage_form.addRow(note)
        left_layout.addWidget(storage_group)

        channel_group = QGroupBox("Analog input channels")
        channel_grid = QGridLayout(channel_group)
        self.channel_checks: list[QCheckBox] = []
        for channel in range(16):
            checkbox = QCheckBox(f"ai{channel}")
            checkbox.setChecked(channel == 0)
            checkbox.toggled.connect(self.update_rate_limit)
            self.channel_checks.append(checkbox)
            channel_grid.addWidget(checkbox, channel // 4, channel % 4)
        self.channel_note = QLabel()
        self.channel_note.setWordWrap(True)
        channel_grid.addWidget(self.channel_note, 4, 0, 1, 4)
        left_layout.addWidget(channel_group)
        self.terminal_combo.currentTextChanged.connect(self.update_rate_limit)

        naming_group = QGroupBox("Channel name configuration")
        naming_layout = QVBoxLayout(naming_group)
        self.use_channel_names_check = QCheckBox("Use names from loaded configuration")
        self.use_channel_names_check.setEnabled(False)
        naming_layout.addWidget(self.use_channel_names_check)
        naming_buttons = QWidget()
        naming_buttons_layout = QHBoxLayout(naming_buttons)
        naming_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.edit_channel_names_btn = QPushButton("Create / Edit...")
        self.load_channel_names_btn = QPushButton("Load JSON...")
        self.edit_channel_names_btn.clicked.connect(self.edit_channel_name_configuration)
        self.load_channel_names_btn.clicked.connect(self.load_channel_name_configuration)
        naming_buttons_layout.addWidget(self.edit_channel_names_btn)
        naming_buttons_layout.addWidget(self.load_channel_names_btn)
        naming_layout.addWidget(naming_buttons)
        self.channel_names_status_label = QLabel("No channel-name configuration loaded")
        self.channel_names_status_label.setWordWrap(True)
        naming_layout.addWidget(self.channel_names_status_label)
        left_layout.addWidget(naming_group)

        graph_group = QGroupBox("Signal graph")
        graph_form = QFormLayout(graph_group)
        self.auto_y_check = QCheckBox("Automatic Y range")
        self.auto_y_check.setChecked(True)
        self.ymin_spin = QDoubleSpinBox()
        self.ymin_spin.setRange(-100_000, 100_000)
        self.ymin_spin.setValue(-10)
        self.ymax_spin = QDoubleSpinBox()
        self.ymax_spin.setRange(-100_000, 100_000)
        self.ymax_spin.setValue(10)
        self.auto_y_check.toggled.connect(self.toggle_y_controls)
        graph_form.addRow(self.auto_y_check)
        graph_form.addRow("Y minimum:", self.ymin_spin)
        graph_form.addRow("Y maximum:", self.ymax_spin)
        left_layout.addWidget(graph_group)

        controls = QGroupBox("Controls")
        controls_layout = QGridLayout(controls)
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.reset_btn = QPushButton("Reset display")
        self.export_btn = QPushButton("Copy saved session...")
        self.export_btn.setToolTip(
            "Acquisition files are already saved automatically. This creates an optional copy elsewhere."
        )
        self.stop_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_acquisition)
        self.stop_btn.clicked.connect(self.stop_acquisition)
        self.reset_btn.clicked.connect(self.reset_display)
        self.export_btn.clicked.connect(self.export_session)
        controls_layout.addWidget(self.start_btn, 0, 0)
        controls_layout.addWidget(self.stop_btn, 0, 1)
        controls_layout.addWidget(self.reset_btn, 1, 0)
        controls_layout.addWidget(self.export_btn, 1, 1)
        left_layout.addWidget(controls)

        replay_group = QGroupBox("Recorded data playback")
        replay_form = QFormLayout(replay_group)
        replay_file_row = QWidget()
        replay_file_layout = QHBoxLayout(replay_file_row)
        replay_file_layout.setContentsMargins(0, 0, 0, 0)
        self.replay_file_edit = QLineEdit()
        self.replay_file_edit.setReadOnly(True)
        self.replay_open_btn = QPushButton("Open CSV...")
        self.replay_open_btn.clicked.connect(self.choose_replay_file)
        replay_file_layout.addWidget(self.replay_file_edit, 1)
        replay_file_layout.addWidget(self.replay_open_btn)
        self.replay_speed_combo = QComboBox()
        for label, value in [("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0)]:
            self.replay_speed_combo.addItem(label, value)
        self.replay_speed_combo.setCurrentText("1x")
        replay_form.addRow("Recording:", replay_file_row)
        replay_form.addRow("Playback speed:", self.replay_speed_combo)
        replay_buttons = QWidget()
        replay_buttons_layout = QHBoxLayout(replay_buttons)
        replay_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.replay_start_btn = QPushButton("Play recording")
        self.replay_pause_btn = QPushButton("Pause")
        self.replay_stop_btn = QPushButton("Stop")
        self.replay_pause_btn.setEnabled(False)
        self.replay_stop_btn.setEnabled(False)
        self.replay_start_btn.clicked.connect(self.start_replay)
        self.replay_pause_btn.clicked.connect(self.toggle_replay_pause)
        self.replay_stop_btn.clicked.connect(self.stop_replay)
        replay_buttons_layout.addWidget(self.replay_start_btn)
        replay_buttons_layout.addWidget(self.replay_pause_btn)
        replay_buttons_layout.addWidget(self.replay_stop_btn)
        replay_form.addRow(replay_buttons)
        self.replay_progress = QSlider(Qt.Orientation.Horizontal)
        self.replay_progress.setRange(0, REPLAY_SLIDER_STEPS)
        self.replay_progress.setEnabled(False)
        self.replay_progress.setToolTip(
            "Drag and release to jump to a specific time in the recording."
        )
        self.replay_progress.sliderMoved.connect(self.preview_replay_position)
        self.replay_progress.sliderReleased.connect(self.seek_replay)
        self.replay_status_label = QLabel("No recording loaded")
        self.replay_status_label.setWordWrap(True)
        replay_form.addRow("Progress:", self.replay_progress)
        replay_form.addRow(self.replay_status_label)
        left_layout.addWidget(replay_group)
        left_layout.addStretch()

        self.tabs = QTabWidget()
        self.signal_tab = self.create_signal_tab()
        self.fft_tab = self.create_fft_tab()
        self.stft_tab = self.create_stft_tab()
        self.stats_tab = self.create_stats_tab()
        self.calibration_tab = self.create_calibration_tab()
        self.tabs.addTab(self.signal_tab, "Signal")
        self.tabs.addTab(self.fft_tab, "FFT")
        self.tabs.addTab(self.stft_tab, "Spectrogram (STFT)")
        self.tabs.addTab(self.stats_tab, "Statistics")
        self.tabs.addTab(self.calibration_tab, "Calibration")
        self.tabs.currentChanged.connect(self.refresh_selected_analysis)
        for combo in [
            self.fft_channel_combo,
            self.fft_size_combo,
            self.fft_window_combo,
            self.stft_channel_combo,
            self.stft_size_combo,
            self.stft_overlap_combo,
            self.stft_window_combo,
        ]:
            combo.currentTextChanged.connect(lambda _value: self.refresh_selected_analysis())
        for spin in [
            self.fft_avg_spin,
            self.fft_fmin_spin,
            self.fft_fmax_spin,
            self.stft_history_spin,
            self.stft_fmax_spin,
            self.stft_db_min,
            self.stft_db_max,
        ]:
            spin.valueChanged.connect(lambda _value: self.refresh_selected_analysis())
        self.fft_log_check.toggled.connect(lambda _value: self.refresh_selected_analysis())

        main_layout.addWidget(left_scroll)
        main_layout.addWidget(self.tabs, 1)
        self.toggle_y_controls()

    def create_signal_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.signal_graphics = pg.GraphicsLayoutWidget()
        layout.addWidget(self.signal_graphics)
        self.signal_plots = []
        self.signal_curves: dict[int, object] = {}
        for row in range(2):
            for col in range(2):
                plot = self.signal_graphics.addPlot(row=row, col=col)
                plot.showGrid(x=True, y=True, alpha=0.25)
                plot.setLabel("bottom", "Acquisition time", units="s")
                plot.setLabel("left", "Voltage / calibrated value")
                plot.setTitle(f"Channel group {row * 2 + col + 1}")
                self.signal_plots.append(plot)
        for plot in self.signal_plots[1:]:
            plot.setXLink(self.signal_plots[0])
        return tab

    def create_fft_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QGroupBox("Amplitude spectrum")
        form = QFormLayout(controls)
        self.fft_channel_combo = QComboBox()
        self.fft_size_combo = QComboBox()
        self.fft_size_combo.addItems(["256", "512", "1024", "2048", "4096", "8192", "16384"])
        self.fft_size_combo.setCurrentText("4096")
        self.fft_window_combo = QComboBox()
        self.fft_window_combo.addItems(["Hann", "Hamming", "Blackman", "None"])
        self.fft_avg_spin = QSpinBox()
        self.fft_avg_spin.setRange(1, 100)
        self.fft_avg_spin.setValue(4)
        self.fft_log_check = QCheckBox("Show dBV")
        self.fft_log_check.setChecked(True)
        self.fft_fmin_spin = QDoubleSpinBox()
        self.fft_fmin_spin.setRange(0, 500_000)
        self.fft_fmin_spin.setDecimals(1)
        self.fft_fmin_spin.setSuffix(" Hz")
        self.fft_fmax_spin = QDoubleSpinBox()
        self.fft_fmax_spin.setRange(0, 500_000)
        self.fft_fmax_spin.setDecimals(1)
        self.fft_fmax_spin.setSpecialValueText("Nyquist (full range)")
        self.fft_fmax_spin.setValue(0)
        self.fft_fmax_spin.setSuffix(" Hz")
        form.addRow("Channel:", self.fft_channel_combo)
        form.addRow("FFT size:", self.fft_size_combo)
        form.addRow("Window:", self.fft_window_combo)
        form.addRow("Power averages:", self.fft_avg_spin)
        form.addRow("X-axis minimum:", self.fft_fmin_spin)
        form.addRow("X-axis maximum:", self.fft_fmax_spin)
        form.addRow(self.fft_log_check)
        layout.addWidget(controls)
        self.fft_plot = pg.PlotWidget()
        self.fft_plot.showGrid(x=True, y=True, alpha=0.25)
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setLabel("left", "Amplitude", units="dBV")
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen("#d33", width=1.5))
        layout.addWidget(self.fft_plot, 1)
        return tab

    def create_stft_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QGroupBox("Real-time STFT parameters")
        grid = QGridLayout(controls)
        self.stft_channel_combo = QComboBox()
        self.stft_size_combo = QComboBox()
        self.stft_size_combo.addItems(["256", "512", "1024", "2048", "4096", "8192"])
        self.stft_size_combo.setCurrentText("2048")
        self.stft_overlap_combo = QComboBox()
        self.stft_overlap_combo.addItems(["0", "25", "50", "75", "90"])
        self.stft_overlap_combo.setCurrentText("75")
        self.stft_window_combo = QComboBox()
        self.stft_window_combo.addItems(["Hann", "Hamming", "Blackman"])
        self.stft_history_spin = QDoubleSpinBox()
        self.stft_history_spin.setRange(0.1, 30.0)
        self.stft_history_spin.setValue(3.0)
        self.stft_history_spin.setSuffix(" s")
        self.stft_fmax_spin = QDoubleSpinBox()
        self.stft_fmax_spin.setRange(0, 500_000)
        self.stft_fmax_spin.setValue(25_000)
        self.stft_fmax_spin.setSuffix(" Hz (0 = Nyquist)")
        self.stft_db_min = QDoubleSpinBox()
        self.stft_db_min.setRange(-300, 100)
        self.stft_db_min.setValue(-120)
        self.stft_db_max = QDoubleSpinBox()
        self.stft_db_max.setRange(-300, 100)
        self.stft_db_max.setValue(0)
        widgets = [
            ("Channel", self.stft_channel_combo),
            ("Segment size", self.stft_size_combo),
            ("Overlap (%)", self.stft_overlap_combo),
            ("Window", self.stft_window_combo),
            ("History", self.stft_history_spin),
            ("Maximum frequency", self.stft_fmax_spin),
            ("Minimum color level (dBV)", self.stft_db_min),
            ("Maximum color level (dBV)", self.stft_db_max),
        ]
        for index, (label, widget) in enumerate(widgets):
            row, pair = divmod(index, 2)
            grid.addWidget(QLabel(label + ":"), row, pair * 2)
            grid.addWidget(widget, row, pair * 2 + 1)
        self.stft_info_label = QLabel("Waiting for data")
        grid.addWidget(self.stft_info_label, 4, 0, 1, 4)
        layout.addWidget(controls)

        self.stft_plot = pg.PlotWidget()
        self.stft_plot.setLabel("bottom", "Acquisition time", units="s")
        self.stft_plot.setLabel("left", "Frequency", units="Hz")
        self.stft_plot.showGrid(x=True, y=True, alpha=0.15)
        self.stft_image = pg.ImageItem()
        color_map = pg.colormap.get("viridis")
        self.stft_image.setLookupTable(color_map.getLookupTable(0.0, 1.0, 256))
        self.stft_plot.addItem(self.stft_image)
        layout.addWidget(self.stft_plot, 1)
        return tab

    def create_stats_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        explanation = QLabel(
            "Statistics use the displayed signal. Saturation is always detected on raw volts before calibration."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(6)
        self.stats_table.setHorizontalHeaderLabels(
            ["Channel / sensor", "Minimum", "Maximum", "Mean", "RMS", "Raw saturation"]
        )
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.stats_table.verticalHeader().setVisible(False)
        layout.addWidget(self.stats_table)
        return tab

    def create_calibration_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(
            "Calibrated = raw volts × gain + offset. Raw data stays unchanged in memory. "
            "The save option is captured when acquisition starts."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.calibration_table = QTableWidget(16, 3)
        self.calibration_table.setHorizontalHeaderLabels(["Channel", "Offset", "Gain"])
        self.calibration_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for channel in range(16):
            ch_item = QTableWidgetItem(str(channel))
            ch_item.setFlags(ch_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.calibration_table.setItem(channel, 0, ch_item)
            self.calibration_table.setItem(channel, 1, QTableWidgetItem("0.0"))
            self.calibration_table.setItem(channel, 2, QTableWidgetItem("1.0"))
        layout.addWidget(self.calibration_table)
        self.enable_calibration_check = QCheckBox("Enable calibration for display and analysis")
        self.save_calibrated_check = QCheckBox("Save calibrated values instead of raw volts")
        apply_button = QPushButton("Validate and apply calibration")
        apply_button.clicked.connect(self.apply_calibration_table)
        self.enable_calibration_check.toggled.connect(self.set_calibration_enabled)
        layout.addWidget(self.enable_calibration_check)
        layout.addWidget(self.save_calibrated_check)
        layout.addWidget(apply_button)
        return tab

    def refresh_devices(self) -> None:
        current = self.device_combo.currentText().strip() or "Dev1"
        self.device_combo.clear()
        try:
            devices = list(nidaqmx.system.System.local().devices)
            for device in devices:
                self.device_combo.addItem(device.name)
                index = self.device_combo.count() - 1
                self.device_combo.setItemData(index, device.product_type, Qt.ItemDataRole.ToolTipRole)
                self.device_combo.setItemData(index, device.product_type, Qt.ItemDataRole.UserRole)
            if current in [self.device_combo.itemText(i) for i in range(self.device_combo.count())]:
                self.device_combo.setCurrentText(current)
            elif self.device_combo.count() == 0:
                self.device_combo.addItem(current)
            self.status_label.setText(f"Ready - {self.device_combo.count()} NI device(s) found")
        except Exception as exc:
            self.device_combo.addItem(current)
            self.status_label.setText("Ready - NI device discovery unavailable")
            self.status_label.setToolTip(str(exc))

    def auto_select_model_from_device(self) -> None:
        product_type = str(self.device_combo.currentData(Qt.ItemDataRole.UserRole) or "")
        if "6003" in product_type:
            self.model_combo.setCurrentText("NI USB-6003")
        elif "6451" in product_type:
            self.model_combo.setCurrentText("NI USB-6451")

    def update_device_profile(self) -> None:
        if not hasattr(self, "range_combo"):
            return
        profile = get_device_profile(self.model_combo.currentText())
        previous_range = self.range_combo.currentData()
        self.range_combo.clear()
        for value in profile.input_ranges:
            self.range_combo.addItem(f"±{value:g} V", value)
        if previous_range in profile.input_ranges:
            self.range_combo.setCurrentIndex(profile.input_ranges.index(previous_range))

        previous_terminal = self.terminal_combo.currentText()
        self.terminal_combo.clear()
        self.terminal_combo.addItems(profile.terminal_modes)
        if previous_terminal in profile.terminal_modes:
            self.terminal_combo.setCurrentText(previous_terminal)

        for channel, checkbox in enumerate(self.channel_checks):
            available = channel < profile.single_ended_channels
            checkbox.setEnabled(available)
            if not available:
                checkbox.setChecked(False)
        if not any(checkbox.isChecked() for checkbox in self.channel_checks):
            self.channel_checks[0].setChecked(True)
        if profile.aggregate_rate:
            self.channel_note.setText(
                "USB-6003: 8 single-ended or 4 differential inputs; its 100 kS/s maximum "
                "is shared by all active channels."
            )
        else:
            self.channel_note.setText(
                "USB-6451: channels are independent; more than 8 single-ended inputs use "
                "the device multiplexed mode."
            )
        self.update_rate_limit()

    def update_rate_limit(self) -> None:
        if not hasattr(self, "rate_spin") or not hasattr(self, "model_combo"):
            return
        profile = get_device_profile(self.model_combo.currentText())
        differential = self.terminal_combo.currentText() == "Differential"
        channel_limit = profile.differential_channels if differential else profile.single_ended_channels
        for channel, checkbox in enumerate(self.channel_checks):
            available = channel < channel_limit
            checkbox.setEnabled(available and self.model_combo.isEnabled())
            if not available:
                checkbox.setChecked(False)
        active_count = max(1, sum(checkbox.isChecked() for checkbox in self.channel_checks))
        maximum = maximum_rate_per_channel(profile, active_count)
        self.rate_spin.setMaximum(maximum)
        self.rate_spin.setToolTip(
            f"Maximum for the current {profile.name} configuration: {maximum:,.3f} S/s/ch"
        )

    def choose_output_directory(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Select acquisition output folder", self.output_edit.text()
        )
        if selected:
            self.output_edit.setText(selected)

    def apply_channel_name_configuration(
        self, values: dict[int, str], source_path: Path | None
    ) -> None:
        self.channel_name_config = validate_channel_name_map(values)
        self.channel_name_config_path = source_path
        self.use_channel_names_check.setEnabled(True)
        self.use_channel_names_check.setChecked(True)
        if source_path is None:
            self.channel_names_status_label.setText(
                "Unsaved channel-name configuration is loaded"
            )
            self.channel_names_status_label.setToolTip("")
        else:
            self.channel_names_status_label.setText(f"Loaded: {source_path.name}")
            self.channel_names_status_label.setToolTip(str(source_path))

    def edit_channel_name_configuration(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Channel name configuration")
        dialog.setMinimumWidth(460)
        layout = QVBoxLayout(dialog)
        note = QLabel(
            "Assign a unique sensor name to each physical analog input. Empty fields "
            "return to the default Channel N name."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        edits: dict[int, QLineEdit] = {}
        for channel in range(16):
            edit = QLineEdit(
                self.channel_name_config.get(channel, default_channel_name(channel))
            )
            edit.setPlaceholderText(default_channel_name(channel))
            edits[channel] = edit
            form.addRow(f"ai{channel}:", edit)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        save_button = QPushButton("Save JSON...")
        apply_button = QPushButton("Apply without saving")
        cancel_button = QPushButton("Cancel")
        buttons.addWidget(save_button)
        buttons.addWidget(apply_button)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

        def collect_values() -> dict[int, str] | None:
            try:
                return validate_channel_name_map(
                    {channel: edit.text() for channel, edit in edits.items()}
                )
            except ValueError as exc:
                QMessageBox.critical(dialog, "Invalid channel names", str(exc))
                return None

        def apply_unsaved() -> None:
            values = collect_values()
            if values is not None:
                self.apply_channel_name_configuration(values, None)
                dialog.accept()

        def save_json() -> None:
            values = collect_values()
            if values is None:
                return
            start_folder = (
                str(self.channel_name_config_path.parent)
                if self.channel_name_config_path is not None
                else self.output_edit.text()
            )
            path, _ = QFileDialog.getSaveFileName(
                dialog,
                "Save channel name configuration",
                str(Path(start_folder) / "channel_names.json"),
                "JSON configuration (*.json)",
            )
            if not path:
                return
            target = Path(path)
            if target.suffix.lower() != ".json":
                target = target.with_suffix(".json")
            payload = {
                "application": APP_NAME,
                "format": "channel_name_configuration",
                "version": 1,
                "channels": {str(channel): name for channel, name in values.items()},
            }
            try:
                target.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            except Exception as exc:
                QMessageBox.critical(dialog, "Could not save configuration", str(exc))
                return
            self.apply_channel_name_configuration(values, target)
            dialog.accept()

        save_button.clicked.connect(save_json)
        apply_button.clicked.connect(apply_unsaved)
        cancel_button.clicked.connect(dialog.reject)
        dialog.exec()

    def load_channel_name_configuration(self) -> None:
        start_folder = (
            str(self.channel_name_config_path.parent)
            if self.channel_name_config_path is not None
            else self.output_edit.text()
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load channel name configuration",
            start_folder,
            "JSON configuration (*.json);;All files (*)",
        )
        if not path:
            return
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
            raw_channels = payload.get("channels") if isinstance(payload, dict) else None
            if not isinstance(raw_channels, dict):
                raise ValueError("JSON must contain a channels object.")
            values = {
                channel: str(raw_channels.get(str(channel), default_channel_name(channel)))
                for channel in range(16)
            }
            self.apply_channel_name_configuration(values, source)
        except Exception as exc:
            QMessageBox.critical(self, "Could not load channel names", str(exc))

    def choose_replay_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open recorded DAQ data",
            self.output_edit.text(),
            "CSV recordings (*.csv);;All files (*)",
        )
        if path:
            self.replay_file = Path(path)
            self.replay_file_edit.setText(path)
            self.replay_progress.setValue(0)
            self.replay_progress.setEnabled(True)
            self.replay_total_rows = 0
            self.replay_duration_seconds = 0.0
            self.replay_status_label.setText("Ready to play")

    def start_replay(self) -> None:
        if self.daq_thread is not None and self.daq_thread.isRunning():
            QMessageBox.warning(self, "Playback", "Stop acquisition before opening a recording.")
            return
        if self.replay_thread is not None and self.replay_thread.isRunning():
            return
        if self.replay_file is None or not self.replay_file.exists():
            QMessageBox.warning(self, "Playback", "Select a recorded CSV first.")
            return

        self.reset_display()
        self.last_error = ""
        self.replay_paused = False
        speed = float(self.replay_speed_combo.currentData())
        start_fraction = self.replay_progress.value() / REPLAY_SLIDER_STEPS
        self.replay_seek_pending = False
        self.replay_thread = ReplayReaderThread(
            self.replay_file, speed, start_fraction, self
        )
        self.replay_thread.metadata_ready.connect(self.replay_metadata_ready)
        self.replay_thread.data_ready.connect(self.receive_data)
        self.replay_thread.progress.connect(self.update_replay_progress)
        self.replay_thread.error_occurred.connect(self.handle_replay_error)
        self.replay_thread.finished.connect(self.replay_finished)
        self.set_setup_enabled(False)
        self.stop_btn.setEnabled(False)
        self.replay_pause_btn.setEnabled(True)
        self.replay_stop_btn.setEnabled(True)
        self.replay_status_label.setText("Reading recording header...")
        self.status_label.setText("Recorded data playback")
        self.status_label.setStyleSheet("color:#5b3f9b;font-weight:bold")
        self.replay_thread.start()
        self.plot_timer.start()
        self.stft_timer.start()

    @pyqtSlot(object, float, int, object)
    def replay_metadata_ready(
        self, channels: object, rate: float, total_rows: int, metadata: object
    ) -> None:
        self.active_channels = list(channels)
        self.actual_rate = float(rate)
        self.replay_total_rows = int(total_rows)
        self.replay_duration_seconds = total_rows / self.actual_rate
        details = dict(metadata)
        stored_names = details.get("channel_names", {})
        if not isinstance(stored_names, dict):
            stored_names = {}
        self.active_channel_names = {
            channel: str(stored_names.get(str(channel), default_channel_name(channel)))
            for channel in self.active_channels
        }
        self.voltage_range = float(details.get("voltage_range", 10.0))
        self.ring = None
        self.configure_ring_limit(self.actual_rate)
        self.rebuild_channel_views()
        nyquist = self.actual_rate / 2
        self.fft_fmin_spin.setMaximum(nyquist)
        self.fft_fmax_spin.setMaximum(nyquist)
        self.stft_fmax_spin.setMaximum(nyquist)
        self.rate_label.setText(f"Recorded rate: {self.actual_rate:,.3f} S/s/ch")
        self.range_status_label.setText(f"Recorded range: ±{self.voltage_range:g} V")
        self.replay_status_label.setText(
            f"{len(self.active_channels)} channel(s), {total_rows:,} rows, "
            f"{self.replay_duration_seconds:.3f} s; drag the progress bar to seek"
        )

    @pyqtSlot(int, float)
    def update_replay_progress(self, position: int, elapsed_seconds: float) -> None:
        if not self.replay_progress.isSliderDown():
            self.replay_progress.setValue(position)
        percent = 100.0 * position / REPLAY_SLIDER_STEPS
        self.replay_status_label.setText(
            f"{percent:.2f}% - signal time {elapsed_seconds:.3f} s"
        )

    @pyqtSlot(int)
    def preview_replay_position(self, position: int) -> None:
        percent = 100.0 * position / REPLAY_SLIDER_STEPS
        if self.replay_duration_seconds > 0:
            selected_time = self.replay_duration_seconds * position / REPLAY_SLIDER_STEPS
            self.replay_status_label.setText(
                f"Selected time: {selected_time:.3f} s ({percent:.2f}%); release to seek"
            )
        else:
            self.replay_status_label.setText(f"Selected position: {percent:.2f}%")

    @pyqtSlot()
    def seek_replay(self) -> None:
        if self.replay_file is None or not self.replay_file.exists():
            return
        self.replay_status_label.setText("Seeking to the selected time...")
        if self.replay_thread is not None and self.replay_thread.isRunning():
            self.replay_seek_pending = True
            self.replay_thread.request_stop()
        else:
            QTimer.singleShot(0, self.start_replay)

    def toggle_replay_pause(self) -> None:
        if self.replay_thread is None or not self.replay_thread.isRunning():
            return
        self.replay_paused = not self.replay_paused
        self.replay_thread.set_paused(self.replay_paused)
        self.replay_pause_btn.setText("Resume" if self.replay_paused else "Pause")
        self.replay_status_label.setText("Playback paused" if self.replay_paused else "Playback resumed")

    def stop_replay(self) -> None:
        if self.replay_thread is not None and self.replay_thread.isRunning():
            self.replay_thread.request_stop()
            self.replay_stop_btn.setEnabled(False)

    @pyqtSlot(str)
    def handle_replay_error(self, details: str) -> None:
        self.last_error = details
        if self.replay_thread is not None:
            self.replay_thread.request_stop()

    @pyqtSlot()
    def replay_finished(self) -> None:
        completed = bool(self.replay_thread and self.replay_thread.completed)
        restart_after_seek = self.replay_seek_pending and not self.last_error
        self.plot_timer.stop()
        self.stft_timer.stop()
        self.update_live_views()
        self.refresh_selected_analysis()
        self.set_setup_enabled(True)
        self.stop_btn.setEnabled(False)
        self.replay_pause_btn.setEnabled(False)
        self.replay_pause_btn.setText("Pause")
        self.replay_stop_btn.setEnabled(False)
        if self.last_error:
            self.status_label.setText("Playback error")
            self.status_label.setStyleSheet("color:#b00020;font-weight:bold")
            QMessageBox.critical(self, "Could not replay recording", self.last_error[-4000:])
        elif restart_after_seek:
            self.status_label.setText("Seeking recorded data")
            self.status_label.setStyleSheet("color:#5b3f9b;font-weight:bold")
            self.replay_status_label.setText("Seeking to the selected time...")
        elif completed:
            self.replay_progress.setValue(REPLAY_SLIDER_STEPS)
            self.status_label.setText("Playback complete")
            self.status_label.setStyleSheet("color:#5b3f9b;font-weight:bold")
            self.replay_status_label.setText(
                "Playback complete; drag the progress bar to replay from another time"
            )
        else:
            self.status_label.setText("Playback stopped")
            self.status_label.setStyleSheet("color:#b26a00;font-weight:bold")
            self.replay_status_label.setText("Playback stopped at the current position")
        self.replay_thread = None
        self.replay_paused = False
        if restart_after_seek:
            self.replay_seek_pending = False
            QTimer.singleShot(0, self.start_replay)

    def refresh_selected_analysis(self) -> None:
        if self.ring is None or self.ring.sample_count == 0:
            return
        self.update_live_views()
        if self.tabs.currentWidget() is self.stft_tab:
            self.last_stft_sample = -1
            self.update_spectrogram()

    def toggle_y_controls(self) -> None:
        manual = not self.auto_y_check.isChecked()
        self.ymin_spin.setEnabled(manual)
        self.ymax_spin.setEnabled(manual)

    def set_calibration_enabled(self, enabled: bool) -> None:
        self.calibration_enabled = bool(enabled)

    def apply_calibration_table(self, show_message: bool = True) -> bool:
        try:
            offsets: list[float] = []
            gains: list[float] = []
            for channel in range(16):
                offset = float(self.calibration_table.item(channel, 1).text())
                gain = float(self.calibration_table.item(channel, 2).text())
                if not np.isfinite(offset) or not np.isfinite(gain) or gain == 0:
                    raise ValueError(f"Invalid calibration at channel {channel}.")
                offsets.append(offset)
                gains.append(gain)
            self.calibration_offset = offsets
            self.calibration_gain = gains
            self.calibration_enabled = self.enable_calibration_check.isChecked()
            if show_message:
                QMessageBox.information(self, "Calibration", "Calibration values are valid and active.")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Calibration error", str(exc))
            return False

    def selected_channels(self) -> list[int]:
        return [index for index, checkbox in enumerate(self.channel_checks) if checkbox.isChecked()]

    def selected_channel_names(self) -> dict[int, str]:
        channels = self.selected_channels()
        if self.use_channel_names_check.isChecked() and self.channel_name_config:
            return {
                channel: self.channel_name_config.get(channel, default_channel_name(channel))
                for channel in channels
            }
        return {channel: default_channel_name(channel) for channel in channels}

    def current_config(self) -> AcquisitionConfig:
        terminal_label = self.terminal_combo.currentText()
        terminal_mode = "Differential" if terminal_label == "Differential" else terminal_label
        return AcquisitionConfig(
            device_name=self.device_combo.currentText().strip(),
            channels=tuple(self.selected_channels()),
            requested_rate=float(self.rate_spin.value()),
            voltage_range=float(self.range_combo.currentData()),
            terminal_mode=terminal_mode,
            device_model=self.model_combo.currentText(),
        )

    def rebuild_channel_views(self) -> None:
        for plot in self.signal_plots:
            plot.clear()
            plot.addLegend()
        self.signal_curves.clear()
        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
            "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#4c78a8", "#f58518",
            "#54a24b", "#e45756", "#b279a2", "#72b7b2",
        ]
        for channel in self.active_channels:
            plot = self.signal_plots[channel % 4]
            display_name = self.active_channel_names.get(
                channel, default_channel_name(channel)
            )
            self.signal_curves[channel] = plot.plot(
                pen=pg.mkPen(colors[channel], width=1.2),
                name=f"ai{channel} — {display_name}",
            )
        self.fft_channel_combo.clear()
        self.stft_channel_combo.clear()
        for channel in self.active_channels:
            label = f"ai{channel} — {self.active_channel_names.get(channel, default_channel_name(channel))}"
            self.fft_channel_combo.addItem(label, channel)
            self.stft_channel_combo.addItem(label, channel)

    def configure_ring_limit(self, rate: float) -> None:
        history_seconds = max(self.window_spin.value(), self.stft_history_spin.value())
        requested_samples = int(np.ceil(rate * history_seconds))
        memory_cap = max(4096, MAX_DISPLAY_VALUES // max(1, len(self.active_channels)))
        maximum = min(requested_samples, memory_cap)
        maximum = max(maximum, int(self.stft_size_combo.currentText()) * 4)
        if self.ring is None:
            self.ring = BlockRingBuffer(len(self.active_channels), maximum)
        else:
            self.ring.set_limit(maximum)
        if requested_samples > maximum:
            seconds = maximum / rate
            self.stft_info_label.setText(
                f"Memory safety limit: up to {seconds:.3f} s retained at this rate/channel count."
            )

    def start_acquisition(self) -> None:
        if self.daq_thread is not None and self.daq_thread.isRunning():
            return
        if self.replay_thread is not None and self.replay_thread.isRunning():
            QMessageBox.warning(self, "Acquisition", "Stop recorded-data playback first.")
            return
        if not self.apply_calibration_table(show_message=False):
            return
        try:
            config = self.current_config()
            notes = validate_acquisition_config(config)
            output_directory = Path(self.output_edit.text()).expanduser()
            if not str(output_directory).strip():
                raise ValueError("Select an output folder.")
            output_directory.mkdir(parents=True, exist_ok=True)
            normalized_name, custom_name = normalize_recording_name(
                self.base_name_edit.text()
            )
            if custom_name:
                conflicts = [
                    output_directory / f"{normalized_name}.csv",
                    output_directory / f"{normalized_name}_metadata.json",
                ]
                existing = [path.name for path in conflicts if path.exists()]
                if existing:
                    raise FileExistsError(
                        "The requested recording name already exists: "
                        + ", ".join(existing)
                        + ". Choose another name; existing recordings are never overwritten."
                    )
        except Exception as exc:
            QMessageBox.critical(self, "Invalid acquisition setup", str(exc))
            return

        self.active_channels = list(config.channels)
        self.active_channel_names = self.selected_channel_names()
        self.actual_rate = config.requested_rate
        self.voltage_range = config.voltage_range
        self.total_samples = 0
        self.last_error = ""
        self.stopping = False
        self.last_session_files = []
        self.ring = None
        self.configure_ring_limit(config.requested_rate)
        self.rebuild_channel_views()
        self.fft_power_history.clear()
        self.fft_signature = None
        self.last_stft_sample = -1

        self.writer = CSVBlockWriter(
            output_directory=output_directory,
            base_name=self.base_name_edit.text(),
            device_model=config.device_model,
            channels=self.active_channels,
            voltage_range=config.voltage_range,
            terminal_mode=config.terminal_mode,
            save_calibrated=self.save_calibrated_check.isChecked(),
            gains=self.calibration_gain,
            offsets=self.calibration_offset,
            timestamp_offset_seconds=int(self.timezone_combo.currentData()),
            timestamp_zone_label=self.timezone_combo.currentText(),
            channel_names=self.active_channel_names,
        )
        self.daq_thread = DAQReaderThread(config, self.writer, self)
        self.daq_thread.data_ready.connect(self.receive_data)
        self.daq_thread.configured.connect(self.acquisition_configured)
        self.daq_thread.buffer_status.connect(self.update_buffer_status)
        self.daq_thread.error_occurred.connect(self.handle_daq_error)
        self.daq_thread.finished.connect(self.acquisition_finished)

        self.set_setup_enabled(False)
        self.status_label.setText("Starting NI-DAQmx task...")
        self.status_label.setStyleSheet("color:#1756a9;font-weight:bold")
        if notes:
            self.status_label.setToolTip("\n".join(notes))
        self.daq_thread.start()
        self.plot_timer.start()
        self.stft_timer.start()

    @pyqtSlot(float, int, object, str)
    def acquisition_configured(
        self, actual_rate: float, buffer_size: int, actual_ranges: object, start_utc: str
    ) -> None:
        self.actual_rate = actual_rate
        self.configure_ring_limit(actual_rate)
        self.status_label.setText("Running")
        self.status_label.setStyleSheet("color:#1756a9;font-weight:bold")
        self.rate_label.setText(f"Actual rate: {actual_rate:,.3f} S/s/ch")
        nyquist = actual_rate / 2
        self.fft_fmin_spin.setMaximum(nyquist)
        self.fft_fmax_spin.setMaximum(nyquist)
        self.stft_fmax_spin.setMaximum(nyquist)
        ranges = list(actual_ranges)
        range_text = ", ".join(f"[{low:g}, {high:g}]" for low, high in ranges[:3])
        if len(ranges) > 3:
            range_text += ", ..."
        self.range_status_label.setText(f"Actual range: {range_text} V")
        self.range_status_label.setToolTip(
            f"NI-DAQmx committed ranges: {ranges}\nAcquisition start UTC: {start_utc}"
        )
        requested = self.voltage_range
        if any(abs(low + requested) > 1e-9 or abs(high - requested) > 1e-9 for low, high in ranges):
            self.range_status_label.setStyleSheet("color:#b26a00;font-weight:bold")
            self.range_status_label.setToolTip(
                self.range_status_label.toolTip()
                + "\nWarning: NI-DAQmx coerced the requested input range."
            )
        else:
            self.range_status_label.setStyleSheet("color:#14833b")
        self.daq_buffer_label.setText(f"DAQ buffer: 0% of {buffer_size:,} samples/ch")

    @pyqtSlot(int, object)
    def receive_data(self, start_sample: int, raw_data: object) -> None:
        if self.ring is None:
            return
        block = np.asarray(raw_data)
        if (
            self.replay_thread is not None
            and self.ring.sample_count > 0
            and start_sample != self.total_samples
        ):
            self.ring.clear()
            self.fft_power_history.clear()
            self.fft_signature = None
            self.last_stats_sample = -1
            self.last_stft_sample = -1
        self.ring.append(start_sample, block)
        self.total_samples = max(self.total_samples, start_sample + block.shape[1])

    @pyqtSlot(int, int, int)
    def update_buffer_status(self, daq_usage: int, available: int, writer_usage: int) -> None:
        self.daq_buffer_label.setText(
            f"DAQ buffer: {daq_usage}% ({available:,} unread samples/ch)"
        )
        self.writer_buffer_label.setText(f"Disk queue: {writer_usage}%")
        self.writer_buffer_label.setStyleSheet(
            "color:#b00020;font-weight:bold" if writer_usage >= 75 else ""
        )

    def display_data(self, raw: np.ndarray) -> np.ndarray:
        if self.calibration_enabled:
            return apply_calibration(
                raw, self.active_channels, self.calibration_gain, self.calibration_offset
            )
        return raw

    def update_live_views(self) -> None:
        if self.ring is None or self.ring.sample_count == 0:
            return
        wanted = max(2, int(self.window_spin.value() * self.actual_rate))
        sample_index, raw = self.ring.recent(wanted)
        if sample_index.size < 2:
            return
        data = self.display_data(raw)
        time_axis = sample_index.astype(np.float64) / self.actual_rate

        for row, channel in enumerate(self.active_channels):
            curve = self.signal_curves.get(channel)
            if curve is None:
                continue
            x_plot, y_plot = minmax_decimate(time_axis, data[row], 6000)
            curve.setData(x_plot, y_plot)
        start, stop = float(time_axis[0]), float(time_axis[-1])
        for plot in self.signal_plots:
            plot.setXRange(start, max(start + 1e-9, stop), padding=0)
            if self.auto_y_check.isChecked():
                plot.enableAutoRange(axis="y")
            elif self.ymin_spin.value() < self.ymax_spin.value():
                plot.setYRange(self.ymin_spin.value(), self.ymax_spin.value(), padding=0)

        self.samples_label.setText(f"Samples/channel: {self.total_samples:,}")
        self.time_label.setText(f"Time: {self.total_samples / self.actual_rate:.6f} s")
        if self.writer is not None:
            self.storage_label.setText(f"Storage: {self.writer.current_bytes / 1024**2:.1f} MB")

        if self.total_samples - self.last_stats_sample >= max(1, int(self.actual_rate * 0.2)):
            self.update_statistics(raw, data)
            self.last_stats_sample = self.total_samples
        if self.tabs.currentWidget() is self.fft_tab:
            self.update_fft(data)

    def update_statistics(self, raw: np.ndarray, displayed: np.ndarray) -> None:
        flags = raw_saturation_mask(raw, self.voltage_range)
        self.stats_table.setRowCount(len(self.active_channels))
        saturated_channels: list[str] = []
        for row, channel in enumerate(self.active_channels):
            values = displayed[row]
            metrics = [
                f"ai{channel} — {self.active_channel_names.get(channel, default_channel_name(channel))}",
                np.min(values),
                np.max(values),
                np.mean(values),
                np.sqrt(np.mean(np.square(values))),
            ]
            for column, value in enumerate(metrics):
                text = str(value) if column == 0 else f"{value:.6g}"
                self.stats_table.setItem(row, column, QTableWidgetItem(text))
            saturation_item = QTableWidgetItem("SAT" if flags[row] else "OK")
            saturation_item.setForeground(QColor("red") if flags[row] else QColor("green"))
            self.stats_table.setItem(row, 5, saturation_item)
            if flags[row]:
                saturated_channels.append(
                    f"ai{channel} ({self.active_channel_names.get(channel, default_channel_name(channel))})"
                )
        if saturated_channels:
            self.saturation_label.setText("Saturation: " + ", ".join(saturated_channels))
            self.saturation_label.setStyleSheet("color:#b00020;font-weight:bold")
        else:
            self.saturation_label.setText("Saturation: none")
            self.saturation_label.setStyleSheet("color:#14833b")

    def update_fft(self, displayed: np.ndarray) -> None:
        channel_data = self.fft_channel_combo.currentData()
        if channel_data is None:
            return
        channel = int(channel_data)
        if channel not in self.active_channels:
            return
        row = self.active_channels.index(channel)
        nfft = int(self.fft_size_combo.currentText())
        window = self.fft_window_combo.currentText()
        try:
            frequency, amplitude = one_sided_amplitude_spectrum(
                displayed[row], self.actual_rate, nfft, window
            )
        except ValueError:
            return
        signature = (channel, nfft, window, self.fft_avg_spin.value())
        if signature != self.fft_signature:
            self.fft_power_history.clear()
            self.fft_signature = signature
        self.fft_power_history.append(np.square(amplitude))
        self.fft_power_history = self.fft_power_history[-self.fft_avg_spin.value() :]
        averaged = np.sqrt(np.mean(self.fft_power_history, axis=0))
        if self.fft_log_check.isChecked():
            values = 20 * np.log10(np.maximum(averaged, np.finfo(float).tiny))
            self.fft_plot.setLabel("left", "Amplitude", units="dBV")
        else:
            values = averaged
            self.fft_plot.setLabel("left", "Amplitude")
        minimum_frequency = self.fft_fmin_spin.value()
        maximum_frequency = self.fft_fmax_spin.value() or self.actual_rate / 2
        if maximum_frequency <= minimum_frequency:
            maximum_frequency = self.actual_rate / 2
        mask = (frequency >= minimum_frequency) & (frequency <= maximum_frequency)
        self.fft_curve.setData(frequency[mask], values[mask])
        self.fft_plot.setXRange(minimum_frequency, maximum_frequency, padding=0)

    def update_spectrogram(self) -> None:
        if self.tabs.currentWidget() is not self.stft_tab or self.ring is None:
            return
        channel_data = self.stft_channel_combo.currentData()
        if channel_data is None or self.ring.sample_count == 0:
            return
        nperseg = int(self.stft_size_combo.currentText())
        overlap = int(self.stft_overlap_combo.currentText())
        hop = max(1, nperseg - int(nperseg * overlap / 100))
        if self.total_samples - self.last_stft_sample < hop * 4:
            return
        requested = int(self.stft_history_spin.value() * self.actual_rate)
        # Bound recomputation to 700 time frames. This keeps the GUI responsive
        # while retaining full frequency resolution and the newest signal.
        compute_limit = nperseg + hop * 700
        wanted = max(nperseg, min(requested, compute_limit))
        sample_index, raw = self.ring.recent(wanted)
        if sample_index.size < nperseg:
            self.stft_info_label.setText(
                f"Collecting data: {sample_index.size:,}/{nperseg:,} samples"
            )
            return
        channel = int(channel_data)
        row = self.active_channels.index(channel)
        data = self.display_data(raw)[row]
        try:
            frequency, relative_time, db = compute_stft_db(
                data,
                self.actual_rate,
                nperseg,
                overlap,
                self.stft_window_combo.currentText(),
            )
        except ValueError as exc:
            self.stft_info_label.setText(str(exc))
            return

        maximum_frequency = self.stft_fmax_spin.value() or self.actual_rate / 2
        mask = frequency <= min(maximum_frequency, self.actual_rate / 2)
        frequency = frequency[mask]
        db = db[mask, :]
        if frequency.size < 2 or relative_time.size < 1:
            return
        db_min, db_max = self.stft_db_min.value(), self.stft_db_max.value()
        if db_min >= db_max:
            self.stft_info_label.setText("Minimum color level must be below maximum.")
            return
        absolute_start = sample_index[0] / self.actual_rate
        x0 = absolute_start + float(relative_time[0])
        x1 = absolute_start + float(relative_time[-1])
        if x1 <= x0:
            x1 = x0 + hop / self.actual_rate
        self.stft_image.setImage(db, autoLevels=False, levels=(db_min, db_max))
        self.stft_image.setRect(
            QRectF(x0, float(frequency[0]), x1 - x0, float(frequency[-1] - frequency[0]))
        )
        self.stft_plot.setXRange(x0, x1, padding=0)
        self.stft_plot.setYRange(float(frequency[0]), float(frequency[-1]), padding=0)
        shown_seconds = sample_index.size / self.actual_rate
        self.stft_info_label.setText(
            f"ai{channel}: {shown_seconds:.3f} s, {db.shape[1]} STFT frames, "
            f"{self.actual_rate / nperseg:.3f} Hz/bin, color {db_min:g} to {db_max:g} dBV"
        )
        self.last_stft_sample = self.total_samples

    @pyqtSlot(str)
    def handle_daq_error(self, details: str) -> None:
        self.last_error = details
        self.status_label.setText("Acquisition error - stopping safely")
        self.status_label.setStyleSheet("color:#b00020;font-weight:bold")
        if self.daq_thread is not None:
            self.daq_thread.request_stop()

    def stop_acquisition(self) -> None:
        if self.daq_thread is None or not self.daq_thread.isRunning():
            return
        self.stopping = True
        self.status_label.setText("Stopping acquisition and flushing storage...")
        self.stop_btn.setEnabled(False)
        self.daq_thread.request_stop()

    @pyqtSlot()
    def acquisition_finished(self) -> None:
        self.plot_timer.stop()
        self.stft_timer.stop()
        if self.writer is not None:
            self.last_session_files = self.writer.close()
            if self.writer.error and not self.last_error:
                self.last_error = self.writer.error
        self.set_setup_enabled(True)
        self.stop_btn.setEnabled(False)
        self.export_btn.setEnabled(bool(self.last_session_files))
        if self.last_error:
            self.status_label.setText("Stopped with error")
            self.status_label.setStyleSheet("color:#b00020;font-weight:bold")
            QMessageBox.critical(
                self,
                "Acquisition stopped to protect data integrity",
                self.last_error[-4000:],
            )
        else:
            self.status_label.setText("Stopped - files flushed safely")
            self.status_label.setStyleSheet("color:#b26a00;font-weight:bold")
        self.daq_thread = None
        self.writer = None
        self.stopping = False

    def set_setup_enabled(self, enabled: bool) -> None:
        for widget in [
            self.model_combo,
            self.device_combo,
            self.refresh_btn,
            self.rate_spin,
            self.range_combo,
            self.terminal_combo,
            self.output_edit,
            self.output_btn,
            self.base_name_edit,
            self.timezone_combo,
            self.start_btn,
            self.save_calibrated_check,
            self.calibration_table,
            self.replay_open_btn,
            self.replay_start_btn,
            self.replay_speed_combo,
            self.edit_channel_names_btn,
            self.load_channel_names_btn,
        ]:
            widget.setEnabled(enabled)
        self.use_channel_names_check.setEnabled(
            enabled and bool(self.channel_name_config)
        )
        for checkbox in self.channel_checks:
            checkbox.setEnabled(enabled)
        if enabled:
            self.update_rate_limit()
        self.stop_btn.setEnabled(not enabled)
        self.reset_btn.setEnabled(enabled)

    def reset_display(self) -> None:
        if self.ring is not None:
            self.ring.clear()
        self.total_samples = 0
        self.last_stats_sample = -1
        self.last_stft_sample = -1
        self.fft_power_history.clear()
        for curve in self.signal_curves.values():
            curve.clear()
        self.fft_curve.clear()
        self.stft_image.clear()
        self.stats_table.setRowCount(0)
        self.samples_label.setText("Samples/channel: 0")
        self.time_label.setText("Time: 0.000 s")
        self.saturation_label.setText("Saturation: none")

    def export_session(self) -> None:
        existing = [path for path in self.last_session_files if path.exists()]
        if not existing:
            QMessageBox.warning(self, "Copy session", "No completed session is available.")
            return
        destination = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the saved-session copy"
        )
        if not destination:
            return
        destination_path = Path(destination)
        copied: list[Path] = []
        try:
            for source in existing:
                target = destination_path / source.name
                if source.resolve() != target.resolve():
                    shutil.copy2(source, target)
                copied.append(target)
            QMessageBox.information(
                self,
                "Copy complete",
                f"Copied {len(copied)} session file(s) to:\n{destination_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Copy error", str(exc))

    def closeEvent(self, event) -> None:
        self.plot_timer.stop()
        self.stft_timer.stop()
        if self.daq_thread is not None and self.daq_thread.isRunning():
            self.daq_thread.request_stop()
            if not self.daq_thread.wait(4000):
                QMessageBox.critical(
                    self,
                    "Cannot close safely",
                    "The NI acquisition thread has not stopped. Try closing again after a few seconds.",
                )
                event.ignore()
                return
        if self.replay_thread is not None and self.replay_thread.isRunning():
            self.replay_thread.request_stop()
            if not self.replay_thread.wait(4000):
                QMessageBox.critical(
                    self,
                    "Cannot close safely",
                    "The playback thread has not stopped. Try closing again after a few seconds.",
                )
                event.ignore()
                return
        if self.writer is not None:
            self.last_session_files = self.writer.close()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(VERSION)
    logo = resource_path("img/logo.png")
    if logo.exists():
        app.setWindowIcon(QIcon(str(logo)))
    app.setStyleSheet(
        """
        QPushButton { padding: 6px; border-radius: 4px; font-weight: 600; }
        QPushButton:enabled { background: #c93620; color: white; border: 1px solid #a72a19; }
        QPushButton:enabled:hover { background: #a92d1d; }
        QPushButton:disabled { background: #d7d7d7; color: #777; }
        QGroupBox { font-weight: bold; margin-top: 8px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 3px; }
        """
    )
    window = NIUSB6451Window()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

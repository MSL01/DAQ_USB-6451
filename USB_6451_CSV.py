import sys
import pandas as pd
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QLineEdit, QComboBox, QFileDialog, QTabWidget, QGroupBox,
    QCheckBox, QMessageBox, QScrollArea, QFrame
)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal, pyqtSlot
import pyqtgraph as pg
from pyqtgraph import GraphicsLayoutWidget
import nidaqmx
from nidaqmx.constants import TerminalConfiguration, AcquisitionType
from nidaqmx.stream_readers import AnalogMultiChannelReader
import time
import traceback
import os
from datetime import datetime

pg.setConfigOptions(antialias=True, useOpenGL=True)
pg.setConfigOption('background', 'w')
pg.setConfigOption('foreground', 'k')


class CSVDataManager:
    def __init__(self, base_filename="daq_data"):
        self.base_filename = base_filename
        self.current_file = None
        self.current_filepath = None
        self.total_samples = 0
        self.channels = []
        self.sampling_rate = 0
        self.file_size_limit = 500 * 1024 * 1024
        self.file_index = 0
        self.buffer = []
        self.buffer_size = 0  # Se calculará automáticamente

    def create_new_file(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_index += 1
        filename = f"{self.base_filename}_{timestamp}_{self.file_index:03d}.csv"
        self.current_filepath = os.path.join(os.getcwd(), filename)

        headers = ['Time (s)'] + [f'Channel {ch}' for ch in self.channels]

        with open(self.current_filepath, 'w', newline='') as f:
            f.write(','.join(headers) + '\n')

        return self.current_filepath

    def initialize(self, channels, sampling_rate):
        self.channels = channels
        self.sampling_rate = sampling_rate
        self.total_samples = 0
        # Buffer size automático: 1 segundo de datos o 10000 máximo
        self.buffer_size = min(10000, max(1000, int(sampling_rate)))
        self.buffer = []
        self.create_new_file()

    def append_data(self, data_array):
        if self.current_filepath is None:
            return

        for row in data_array:
            self.buffer.append(row)

        self.total_samples += len(data_array)

        if len(self.buffer) >= self.buffer_size:
            self._flush_buffer()

        if os.path.exists(self.current_filepath):
            file_size = os.path.getsize(self.current_filepath)
            if file_size > self.file_size_limit:
                self._flush_buffer()
                self.close()
                self.create_new_file()

    def _flush_buffer(self):
        if not self.buffer or self.current_filepath is None:
            return

        try:
            with open(self.current_filepath, 'a', newline='') as f:
                for row in self.buffer:
                    f.write(','.join([f'{x:.6f}' for x in row]) + '\n')
            self.buffer = []
        except Exception as e:
            print(f"Error writing to CSV: {e}")

    def get_window_data(self, start_time, end_time):
        if not os.path.exists(self.current_filepath):
            return None, None

        try:
            df = pd.read_csv(self.current_filepath)
            mask = (df['Time (s)'] >= start_time) & (df['Time (s)'] <= end_time)
            window_df = df[mask]

            if len(window_df) == 0:
                return None, None

            return window_df['Time (s)'].values, window_df.iloc[:, 1:].values.T

        except Exception as e:
            print(f"Error reading CSV: {e}")
            return None, None

    def get_current_time(self):
        if self.sampling_rate > 0:
            return self.total_samples / self.sampling_rate
        return 0

    def close(self):
        self._flush_buffer()
        self.current_filepath = None

    def get_all_data(self):
        self._flush_buffer()
        if not os.path.exists(self.current_filepath):
            return None
        try:
            df = pd.read_csv(self.current_filepath)
            return df.values
        except Exception as e:
            print(f"Error reading all data: {e}")
            return None


class DAQReaderThread(QThread):
    data_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)
    buffer_status = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.task = None
        self.reader = None
        self.running = False
        self.num_channels = 0
        self.device_name = "Dev1"
        self.sampling_rate = 50000
        self.selected_channels = []
        self.voltage_range = 10.0
        self.samples_per_read = 0
        self.daq_buffer_size = 0
        self.total_samples = 0

    def configure(self, device_name, sampling_rate, selected_channels, voltage_range):
        self.device_name = device_name
        self.sampling_rate = sampling_rate
        self.selected_channels = selected_channels
        self.voltage_range = voltage_range
        self.num_channels = len(selected_channels)

        # Buffer automático basado en sampling rate
        # samples_per_read: ~50ms de datos para buena respuesta
        self.samples_per_read = max(500, min(20000, int(sampling_rate / 20)))
        # Buffer DAQ: 2 segundos de datos
        self.daq_buffer_size = self.samples_per_read * 40

    def run(self):
        try:
            self.task = nidaqmx.Task()

            for channel in self.selected_channels:
                channel_name = f"{self.device_name}/ai{channel}"
                self.task.ai_channels.add_ai_voltage_chan(
                    channel_name,
                    terminal_config=TerminalConfiguration.RSE,
                    min_val=-self.voltage_range,
                    max_val=self.voltage_range
                )

            self.task.timing.cfg_samp_clk_timing(
                rate=self.sampling_rate,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=self.daq_buffer_size
            )

            self.reader = AnalogMultiChannelReader(self.task.in_stream)
            self.task.start()

            # Descartar primeras muestras (estabilización)
            discard_samples = min(10000, int(self.sampling_rate * 0.1))
            if discard_samples > 0:
                discard_data = np.zeros((self.num_channels, discard_samples))
                try:
                    self.reader.read_many_sample(
                        discard_data,
                        number_of_samples_per_channel=discard_samples,
                        timeout=2.0
                    )
                except:
                    pass

            self.running = True
            self.total_samples = 0

            while self.running:
                try:
                    data = np.zeros((self.num_channels, self.samples_per_read))
                    samples_read = self.reader.read_many_sample(
                        data,
                        number_of_samples_per_channel=self.samples_per_read,
                        timeout=1.0
                    )

                    if samples_read > 0:
                        dt = 1.0 / self.sampling_rate
                        time_array = np.arange(samples_read) * dt + (self.total_samples * dt)

                        data_cut = data[:, :samples_read]
                        combined_data = np.column_stack((time_array, data_cut.T))

                        self.data_ready.emit(combined_data)
                        self.total_samples += samples_read

                        buffer_usage = int((self.total_samples % self.daq_buffer_size) / self.daq_buffer_size * 100)
                        self.buffer_status.emit(buffer_usage)

                except nidaqmx.errors.DaqError as e:
                    if self.running and e.error_code == -200279:
                        continue
                    elif self.running:
                        self.error_occurred.emit(f"DAQ Error: {str(e)}")
                        break
                except Exception as e:
                    if self.running:
                        self.error_occurred.emit(f"Read Error: {str(e)}")

        except Exception as e:
            self.error_occurred.emit(f"Configuration Error: {str(e)}\n{traceback.format_exc()}")
        finally:
            self.cleanup()

    def cleanup(self):
        self.running = False
        if self.task:
            try:
                if not self.task.is_task_done():
                    self.task.stop()
                self.task.close()
            except:
                pass
            finally:
                self.task = None
                self.reader = None

    def stop_acquisition(self):
        self.running = False

    def close_task(self):
        self.cleanup()


class NI_USB_6451(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('DAQ System - NI USB-6451')

        self.sampling_rate = 50000
        self.buffer_size = 50000
        self.ai_range = ['±10V', '±5V', '±2V', '±1V', '±0.5V', '±0.2V']
        self.daqs = ['NI USB-6451', 'OM-USB-1608FS-PLUS']

        self.voltage_ranges = {
            '±10V': 10.0, '±5V': 5.0, '±2V': 2.0,
            '±1V': 1.0, '±0.5V': 0.5, '±0.2V': 0.2
        }

        self.csv_manager = CSVDataManager()
        self.daq_thread = None

        self.ylim = -5
        self.ymax = 5
        self.auto_y_scale = True
        self.show_grid = True
        self.current_num_channels = 0
        self.active_plot_channels = []
        self.fixed_sampling_rate = 50000
        self.total_samples_collected = 0

        self._is_updating_channels = False

        self.plot_layout = None
        self.plots = []
        self.curves = {}

        self.plot_channel_distribution = {
            0: [0, 4, 8, 12],
            1: [1, 5, 9, 13],
            2: [2, 6, 10, 14],
            3: [3, 7, 11, 15]
        }

        self.plot_colors = [
            (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
            (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
            (152, 223, 138), (255, 152, 150), (197, 176, 213), (196, 156, 148),
        ]

        # Timer de actualización: 50ms para 20 FPS
        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self.update_plot)
        self.update_timer.setInterval(50)

        self.last_frame_time = time.time()
        self.setup_ui()

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        left_panel = QWidget()
        left_panel.setFixedWidth(450)
        left_panel_layout = QVBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(10, 10, 10, 10)

        info_group = QGroupBox("Device Info")
        info_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        info_layout = QGridLayout()

        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("color: green; font-weight: bold;")

        self.samples_label = QLabel("Samples: 0")
        self.time_label = QLabel("Time: 0.000 s")
        self.rate_label = QLabel("Rate: 0 Hz")
        self.storage_label = QLabel("Storage: 0 MB")
        self.buffer_label = QLabel("Buffer: 0%")

        info_layout.addWidget(QLabel("Status:"), 0, 0)
        info_layout.addWidget(self.status_label, 0, 1)
        info_layout.addWidget(self.samples_label, 1, 0, 1, 2)
        info_layout.addWidget(self.time_label, 2, 0, 1, 2)
        info_layout.addWidget(self.rate_label, 3, 0, 1, 2)
        info_layout.addWidget(self.storage_label, 4, 0, 1, 2)
        info_layout.addWidget(self.buffer_label, 5, 0, 1, 2)

        info_group.setLayout(info_layout)
        left_panel_layout.addWidget(info_group)

        setup_group = QGroupBox("Setup")
        setup_group.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        setup_grid = QGridLayout()

        self.board_num_en = QLineEdit("Dev1")
        self.sampling_rate_en = QLineEdit(str(self.sampling_rate))
        self.buffer_size_en = QLineEdit(str(self.buffer_size))
        self.buffer_size_en.setReadOnly(True)
        self.buffer_size_en.setStyleSheet("background-color: #f0f0f0;")

        self.daq_device_info = QComboBox()
        self.daq_device_info.addItems(self.daqs)
        self.daq_device_info.setCurrentText('NI USB-6451')

        self.window = QLineEdit(str(2))  # Ventana de 2 segundos

        self.ai_range_en = QComboBox()
        self.ai_range_en.addItems(self.ai_range)
        self.ai_range_en.setCurrentText('±10V')

        setup_grid.addWidget(QLabel("Board Number:"), 0, 0)
        setup_grid.addWidget(self.board_num_en, 1, 0)
        setup_grid.addWidget(QLabel("Sampling Rate (S/s):"), 0, 1)
        setup_grid.addWidget(self.sampling_rate_en, 1, 1)
        setup_grid.addWidget(QLabel("Buffer Size:"), 2, 0)
        setup_grid.addWidget(self.buffer_size_en, 3, 0)
        setup_grid.addWidget(QLabel("DAQ Device:"), 4, 0)
        setup_grid.addWidget(self.daq_device_info, 5, 0)
        setup_grid.addWidget(QLabel("Window (seconds):"), 4, 1)
        setup_grid.addWidget(self.window, 5, 1)
        setup_grid.addWidget(QLabel("Analog Input Range:"), 2, 1)
        setup_grid.addWidget(self.ai_range_en, 3, 1)

        setup_group.setLayout(setup_grid)
        left_panel_layout.addWidget(setup_group)

        button_group = QGroupBox("Controls")
        button_group.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        button_grid = QGridLayout()

        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Pause")
        self.reset_btn = QPushButton("Reset")
        self.save_btn = QPushButton("Save Data")

        self.stop_btn.setEnabled(False)

        button_grid.addWidget(self.start_btn, 0, 0)
        button_grid.addWidget(self.stop_btn, 0, 1)
        button_grid.addWidget(self.reset_btn, 1, 0)
        button_grid.addWidget(self.save_btn, 1, 1)

        button_group.setLayout(button_grid)
        left_panel_layout.addWidget(button_group)

        self.control_tabs = QTabWidget()

        self.daq_setup_tab = QWidget()
        daq_setup_layout = QVBoxLayout(self.daq_setup_tab)

        channel_group = QGroupBox("Channel Configuration")
        channel_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))

        channel_main_layout = QVBoxLayout(channel_group)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(5, 5, 5, 5)

        headers = ["Active", "Channel", "Actual Rate (S/s)", "Buffer Size"]
        header_widths = [60, 70, 120, 100]

        for col, (text, width) in enumerate(zip(headers, header_widths)):
            label = QLabel(text)
            label.setFont(QFont("Arial", weight=QFont.Weight.Bold))
            label.setFixedWidth(width)
            header_layout.addWidget(label)

        channel_main_layout.addWidget(header_widget)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setFixedHeight(300)

        channels_container = QWidget()
        channels_layout = QVBoxLayout(channels_container)
        channels_layout.setContentsMargins(5, 5, 5, 5)
        channels_layout.setSpacing(5)

        self.channel_checkboxes = []
        self.channel_labels = []
        self.channel_rate_displays = []
        self.channel_buffer_displays = []

        for i in range(16):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(10)

            checkbox = QCheckBox()
            checkbox.setFixedWidth(header_widths[0])

            channel_label = QLabel(str(i))
            channel_label.setFixedWidth(header_widths[1])
            channel_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            rate_display = QLineEdit()
            rate_display.setReadOnly(True)
            rate_display.setFixedWidth(header_widths[2] - 10)
            rate_display.setStyleSheet("background-color: #f0f0f0;")

            buffer_display = QLineEdit()
            buffer_display.setReadOnly(True)
            buffer_display.setFixedWidth(header_widths[3] - 10)
            buffer_display.setStyleSheet("background-color: #f0f0f0;")

            row_layout.addWidget(checkbox)
            row_layout.addWidget(channel_label)
            row_layout.addWidget(rate_display)
            row_layout.addWidget(buffer_display)
            row_layout.addStretch()

            channels_layout.addWidget(row_widget)

            self.channel_checkboxes.append(checkbox)
            self.channel_labels.append(channel_label)
            self.channel_rate_displays.append(rate_display)
            self.channel_buffer_displays.append(buffer_display)

        channels_layout.addStretch()
        scroll_area.setWidget(channels_container)
        channel_main_layout.addWidget(scroll_area)

        daq_setup_layout.addWidget(channel_group)
        daq_setup_layout.addStretch()

        self.control_tabs.addTab(self.daq_setup_tab, "DAQ Setup")

        self.graph_tab = QWidget()
        graph_layout = QVBoxLayout(self.graph_tab)

        self.graph_group = QGroupBox("Graph Parameters")
        graph_params_layout = QGridLayout(self.graph_group)

        self.grid_checkbox = QCheckBox("Show Grid")
        self.grid_checkbox.setChecked(True)
        self.grid_checkbox.stateChanged.connect(self._toggle_grid)
        graph_params_layout.addWidget(self.grid_checkbox, 0, 0)

        self.scales_group = QGroupBox("Graph Y-Scale")
        scales_graph = QGridLayout(self.scales_group)

        self.auto_y_checkbox = QCheckBox("Auto Y-Scale")
        self.auto_y_checkbox.setChecked(True)
        scales_graph.addWidget(self.auto_y_checkbox, 0, 0, 1, 2)

        self.ymin_label = QLabel("Set Y min:")
        self.ymin = QLineEdit(str(self.ylim))
        self.ymax_label = QLabel("Set Y max:")
        self.ymax = QLineEdit(str(self.ymax))

        self.ymin.setEnabled(False)
        self.ymax.setEnabled(False)

        scales_graph.addWidget(self.ymin_label, 1, 0)
        scales_graph.addWidget(self.ymin, 2, 0)
        scales_graph.addWidget(self.ymax_label, 1, 1)
        scales_graph.addWidget(self.ymax, 2, 1)

        graph_layout.addWidget(self.graph_group)
        graph_layout.addWidget(self.scales_group)
        graph_layout.addStretch()

        self.control_tabs.addTab(self.graph_tab, "Graph Config")
        left_panel_layout.addWidget(self.control_tabs)

        self.tabs = QTabWidget()
        self.signal_tab = QWidget()
        self.signal_tab_layout = QVBoxLayout(self.signal_tab)
        self.tabs.addTab(self.signal_tab, "Signal Analysis")

        main_layout.addWidget(left_panel)
        main_layout.addWidget(self.tabs)

        self._setup_plots()

        self.start_btn.clicked.connect(self.start_acquisition)
        self.stop_btn.clicked.connect(self.stop_acquisition)
        self.reset_btn.clicked.connect(self.reset_data)
        self.save_btn.clicked.connect(self.save_data)

        self.sampling_rate_en.textChanged.connect(self._calculate_and_update_actual_rate)
        self.auto_y_checkbox.stateChanged.connect(self._toggle_y_scale_controls)

        for checkbox in self.channel_checkboxes:
            checkbox.stateChanged.connect(self._update_cascading_channels)

        self.channel_checkboxes[0].setChecked(True)
        self._update_cascading_channels()
        self._calculate_and_update_actual_rate()

    def _setup_plots(self):
        self._clean_plot_widgets()

        self.plot_layout = pg.GraphicsLayoutWidget()
        self.plot_layout.setBackground('w')
        self.signal_tab_layout.addWidget(self.plot_layout)

        self.plots = []
        self.curves = {}

        for row in range(2):
            for col in range(2):
                plot = self.plot_layout.addPlot(row=row, col=col)
                plot.showGrid(x=self.show_grid, y=self.show_grid, alpha=0.3)
                plot.setLabel('bottom', 'Time', units='s')
                plot.setLabel('left', 'Voltage', units='V')
                plot.addLegend()
                plot.setTitle(f'Plot {row * 2 + col + 1}')
                plot.setDownsampling(mode='peak')
                plot.setClipToView(True)
                self.plots.append(plot)

        for i in range(1, 4):
            self.plots[i].setXLink(self.plots[0])

    def _toggle_grid(self):
        self.show_grid = self.grid_checkbox.isChecked()
        for plot in self.plots:
            plot.showGrid(x=self.show_grid, y=self.show_grid, alpha=0.3)

    def _update_curves(self):
        self.curves.clear()
        self.active_plot_channels = [i for i, cb in enumerate(self.channel_checkboxes[:16]) if cb.isChecked()]

        for plot in self.plots:
            plot.clear()
            plot.addLegend()

        for plot_idx, channels in self.plot_channel_distribution.items():
            if plot_idx < len(self.plots):
                plot = self.plots[plot_idx]
                for ch in channels:
                    if ch in self.active_plot_channels:
                        color = self.plot_colors[ch % len(self.plot_colors)]
                        pen = pg.mkPen(color=color, width=1)
                        curve = plot.plot(pen=pen, name=f'Ch{ch}')
                        self.curves[(plot_idx, ch)] = curve

    def _toggle_y_scale_controls(self):
        enabled = not self.auto_y_checkbox.isChecked()
        self.ymin.setEnabled(enabled)
        self.ymax.setEnabled(enabled)
        self.ymin_label.setEnabled(enabled)
        self.ymax_label.setEnabled(enabled)
        self.auto_y_scale = self.auto_y_checkbox.isChecked()

        if self.plots and not self.auto_y_scale:
            try:
                ymin = float(self.ymin.text())
                ymax = float(self.ymax.text())
                for plot in self.plots:
                    plot.setYRange(ymin, ymax)
            except:
                pass

    def _update_cascading_channels(self):
        if self._is_updating_channels:
            return

        self._is_updating_channels = True
        first_unchecked_index = -1

        for i, cb in enumerate(self.channel_checkboxes):
            if not cb.isChecked():
                first_unchecked_index = i
                break

        for i in range(16):
            if first_unchecked_index == -1 or i <= first_unchecked_index:
                self.channel_checkboxes[i].setEnabled(True)
                if first_unchecked_index == -1 or i < first_unchecked_index:
                    self.channel_checkboxes[i].setChecked(True)
                else:
                    self.channel_checkboxes[i].setChecked(False)
            else:
                self.channel_checkboxes[i].setEnabled(False)
                self.channel_checkboxes[i].setChecked(False)

        self._is_updating_channels = False
        self._update_curves()
        self._calculate_and_update_actual_rate()

    def _calculate_and_update_actual_rate(self):
        MAX_AGGREGATE_RATE = 1000000.0

        try:
            desired_rate = float(self.sampling_rate_en.text())
        except ValueError:
            desired_rate = 0

        active_flags = [cb.isChecked() for cb in self.channel_checkboxes[:16]]
        num_active = sum(active_flags)
        actual_rate = 0
        color = "#f0f0f0"

        if num_active > 0:
            if desired_rate > 1250000:
                actual_rate = 1250000
                color = "#ffcccc"
                self.sampling_rate_en.setText("1250000")
            elif desired_rate * num_active > MAX_AGGREGATE_RATE:
                actual_rate = MAX_AGGREGATE_RATE / num_active
                color = "#fff3cd"
            else:
                actual_rate = desired_rate
                color = "#d4edda"

        rate_text = f"{actual_rate:.0f}"

        # CORRECCIÓN: Buffer para VISUALIZACIÓN (2 segundos)
        display_buffer = int(actual_rate * 2) if actual_rate > 0 else 50000
        # Buffer para ESCRITURA (fijo en 10000 para no saturar disco)
        write_buffer = 10000

        self.buffer_size_en.setText(str(display_buffer))

        for i, field in enumerate(self.channel_rate_displays[:16]):
            if active_flags[i]:
                field.setText(rate_text)
                field.setStyleSheet(f"background-color: {color};")
            else:
                field.setText("")
                field.setStyleSheet("background-color: #f0f0f0;")

        for i, field in enumerate(self.channel_buffer_displays[:16]):
            if active_flags[i]:
                # Mostrar buffer de ESCRITURA (el importante para el usuario)
                field.setText(str(write_buffer))
            else:
                field.setText("")

        self.rate_label.setText(f"Rate: {actual_rate:.0f} Hz")

    def _clean_plot_widgets(self):
        if self.plot_layout:
            self.signal_tab_layout.removeWidget(self.plot_layout)
            self.plot_layout.deleteLater()
            self.plot_layout = None
        self.plots = []
        self.curves = {}

    def start_acquisition(self):
        selected_channels = [i for i, cb in enumerate(self.channel_checkboxes[:16]) if cb.isChecked()]

        if not selected_channels:
            QMessageBox.warning(self, "Warning", "Select at least one channel.")
            return

        if self.daq_thread and self.daq_thread.isRunning():
            return self.stop_acquisition()

        try:
            user_rate = float(self.sampling_rate_en.text())
            num_active = len(selected_channels)

            if user_rate > 1250000:
                user_rate = 1250000
                self.sampling_rate_en.setText(str(user_rate))

            if user_rate * num_active > 1000000:
                user_rate = 1000000 / num_active
                self.sampling_rate_en.setText(str(int(user_rate)))

            self.fixed_sampling_rate = user_rate

            device_name = self.board_num_en.text().strip()
            range_text = self.ai_range_en.currentText()
            voltage_range = self.voltage_ranges[range_text]

            if not self.plots:
                self._setup_plots()
            self._update_curves()

            self.csv_manager = CSVDataManager()
            self.csv_manager.initialize(
                channels=selected_channels,
                sampling_rate=self.fixed_sampling_rate
            )

            self.total_samples_collected = 0
            self.current_num_channels = len(selected_channels)

            self.daq_thread = DAQReaderThread()
            self.daq_thread.configure(
                device_name=device_name,
                sampling_rate=self.fixed_sampling_rate,
                selected_channels=selected_channels,
                voltage_range=voltage_range
            )

            self.daq_thread.data_ready.connect(self.append_data)
            self.daq_thread.error_occurred.connect(self.handle_daq_error)
            self.daq_thread.buffer_status.connect(self.update_buffer_status)
            self.daq_thread.finished.connect(self.daq_thread_finished)

            self.daq_thread.start()
            self.update_timer.start()

            self.set_controls_enabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText("Status: Running")
            self.status_label.setStyleSheet("color: blue; font-weight: bold;")
            self.rate_label.setText(f"Rate: {self.fixed_sampling_rate:.0f} Hz")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start acquisition:\n{str(e)}")
            self.stop_acquisition()

    @pyqtSlot(int)
    def update_buffer_status(self, usage):
        self.buffer_label.setText(f"Buffer: {usage}%")

    @pyqtSlot(np.ndarray)
    def append_data(self, new_data):
        try:
            self.csv_manager.append_data(new_data)
            self.total_samples_collected += new_data.shape[0]

            if self.csv_manager.current_filepath and os.path.exists(self.csv_manager.current_filepath):
                try:
                    file_size = os.path.getsize(self.csv_manager.current_filepath) / (1024 * 1024)
                    self.storage_label.setText(f"Storage: {file_size:.1f} MB")
                except:
                    pass
        except Exception as e:
            print(f"Error appending data: {e}")

    def update_plot(self):
        if not self.plots or self.csv_manager.current_filepath is None:
            return

        try:
            window_seconds = float(self.window.text())

            if self.total_samples_collected == 0:
                return

            current_time = self.csv_manager.get_current_time()
            start_time = max(0, current_time - window_seconds)

            window_time, window_data = self.csv_manager.get_window_data(start_time, current_time)

            if window_time is None or len(window_time) < 2:
                return

            for (plot_idx, channel), curve in self.curves.items():
                try:
                    if channel in self.active_plot_channels:
                        channel_idx = self.active_plot_channels.index(channel)
                        if channel_idx < window_data.shape[0]:
                            curve.setData(window_time, window_data[channel_idx, :])
                except (ValueError, IndexError):
                    continue

            for plot in self.plots:
                plot.setXRange(start_time, current_time)
                if self.auto_y_scale:
                    plot.enableAutoRange(axis='y')
                else:
                    try:
                        ymin = float(self.ymin.text())
                        ymax = float(self.ymax.text())
                        plot.setYRange(ymin, ymax)
                    except:
                        plot.enableAutoRange(axis='y')

            self.samples_label.setText(f"Samples: {self.total_samples_collected:,}")
            self.time_label.setText(f"Time: {current_time:.3f} s")

            current_frame_time = time.time()
            fps = 1.0 / (current_frame_time - self.last_frame_time)
            self.setWindowTitle(f'DAQ System - NI USB-6451 [FPS: {fps:.1f}]')
            self.last_frame_time = current_frame_time

        except Exception as e:
            print(f"Error updating plot: {e}")

    @pyqtSlot(str)
    def handle_daq_error(self, error_message):
        print(f"DAQ Error: {error_message}")
        self.status_label.setText("Status: Error")
        self.status_label.setStyleSheet("color: red; font-weight: bold;")
        self.stop_acquisition()

    @pyqtSlot()
    def daq_thread_finished(self):
        self.update_timer.stop()
        if self.daq_thread:
            self.daq_thread.close_task()

    def set_controls_enabled(self, is_enabled):
        widgets = [
            self.sampling_rate_en, self.daq_device_info,
            self.ai_range_en, self.start_btn, self.reset_btn, self.board_num_en
        ]
        for widget in widgets:
            widget.setEnabled(is_enabled)

        for cb in self.channel_checkboxes[:16]:
            cb.setEnabled(is_enabled)

        self.stop_btn.setEnabled(not is_enabled)
        self.save_btn.setEnabled(is_enabled)

    def stop_acquisition(self):
        if self.daq_thread and self.daq_thread.isRunning():
            self.daq_thread.stop_acquisition()
            self.daq_thread.wait(1000)

        self.update_timer.stop()

        if self.csv_manager:
            final_time = self.csv_manager.get_current_time()
            print(f"Adquisición detenida. Tiempo exacto: {final_time:.3f} segundos")
            self.csv_manager.close()

        self.set_controls_enabled(True)
        self.status_label.setText("Status: Paused")
        self.status_label.setStyleSheet("color: orange; font-weight: bold;")

    def reset_data(self):
        self.stop_acquisition()

        if self.daq_thread:
            self.daq_thread.close_task()
            self.daq_thread.quit()
            self.daq_thread.wait(1000)
            self.daq_thread = None

        self.csv_manager = CSVDataManager()
        self.total_samples_collected = 0
        self.current_num_channels = 0

        for plot in self.plots:
            plot.clear()
            plot.addLegend()
        self.curves.clear()
        self._update_curves()

        self.set_controls_enabled(True)
        self.samples_label.setText("Samples: 0")
        self.time_label.setText("Time: 0.000 s")
        self.storage_label.setText("Storage: 0 MB")
        self.buffer_label.setText("Buffer: 0%")
        self.status_label.setText("Status: Ready")
        self.status_label.setStyleSheet("color: green; font-weight: bold;")

    def save_data(self):
        if self.csv_manager is None or self.csv_manager.current_filepath is None:
            QMessageBox.warning(self, "Warning", "No data to save.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save Data", "", "CSV Files (*.csv)")
        if path:
            try:
                self.csv_manager._flush_buffer()
                import shutil
                shutil.copy2(self.csv_manager.current_filepath, path)

                final_time = self.csv_manager.get_current_time()
                QMessageBox.information(self, "Success",
                                        f"Data saved to {path}\n\n"
                                        f"Total time: {final_time:.3f} seconds\n"
                                        f"Total samples: {self.total_samples_collected:,}")

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save data: {str(e)}")

    def closeEvent(self, event):
        print("Closing application...")
        if self.update_timer.isActive():
            self.update_timer.stop()
        if self.daq_thread:
            print("Closing DAQ thread...")
            self.daq_thread.close_task()
            if self.daq_thread.isRunning():
                self.daq_thread.quit()
                self.daq_thread.wait(2000)
            self.daq_thread = None
        if self.csv_manager:
            self.csv_manager.close()
        event.accept()


def main():
    app = QApplication(sys.argv)

    style_sheet = """
        QPushButton {
            color: white;
            padding: 6px;
            border-radius: 5px;
            font-weight: bold;
            border: 1px solid rgba(0, 0, 0, 0.2);
        }
        QPushButton:enabled {
            background-color: #2ecc71;
        }
        QPushButton:enabled:hover {
            background-color: #27ae60;
        }
        QPushButton#pause_btn:enabled {
            background-color: #f39c12;
        }
        QPushButton#pause_btn:enabled:hover {
            background-color: #e67e22;
        }
        QPushButton:disabled {
            background-color: #e74c3c;
            color: #ecf0f1;
        }
        QLineEdit, QComboBox {
            padding: 3px;
            border: 1px solid gray;
            border-radius: 4px;
        }
        QCheckBox {
            spacing: 5px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
        }
        QScrollArea {
            border: none;
            background-color: transparent;
        }
    """
    app.setStyleSheet(style_sheet)

    window = NI_USB_6451()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
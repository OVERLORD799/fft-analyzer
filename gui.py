"""
基于 PyQt5 + pyqtgraph 的实时音频频谱分析仪。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from signal_processing import WindowType, sliding_fft_frame

try:
    import sounddevice as sd
    import soundfile as sf

    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False


class SpectrumAnalyzerWindow(QMainWindow):
    FRAME_SIZE = 2048
    SAMPLE_RATE = 16000
    BLOCK_SIZE = 1024
    SMOOTH_ALPHA = 0.65

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FFT 音频频谱分析仪")
        self.resize(1000, 700)

        self._playing = False
        self._paused = False
        self._log_scale = False
        self._window_type = WindowType.HAMMING
        self._loaded_name = ""
        self._audio_buffer = np.zeros(self.SAMPLE_RATE * 5, dtype=np.float64)
        self._write_pos = 0
        self._file_data: np.ndarray | None = None
        self._file_pos = 0
        self._input_stream = None
        self._output_stream = None
        self._smooth_mag: np.ndarray | None = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.wave_plot = pg.PlotWidget(title="时域波形")
        self.wave_plot.setLabel("bottom", "采样点")
        self.wave_plot.setLabel("left", "幅度")
        self.wave_curve = self.wave_plot.plot(pen="c")
        layout.addWidget(self.wave_plot, stretch=1)

        self.spec_plot = pg.PlotWidget(title="频域幅度谱")
        self.spec_plot.setLabel("bottom", "频率", units="Hz")
        self.spec_plot.setLabel("left", "幅度")
        self.spec_curve = self.spec_plot.plot(pen="y", fillLevel=0, brush=(255, 255, 0, 40))
        layout.addWidget(self.spec_plot, stretch=1)

        self.peak_label = QLabel("主峰频率: —")
        layout.addWidget(self.peak_label)

        ctrl = QHBoxLayout()
        self.btn_open = QPushButton("打开音频")
        self.btn_open.clicked.connect(self._open_file)
        ctrl.addWidget(self.btn_open)

        self.btn_mic = QPushButton("麦克风")
        self.btn_mic.clicked.connect(self._toggle_mic)
        self.btn_mic.setEnabled(HAS_AUDIO)
        ctrl.addWidget(self.btn_mic)

        self.btn_play = QPushButton("播放")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setEnabled(HAS_AUDIO)
        ctrl.addWidget(self.btn_play)

        self.btn_pause = QPushButton("暂停")
        self.btn_pause.clicked.connect(self._toggle_pause)
        ctrl.addWidget(self.btn_pause)

        ctrl.addWidget(QLabel("窗函数:"))
        self.combo_window = QComboBox()
        self.combo_window.addItems(["汉明窗", "矩形窗"])
        self.combo_window.currentIndexChanged.connect(self._on_window_changed)
        ctrl.addWidget(self.combo_window)

        self.btn_scale = QPushButton("频率轴: 线性")
        self.btn_scale.clicked.connect(self._toggle_freq_scale)
        ctrl.addWidget(self.btn_scale)

        layout.addLayout(ctrl)

        self._update_timer = QTimer(self)
        self._update_timer.timeout.connect(self._refresh_plots)
        self._update_timer.start(50)

    def _on_window_changed(self, index: int) -> None:
        self._window_type = (
            WindowType.HAMMING if index == 0 else WindowType.RECTANGULAR
        )
        self._smooth_mag = None

    def _toggle_freq_scale(self) -> None:
        self._log_scale = not self._log_scale
        if self._log_scale:
            self.spec_plot.setLogMode(x=True, y=False)
            self.btn_scale.setText("频率轴: 对数")
        else:
            self.spec_plot.setLogMode(x=False, y=False)
            self.btn_scale.setText("频率轴: 线性")

    def _stop_input_stream(self) -> None:
        if self._input_stream is not None:
            self._input_stream.stop()
            self._input_stream.close()
            self._input_stream = None
            self.btn_mic.setText("麦克风")

    def _stop_output_stream(self) -> None:
        if self._output_stream is not None:
            self._output_stream.stop()
            self._output_stream.close()
            self._output_stream = None
        self._playing = False
        self._paused = False
        self.btn_play.setText("播放")
        self.btn_pause.setText("暂停")

    def _open_file(self) -> None:
        if not HAS_AUDIO:
            return
        self._stop_output_stream()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择音频", "", "Audio (*.wav *.flac *.ogg *.mp3)"
        )
        if not path:
            return
        data, fs = sf.read(path, dtype="float64")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if fs != self.SAMPLE_RATE:
            old_t = np.linspace(0, 1, len(data))
            new_len = int(len(data) * self.SAMPLE_RATE / fs)
            new_t = np.linspace(0, 1, new_len)
            data = np.interp(new_t, old_t, data)
        peak = np.max(np.abs(data)) or 1.0
        self._file_data = data / peak
        self._file_pos = 0
        self._smooth_mag = None
        self._loaded_name = Path(path).name
        self.peak_label.setText(f"已加载: {self._loaded_name}")

    def _toggle_play(self) -> None:
        if not HAS_AUDIO:
            return
        if self._file_data is None:
            self.peak_label.setText("请先打开音频文件")
            return
        if self._playing:
            self._stop_output_stream()
            self._file_pos = 0
            return

        self._stop_input_stream()
        self._paused = False
        self.btn_pause.setText("暂停")

        def callback(outdata, frames, time_info, status):  # noqa: ARG001
            if self._paused or self._file_data is None:
                outdata.fill(0)
                return

            data = self._file_data
            pos = self._file_pos
            need = frames
            parts: list[np.ndarray] = []
            while need > 0:
                if pos >= len(data):
                    pos = 0
                avail = len(data) - pos
                if avail <= 0:
                    outdata.fill(0)
                    return
                take = min(need, avail)
                parts.append(data[pos : pos + take])
                pos += take
                need -= take

            chunk = np.concatenate(parts)
            outdata[:, 0] = chunk
            self._file_pos = pos
            self._push_buffer(chunk)

        self._output_stream = sd.OutputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            blocksize=self.BLOCK_SIZE,
            callback=callback,
        )
        self._output_stream.start()
        self._playing = True
        self.btn_play.setText("停止")

    def _toggle_pause(self) -> None:
        if not self._playing:
            return
        self._paused = not self._paused
        self.btn_pause.setText("继续" if self._paused else "暂停")

    def _toggle_mic(self) -> None:
        if not HAS_AUDIO:
            return
        if self._input_stream is not None:
            self._stop_input_stream()
            return

        self._stop_output_stream()
        self._file_pos = 0
        self._smooth_mag = None

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            mono = indata[:, 0] if indata.ndim > 1 else indata.flatten()
            self._push_buffer(mono.astype(np.float64))

        self._input_stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            blocksize=self.BLOCK_SIZE,
            callback=callback,
        )
        self._input_stream.start()
        self.btn_mic.setText("停止麦克风")

    def _push_buffer(self, chunk: np.ndarray) -> None:
        n = len(chunk)
        buf = self._audio_buffer
        if n >= len(buf):
            buf[:] = chunk[-len(buf) :]
            self._write_pos = 0
            return
        end = self._write_pos + n
        if end <= len(buf):
            buf[self._write_pos : end] = chunk
        else:
            first = len(buf) - self._write_pos
            buf[self._write_pos :] = chunk[:first]
            buf[: end % len(buf)] = chunk[first:]
        self._write_pos = end % len(buf)

    def _get_display_buffer(self) -> np.ndarray:
        buf = self._audio_buffer
        if self._write_pos == 0:
            return buf[-self.FRAME_SIZE :].copy()
        return np.concatenate([buf[self._write_pos :], buf[: self._write_pos]])[
            -self.FRAME_SIZE :
        ]

    def _smooth_spectrum(self, mag: np.ndarray) -> np.ndarray:
        if self._smooth_mag is not None and len(self._smooth_mag) == len(mag):
            mag = self.SMOOTH_ALPHA * self._smooth_mag + (1.0 - self.SMOOTH_ALPHA) * mag
        self._smooth_mag = mag.copy()
        return mag

    def _refresh_plots(self) -> None:
        segment = self._get_display_buffer()
        self.wave_curve.setData(segment)

        freqs, mag, peaks = sliding_fft_frame(
            segment,
            self.SAMPLE_RATE,
            self.FRAME_SIZE,
            self._window_type,
            overlap=True,
        )
        mag = self._smooth_spectrum(mag)

        if self._log_scale:
            freqs_plot = freqs[1:]
            mag_plot = mag[1:]
        else:
            freqs_plot = freqs
            mag_plot = mag

        self.spec_curve.setData(freqs_plot, mag_plot)

        if peaks:
            txt = " | ".join(f"{f:.1f} Hz ({a:.4f})" for f, a in peaks[:3])
            prefix = f"[{self._loaded_name}] " if self._loaded_name else ""
            self.peak_label.setText(f"{prefix}主峰: {txt}")
        elif self._loaded_name:
            self.peak_label.setText(f"已加载: {self._loaded_name}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_input_stream()
        self._stop_output_stream()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    win = SpectrumAnalyzerWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

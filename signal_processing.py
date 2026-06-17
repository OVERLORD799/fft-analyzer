"""
分帧、加窗与频谱分析（使用自定义 FFT）。

处理流水线：
  原始信号 → 分帧 → 加窗 → fft_core.fft_radix2 → 幅度谱 → 主峰检测
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import numpy as np

from fft_core import dominant_frequencies, fft_magnitude_spectrum, fft_radix2


class WindowType(str, Enum):
    """支持的窗函数类型（课设要求：汉明窗 + 矩形窗）。"""
    RECTANGULAR = "rectangular"  # 分辨率高，旁瓣大
    HAMMING = "hamming"          # 旁瓣抑制好，主峰略宽


def apply_window(frame: np.ndarray, window_type: WindowType) -> np.ndarray:
    """
    对单帧施加窗函数，抑制频谱泄漏。

    汉明窗公式：w[n] = 0.54 - 0.46*cos(2πn/(N-1))
    """
    n = len(frame)
    if window_type == WindowType.RECTANGULAR:
        w = np.ones(n, dtype=np.float64)
    elif window_type == WindowType.HAMMING:
        w = np.hamming(n)
    else:
        raise ValueError(f"未知窗类型: {window_type}")
    return frame.astype(np.float64) * w


def frame_signal(
    signal: np.ndarray,
    frame_size: int,
    hop_size: Optional[int] = None,
) -> list[np.ndarray]:
    """
    将信号切分为重叠或非重叠帧。

    hop_size < frame_size 时为重叠分帧（如 hop=1024, frame=2048 → 50% 重叠）。
    """
    if hop_size is None:
        hop_size = frame_size  # 默认无重叠
    frames: list[np.ndarray] = []
    n = len(signal)
    start = 0
    while start + frame_size <= n:
        frames.append(signal[start : start + frame_size].copy())
        start += hop_size
    return frames


def analyze_frame(
    frame: np.ndarray,
    sample_rate: float,
    window_type: WindowType = WindowType.HAMMING,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """
    单帧完整分析：加窗 → FFT → 幅度谱 → 主峰频率。
    """
    windowed = apply_window(frame, window_type)
    freqs, mag = fft_magnitude_spectrum(windowed, sample_rate)
    peaks = dominant_frequencies(freqs, mag)
    return freqs, mag, peaks


def analyze_audio_file(
    path: str,
    frame_size: int = 2048,
    hop_size: Optional[int] = None,
    window_type: WindowType = WindowType.HAMMING,
) -> dict:
    """
    读取 wav 并分析中间一帧（稳态段，避开开头/结尾瞬态）。

    Returns
    -------
    dict 含 sample_rate, signal, frame, freqs, magnitude, peaks, window_type
    """
    from scipy.io import wavfile

    fs, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)  # 立体声转单声道
    data = data.astype(np.float64)
    peak = np.max(np.abs(data))
    if peak > 0:
        data /= peak  # 归一化到 [-1, 1]，便于显示与比较

    # 默认 50% 重叠分帧，取中间帧代表整段稳态
    frames = frame_signal(data, frame_size, hop_size or frame_size // 2)
    if not frames:
        raise ValueError("音频过短，无法分帧")

    mid = frames[len(frames) // 2]
    freqs, mag, peaks = analyze_frame(mid, fs, window_type)
    return {
        "sample_rate": fs,
        "signal": data,
        "frame": mid,
        "freqs": freqs,
        "magnitude": mag,
        "peaks": peaks,
        "window_type": window_type.value,
    }


def stft_magnitude(
    signal: np.ndarray,
    sample_rate: float,
    frame_size: int = 2048,
    hop_size: Optional[int] = None,
    window_type: WindowType = WindowType.HAMMING,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    简易 STFT 幅度谱（短时傅里叶变换，可用于瀑布图扩展）。

    Returns
    -------
    time_axis : 每帧起始时间 (s)
    freq_axis : 频率 bin (Hz)
    magnitude_matrix : 形状 (n_frames, n_freq_bins)
    """
    hop = hop_size or frame_size // 2
    frames = frame_signal(signal, frame_size, hop)
    if not frames:
        raise ValueError("信号过短")

    mags = []
    for fr in frames:
        w = apply_window(fr, window_type)
        _, mag = fft_magnitude_spectrum(w, sample_rate)
        mags.append(mag)

    mag_mat = np.array(mags)
    n_frames = len(frames)
    time_axis = np.arange(n_frames) * hop / sample_rate
    freqs, _ = fft_magnitude_spectrum(
        apply_window(frames[0], window_type), sample_rate
    )
    return time_axis, freqs, mag_mat


def _pad_or_tail_frame(signal: np.ndarray, frame_size: int) -> np.ndarray:
    """不足一帧时前补零（保持事件对齐在末尾），否则取末尾 frame_size 点。"""
    n = len(signal)
    if n < frame_size:
        pad = np.zeros(frame_size, dtype=np.float64)
        pad[-n:] = signal
        return pad
    return signal[-frame_size:]


def sliding_fft_frame(
    signal: np.ndarray,
    sample_rate: float,
    frame_size: int = 2048,
    window_type: WindowType = WindowType.HAMMING,
    *,
    overlap: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """
    实时频谱分析：取信号末尾 1~2 帧做 FFT。

    overlap=True 时对末尾两帧（50% 重叠）的幅度谱取平均，
    减轻帧边界切换导致的频谱跳变（课设设计提示中的滑动窗口策略）。
    """
    if not overlap:
        frame = _pad_or_tail_frame(signal, frame_size)
        return analyze_frame(frame, sample_rate, window_type)

    hop = frame_size // 2
    n = len(signal)
    if n < frame_size:
        frame = _pad_or_tail_frame(signal, frame_size)
        return analyze_frame(frame, sample_rate, window_type)

    # 末尾两帧起点：相距 hop（50% 重叠）
    starts = [n - frame_size]
    if n >= frame_size + hop:
        starts.insert(0, n - frame_size - hop)

    freqs: np.ndarray | None = None
    mags: list[np.ndarray] = []
    for start in starts:
        fr = signal[start : start + frame_size]
        windowed = apply_window(fr, window_type)
        f, m = fft_magnitude_spectrum(windowed, sample_rate)
        freqs = f
        mags.append(m)

    assert freqs is not None
    mag_avg = np.mean(mags, axis=0)  # 多帧幅度谱平均
    peaks = dominant_frequencies(freqs, mag_avg)
    return freqs, mag_avg, peaks

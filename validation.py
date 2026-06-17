"""
FFT 正确性验证：合成信号与 numpy.fft 对照。

课设规定：仅本脚本允许调用 numpy.fft，用于验证自主实现的 fft_radix2 是否正确。
测试信号：440/1000 Hz 正弦波、200 Hz 方波（检验谐波结构）。
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

# 中文字体，避免 matplotlib 中文乱码
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from fft_core import fft_radix2, zero_pad_to_power_of_2


def generate_sine(fs: float, duration: float, freq: float) -> np.ndarray:
    """生成单频正弦波 x[n] = sin(2π·freq·n/fs)。"""
    t = np.arange(int(fs * duration)) / fs
    return np.sin(2 * math.pi * freq * t)


def generate_square(fs: float, duration: float, freq: float) -> np.ndarray:
    """生成方波（基频 + 奇次谐波），用于检验 FFT 对非正弦信号的处理。"""
    t = np.arange(int(fs * duration)) / fs
    return np.sign(np.sin(2 * math.pi * freq * t))


def compare_fft(signal: np.ndarray, label: str) -> float:
    """
    对比自定义 FFT 与 numpy.fft 的结果。

    Returns
    -------
    最大相对误差（越小越好，双精度下通常 < 1e-12）
    """
    x = zero_pad_to_power_of_2(signal)
    ours = fft_radix2(x)
    ref = np.fft.fft(x)  # 仅验证脚本使用
    diff = np.max(np.abs(ours - ref))
    ref_max = np.max(np.abs(ref)) + 1e-12
    rel = diff / ref_max
    print(f"[{label}] 最大绝对误差: {diff:.2e}, 相对误差: {rel:.2e}")
    return rel


def plot_comparison(
    signal: np.ndarray,
    fs: float,
    title: str,
    out_path: str,
) -> None:
    """绘制时域波形与两种 FFT 幅度谱对比图，供报告使用。"""
    x = zero_pad_to_power_of_2(signal)
    n = len(x)
    ours = fft_radix2(x)
    ref = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, 1.0 / fs)[: n // 2]
    # 单边幅度谱：非 DC 分量乘 2
    mag_ours = np.abs(ours[: n // 2]) / n * 2
    mag_ref = np.abs(ref[: n // 2]) / n * 2
    mag_ours[0] /= 2
    mag_ref[0] /= 2

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    t = np.arange(len(signal)) / fs
    axes[0].plot(t, signal)
    axes[0].set_title(f"{title} — 时域")
    axes[0].set_xlabel("时间 (s)")
    axes[0].set_ylabel("幅度")

    axes[1].plot(freqs, mag_ours, label="自定义 FFT", alpha=0.8)
    axes[1].plot(freqs, mag_ref, "--", label="numpy.fft", alpha=0.7)
    axes[1].set_title(f"{title} — 幅度谱对比")
    axes[1].set_xlabel("频率 (Hz)")
    axes[1].set_ylabel("幅度")
    axes[1].legend()
    axes[1].set_xlim(0, fs / 2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"已保存: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FFT 验证")
    parser.add_argument("--fs", type=float, default=16000, help="采样率 Hz")
    parser.add_argument("--duration", type=float, default=1.0, help="信号时长 (s)")
    parser.add_argument("--out-dir", type=str, default="results", help="图像输出目录")
    args = parser.parse_args()

    import os

    os.makedirs(args.out_dir, exist_ok=True)
    fs = args.fs

    # 课设要求的测试用例
    tests = [
        ("sine_440", generate_sine(fs, args.duration, 440.0)),
        ("sine_1000", generate_sine(fs, args.duration, 1000.0)),
        ("square_200", generate_square(fs, args.duration, 200.0)),
    ]

    max_rel = 0.0
    for name, sig in tests:
        rel = compare_fft(sig, name)
        max_rel = max(max_rel, rel)
        plot_comparison(sig, fs, name, os.path.join(args.out_dir, f"{name}_spectrum.png"))

    if max_rel < 1e-10:
        print("\n验证通过：自定义 FFT 与 numpy.fft 一致（双精度浮点误差范围内）。")
    else:
        print(f"\n注意：最大相对误差 {max_rel:.2e}，请检查实现。")


if __name__ == "__main__":
    main()

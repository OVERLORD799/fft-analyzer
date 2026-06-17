"""
FFT 正确性验证：合成信号与 numpy.fft 对照（仅本脚本允许调用 numpy.fft）。
"""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from fft_core import fft_radix2, zero_pad_to_power_of_2


def generate_sine(fs: float, duration: float, freq: float) -> np.ndarray:
    t = np.arange(int(fs * duration)) / fs
    return np.sin(2 * math.pi * freq * t)


def generate_square(fs: float, duration: float, freq: float) -> np.ndarray:
    t = np.arange(int(fs * duration)) / fs
    return np.sign(np.sin(2 * math.pi * freq * t))


def compare_fft(signal: np.ndarray, label: str) -> float:
    """返回自定义 FFT 与 numpy.fft 的最大相对误差。"""
    x = zero_pad_to_power_of_2(signal)
    ours = fft_radix2(x)
    ref = np.fft.fft(x)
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
    x = zero_pad_to_power_of_2(signal)
    n = len(x)
    ours = fft_radix2(x)
    ref = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, 1.0 / fs)[: n // 2]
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
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    import os

    os.makedirs(args.out_dir, exist_ok=True)
    fs = args.fs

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

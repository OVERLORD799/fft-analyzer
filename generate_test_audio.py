"""
生成测试用 wav 文件（纯正弦、双音）。
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.io import wavfile


def write_sine(path: str, fs: int, freq: float, duration: float, amp: float = 0.8) -> None:
    t = np.arange(int(fs * duration)) / fs
    y = (amp * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
    wavfile.write(path, fs, y)


def write_dual_tone(path: str, fs: int, f1: float, f2: float, duration: float) -> None:
    t = np.arange(int(fs * duration)) / fs
    y = 0.5 * (np.sin(2 * math.pi * f1 * t) + np.sin(2 * math.pi * f2 * t))
    y = (y * 32767 * 0.9).astype(np.int16)
    wavfile.write(path, fs, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="audio_samples")
    args = parser.parse_args()

    import os

    os.makedirs(args.out_dir, exist_ok=True)
    fs = 16000
    write_sine(f"{args.out_dir}/A4_440Hz.wav", fs, 440.0, 2.0)
    write_sine(f"{args.out_dir}/C5_523Hz.wav", fs, 523.25, 2.0)
    write_dual_tone(f"{args.out_dir}/dual_440_880.wav", fs, 440.0, 880.0, 2.0)
    print(f"测试音频已写入 {args.out_dir}/")


if __name__ == "__main__":
    main()

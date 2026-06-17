"""
离线音频频谱分析（分帧、加窗、主峰标注），输出图像供报告使用。

用法：
  python analyze_audio.py audio_samples/A4_440Hz.wav
  python analyze_audio.py audio.wav --window rectangular --frame 2048 --out results
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from signal_processing import WindowType, analyze_audio_file


def main() -> None:
    parser = argparse.ArgumentParser(description="离线音频频谱分析")
    parser.add_argument("audio", help="wav 路径")
    parser.add_argument("--window", choices=["hamming", "rectangular"], default="hamming")
    parser.add_argument("--frame", type=int, default=2048, help="FFT 点数（帧长）")
    parser.add_argument("--out", default="results", help="图像输出目录")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wt = WindowType.HAMMING if args.window == "hamming" else WindowType.RECTANGULAR
    result = analyze_audio_file(args.audio, frame_size=args.frame, window_type=wt)

    fs = result["sample_rate"]
    t = np.arange(len(result["signal"])) / fs

    # 三行子图：时域 / 选定窗的幅度谱 / 两种窗对比
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    axes[0].plot(t, result["signal"])
    axes[0].set_title("时域波形（归一化）")
    axes[0].set_xlabel("时间 (s)")

    axes[1].plot(result["freqs"], result["magnitude"])
    axes[1].set_title(f"幅度谱（{result['window_type']} 窗, N={args.frame}）")
    axes[1].set_xlabel("频率 (Hz)")
    axes[1].set_xlim(0, fs / 2)

    peak_txt = ", ".join(f"{f:.1f} Hz" for f, _ in result["peaks"])
    axes[1].annotate(
      f"主峰: {peak_txt}",
      xy=(0.02, 0.95),
      xycoords="axes fraction",
      va="top",
    )

    # 同一帧上对比汉明窗与矩形窗（课设要求）
    from signal_processing import analyze_frame

    f_h, m_h, _ = analyze_frame(result["frame"], fs, WindowType.HAMMING)
    f_r, m_r, _ = analyze_frame(result["frame"], fs, WindowType.RECTANGULAR)
    axes[2].plot(f_h, m_h, label="汉明窗")
    axes[2].plot(f_r, m_r, alpha=0.7, label="矩形窗")
    axes[2].set_title("窗函数对比（同一帧）")
    axes[2].legend()
    axes[2].set_xlim(0, min(2000, fs / 2))  # 低频段便于观察主峰差异

    plt.tight_layout()
    base = os.path.splitext(os.path.basename(args.audio))[0]
    out_path = os.path.join(args.out, f"{base}_analysis.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"主峰 ({wt.value}): {result['peaks']}")
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()

"""
一键生成提交材料：测试音频、FFT 验证图、离线频谱分析图。

按顺序执行：
  1. generate_test_audio  → audio_samples/
  2. validation           → results/*_spectrum.png
  3. analyze_audio        → results/*_analysis.png
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="生成课设提交用测试资源与截图")
    parser.add_argument("--out-dir", default="results", help="图像输出目录")
    parser.add_argument("--audio-dir", default="audio_samples", help="测试音频目录")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.audio_dir, exist_ok=True)

    print("=== 1/3 生成测试音频 ===")
    sys.argv = ["generate_test_audio", "--out-dir", args.audio_dir]
    import generate_test_audio as gen

    gen.main()

    print("\n=== 2/3 FFT 正确性验证 ===")
    sys.argv = ["validation", "--out-dir", args.out_dir]
    import validation

    validation.main()

    print("\n=== 3/3 离线音频频谱分析 ===")
    import analyze_audio

    for name in ("A4_440Hz.wav", "dual_440_880.wav"):
        wav = os.path.join(args.audio_dir, name)
        if not os.path.isfile(wav):
            print(f"跳过（文件不存在）: {wav}")
            continue
        sys.argv = ["analyze", wav, "--out", args.out_dir]
        analyze_audio.main()

    print("\n完成。请检查以下目录：")
    print(f"  - {args.audio_dir}/  测试 wav")
    print(f"  - {args.out_dir}/    验证与分析截图")
    print("演示视频（可选）：运行 python gui.py，录屏展示播放与实时频谱。")


if __name__ == "__main__":
    main()

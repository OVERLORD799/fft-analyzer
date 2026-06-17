"""
课程设计统一入口。
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="FFT 音频频谱分析仪")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="FFT 正确性验证（对比 numpy.fft）")
    sub.add_parser("gui", help="启动实时频谱 GUI")
    gen = sub.add_parser("gen-audio", help="生成测试 wav")
    gen.add_argument("--out-dir", default="audio_samples")

    ana = sub.add_parser("analyze", help="离线音频频谱分析")
    ana.add_argument("audio")
    ana.add_argument("--window", choices=["hamming", "rectangular"], default="hamming")

    sub.add_parser("prepare", help="一键生成测试音频与实验截图（提交前）")

    args = parser.parse_args()

    if args.cmd == "validate":
        from validation import main as run

        run()
    elif args.cmd == "gui":
        from gui import main as run

        run()
    elif args.cmd == "gen-audio":
        import generate_test_audio as g

        sys.argv = ["gen", "--out-dir", args.out_dir]
        g.main()
    elif args.cmd == "analyze":
        import analyze_audio as a

        sys.argv = ["analyze", args.audio, "--window", args.window]
        a.main()
    elif args.cmd == "prepare":
        from prepare_submission import main as run

        run()


if __name__ == "__main__":
    main()

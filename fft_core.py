"""
自定义 FFT 实现（基-2 蝶形运算，Cooley-Tukey 算法）。

课程设计要求：核心频谱分析路径禁止调用 numpy.fft.fft 等现成 FFT。
验证脚本 validation.py 中可单独使用 numpy.fft 作对照。

模块职责：
  - 补零、位逆序、多级蝶形运算
  - 幅度谱计算与主峰频率检测
"""

from __future__ import annotations

import cmath
import math
from typing import Union

import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]


def next_power_of_2(n: int) -> int:
    """返回 >= n 的最小 2 的整数次幂（基-2 FFT 的前置条件）。"""
    if n <= 0:
        return 1
    p = 1
    while p < n:
        p <<= 1  # 等价于 p *= 2，逐位左移更快
    return p


def zero_pad_to_power_of_2(x: ArrayLike) -> np.ndarray:
    """
    将一维实/复信号补零至长度为 2 的整数次幂。

    补零不改变原信号频谱形状，仅提高频率分辨率 Δf = fs/N。
    """
    arr = np.asarray(x, dtype=np.complex128).ravel()
    n = len(arr)
    target = next_power_of_2(n)
    if target == n:
        return arr.copy()
    out = np.zeros(target, dtype=np.complex128)
    out[:n] = arr
    return out


def _bit_reverse_indices(n: int) -> np.ndarray:
    """
    生成长度 n（2 的幂）的位逆序索引。

    例如 n=8 时，索引 1(001) 与 4(100) 互换，这是 DIT-FFT 的第一步重排。
    """
    bits = int(math.log2(n))
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for i in range(bits):
        # 将 idx 的第 i 位移动到逆序后的对应位置
        rev |= ((idx >> i) & 1) << (bits - 1 - i)
    return rev


def fft_radix2(x: ArrayLike, inverse: bool = False) -> np.ndarray:
    """
    基-2 原位蝶形 FFT（Cooley-Tukey 时域抽取）。

    算法流程：补零 → 位逆序重排 → log2(N) 级蝶形合并 → （逆变换时）除以 N

    Parameters
    ----------
    x : 一维输入，长度将自动补零至 2^k
    inverse : True 时执行 IFFT（指数符号取反，结果除以 N）

    Returns
    -------
    复数频谱，长度 N
    """
    arr = zero_pad_to_power_of_2(x)
    n = len(arr)
    if n == 1:
        return arr.copy()

    # 快速判断是否为 2 的幂：n & (n-1) == 0
    if (n & (n - 1)) != 0:
        raise ValueError("内部错误：长度必须为 2 的幂")

    # --- 第 1 步：位逆序重排 ---
    rev = _bit_reverse_indices(n)
    X = arr[rev].copy()

    # 正变换用 -1，逆变换用 +1（旋转因子指数符号相反）
    sign = 1.0 if inverse else -1.0
    stages = int(math.log2(n))

    # --- 第 2 步：逐级蝶形运算 ---
    for stage in range(stages):
        m = 1 << (stage + 1)       # 当前级蝶形组大小
        half = m // 2                # 组内两点的间隔
        w_m = cmath.exp(sign * 2j * math.pi / m)  # 本级旋转因子步进
        for k in range(0, n, m):     # 遍历每个蝶形组起点
            w = 1.0 + 0.0j           # 组内旋转因子从 1 开始
            for j in range(half):
                # 经典蝶形：上支 = u+t，下支 = u-t
                t = w * X[k + j + half]
                u = X[k + j]
                X[k + j] = u + t
                X[k + j + half] = u - t
                w *= w_m             # 旋转因子递推，避免重复计算 sin/cos

    if inverse:
        X /= n  # IFFT 归一化
    return X


def ifft_radix2(x: ArrayLike) -> np.ndarray:
    """逆 FFT：等价于 fft_radix2(x, inverse=True)。"""
    return fft_radix2(x, inverse=True)


def fft_magnitude_spectrum(
    x: ArrayLike,
    sample_rate: float,
    *,
    single_sided: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算幅度谱与对应频率轴（Hz）。

    Parameters
    ----------
    single_sided : 为 True 时只保留 [0, fs/2] 正频率，非 DC/Nyquist 分量乘 2
                   （实信号频谱共轭对称，能量需合并到正半轴）

    Returns
    -------
    freqs, magnitude
    """
    X = fft_radix2(x)
    n = len(X)
    mag = np.abs(X) / n  # 归一化幅度
    if single_sided:
        mag = mag[: n // 2 + 1].copy()
        mag[1:-1] *= 2.0   # 除直流与 Nyquist 外，正负频率能量合并
    # fftfreq 仅生成频率坐标，不涉及 FFT 计算，课设允许使用
    freqs = np.fft.fftfreq(n, d=1.0 / sample_rate)
    if single_sided:
        freqs = freqs[: n // 2 + 1]
    return freqs, mag


def dominant_frequencies(
    freqs: np.ndarray,
    magnitude: np.ndarray,
    top_k: int = 5,
    min_freq: float = 20.0,
) -> list[tuple[float, float]]:
    """
    返回幅度最大的 top_k 个频率 (Hz, 幅度)。

    min_freq 用于过滤极低频（直流泄漏、工频干扰等）。
    """
    mask = freqs >= min_freq
    f = freqs[mask]
    m = magnitude[mask]
    if len(f) == 0:
        return []
    idx = np.argsort(m)[::-1][:top_k]
    return [(float(f[i]), float(m[i])) for i in idx]

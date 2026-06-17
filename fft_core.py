"""
自定义 FFT 实现（基-2 蝶形运算，Cooley-Tukey 算法）。

课程设计要求：核心频谱分析路径禁止调用 numpy.fft 等现成 FFT。
验证脚本 validation.py 中可单独使用 numpy.fft 作对照。
"""

from __future__ import annotations

import cmath
import math
from typing import Union

import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]


def next_power_of_2(n: int) -> int:
    """返回 >= n 的最小 2 的整数次幂。"""
    if n <= 0:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


def zero_pad_to_power_of_2(x: ArrayLike) -> np.ndarray:
    """将一维实/复信号补零至长度为 2 的整数次幂。"""
    arr = np.asarray(x, dtype=np.complex128).ravel()
    n = len(arr)
    target = next_power_of_2(n)
    if target == n:
        return arr.copy()
    out = np.zeros(target, dtype=np.complex128)
    out[:n] = arr
    return out


def _bit_reverse_indices(n: int) -> np.ndarray:
    """生成长度 n（2 的幂）的位逆序索引。"""
    bits = int(math.log2(n))
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for i in range(bits):
        rev |= ((idx >> i) & 1) << (bits - 1 - i)
    return rev


def fft_radix2(x: ArrayLike, inverse: bool = False) -> np.ndarray:
    """
    基-2 原位蝶形 FFT。

    Parameters
    ----------
    x : 一维输入，长度将自动补零至 2^k
    inverse : True 时执行 IFFT（结果除以 N）

    Returns
    -------
    复数频谱，长度 N
    """
    arr = zero_pad_to_power_of_2(x)
    n = len(arr)
    if n == 1:
        return arr.copy()

    if (n & (n - 1)) != 0:
        raise ValueError("内部错误：长度必须为 2 的幂")

    # 位逆序重排
    rev = _bit_reverse_indices(n)
    X = arr[rev].copy()

    sign = 1.0 if inverse else -1.0
    stages = int(math.log2(n))

    for stage in range(stages):
        m = 1 << (stage + 1)
        half = m // 2
        w_m = cmath.exp(sign * 2j * math.pi / m)
        for k in range(0, n, m):
            w = 1.0 + 0.0j
            for j in range(half):
                t = w * X[k + j + half]
                u = X[k + j]
                X[k + j] = u + t
                X[k + j + half] = u - t
                w *= w_m

    if inverse:
        X /= n
    return X


def ifft_radix2(x: ArrayLike) -> np.ndarray:
    """逆 FFT。"""
    return fft_radix2(x, inverse=True)


def fft_magnitude_spectrum(
    x: ArrayLike,
    sample_rate: float,
    *,
    single_sided: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算幅度谱与对应频率轴（Hz）。

    Returns
    -------
    freqs, magnitude
    """
    X = fft_radix2(x)
    n = len(X)
    mag = np.abs(X) / n
    if single_sided:
        mag = mag[: n // 2 + 1].copy()
        mag[1:-1] *= 2.0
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
    """返回幅度最大的 top_k 个频率 (Hz, 幅度)。"""
    mask = freqs >= min_freq
    f = freqs[mask]
    m = magnitude[mask]
    if len(f) == 0:
        return []
    idx = np.argsort(m)[::-1][:top_k]
    return [(float(f[i]), float(m[i])) for i in idx]

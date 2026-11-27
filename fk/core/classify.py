"""面元三分类与波面高度的一维解析极值。

规则波 η 只依赖 X，且 X 在面元上为顶点坐标的仿射函数，故可由 X 区间解析
求出 η 的上下界：wet / dry / straddle；wet 中 Z_max≤0 的走解析快路径，
其余非干面元进入窄带自适应细分。
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

TWO_PI = 2.0 * np.pi
_TWO_PI = 2.0 * math.pi


def eta_extrema(th_lo: np.ndarray, th_hi: np.ndarray, amp: float) -> tuple:
    """η = a·cosθ 在相位区间上的精确上下界。"""
    th_lo = np.asarray(th_lo, dtype=np.float64)
    th_hi = np.asarray(th_hi, dtype=np.float64)

    c_at_lo = np.cos(th_lo)
    c_at_hi = np.cos(th_hi)
    c_max = np.maximum(c_at_lo, c_at_hi)
    c_min = np.minimum(c_at_lo, c_at_hi)

    #    eps=1e-12 只用于吸收整数值的浮点误差
    eps = 1e-12
    n_lo = np.ceil((th_lo - eps) / TWO_PI)
    n_hi = np.floor((th_hi + eps) / TWO_PI)
    has_max = n_lo <= n_hi

    m_lo = np.ceil((th_lo - np.pi - eps) / TWO_PI)
    m_hi = np.floor((th_hi - np.pi + eps) / TWO_PI)
    has_min = m_lo <= m_hi

    c_max = np.where(has_max, 1.0, c_max)
    c_min = np.where(has_min, -1.0, c_min)

    c_min = np.minimum(c_min, c_max)

    return amp * c_min, amp * c_max


def eta_extrema_scalar(th_lo: float, th_hi: float, amp: float) -> tuple:
    """标量版 eta_extrema，供子面元分类使用。"""
    c_lo = math.cos(th_lo)
    c_hi = math.cos(th_hi)
    c_max = c_lo if c_lo > c_hi else c_hi
    c_min = c_hi if c_lo > c_hi else c_lo

    eps = 1e-12
    # 区间是否覆盖 cos = +1 / −1 的相位点
    if math.ceil((th_lo - eps) / _TWO_PI) <= math.floor((th_hi + eps) / _TWO_PI):
        c_max = 1.0
    if math.ceil((th_lo - math.pi - eps) / _TWO_PI) <= math.floor(
        (th_hi - math.pi + eps) / _TWO_PI
    ):
        c_min = -1.0
    if c_min > c_max:
        c_min = c_max
    return amp * c_min, amp * c_max


def masked_minmax(
    values: np.ndarray,
    valid: np.ndarray,
) -> tuple:
    big = np.inf
    filled_max = np.where(valid, values, -big)
    filled_min = np.where(valid, values, big)
    return (
        filled_min.min(axis=1),
        filled_max.max(axis=1),
    )


def classify(
    th0: float,
    k: float,
    amp: float,
    Xv: np.ndarray,
    Zv: np.ndarray,
    psize: np.ndarray,
    eps_geo: float,
) -> Dict[str, np.ndarray]:
    """向量化三分类，返回 wet/dry/straddle/analytic/band 掩码及诊断量。"""
    p_size = np.asarray(psize, dtype=np.int64)
    n_p, n_l = Xv.shape

    idx = np.arange(n_l, dtype=np.int64)[None, :]
    valid = idx < p_size[:, None]

    Xmin, Xmax = masked_minmax(np.asarray(Xv, dtype=np.float64), valid)
    Zmin, Zmax = masked_minmax(np.asarray(Zv, dtype=np.float64), valid)

    th_min = th0 - k * Xmax
    th_max = th0 - k * Xmin

    eta_min, eta_max = eta_extrema(th_min, th_max, amp)

    wet = Zmax < eta_min - eps_geo
    dry = Zmin > eta_max + eps_geo
    straddle = ~wet & ~dry

    analytic = wet & (Zmax <= 0.0)
    band = ~dry & ~analytic

    return {
        "wet": wet,
        "dry": dry,
        "straddle": straddle,
        "analytic": analytic,
        "band": band,
        "Xmin": Xmin,
        "Xmax": Xmax,
        "Zmin": Zmin,
        "Zmax": Zmax,
        "eta_min": eta_min,
        "eta_max": eta_max,
    }


def classify_cell(
    th0: float,
    k: float,
    amp: float,
    uv: np.ndarray,
    xc: float,
    ax: float,
    bx: float,
    zc: float,
    az: float,
    bz: float,
    eps_geo: float,
) -> int:
    """对单个（子）面元分类，返回 0=DRY / 1=ANALYTIC / 2=BAND。"""
    xi = uv[:, 0]
    eta = uv[:, 1]

    X = xc + ax * xi + bx * eta
    Z = zc + az * xi + bz * eta
    Xmin, Xmax = float(X.min()), float(X.max())
    Zmin, Zmax = float(Z.min()), float(Z.max())

    th_min = th0 - k * Xmax
    th_max = th0 - k * Xmin
    eta_min, eta_max = eta_extrema_scalar(th_min, th_max, amp)

    if Zmin > eta_max + eps_geo:
        return 0                        # 全干
    wet = Zmax < eta_min - eps_geo
    if wet and Zmax <= 0.0:
        return 1                        # 深浸全湿 → 解析
    return 2                            # 其余 → 窄带


DRY = 0
ANALYTIC = 1
BAND = 2


__all__ = [
    "TWO_PI",
    "eta_extrema",
    "eta_extrema_scalar",
    "masked_minmax",
    "classify",
    "classify_cell",
    "DRY",
    "ANALYTIC",
    "BAND",
]

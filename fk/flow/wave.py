"""规则单向波运动学（无限水深、线性理论）。

    η = a·cos(ωt-kX+ε)，p_dyn = ρga·e^{kZ}·cos(ωt-kX+ε)
    k = 2π/λ，ω = sqrt(gk)；a、λ、ε、ρ、g 必须与运动求解器一致。

物体系中压力写成复指数 p_dyn = Re{C·exp(q·r_B)}，q = k·u_z - i·k·u_x。
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from ..types import FlowField


def wave_number(wavelength: float) -> float:
    """波数 k = 2π/λ [rad/m]。"""
    return 2.0 * math.pi / wavelength


def dispersion_omega(k: float, g: float) -> float:
    """无限水深色散关系 ω = sqrt(g·k) [rad/s]。"""
    return math.sqrt(g * k)


def wave_period(omega: float) -> float:
    """周期 T = 2π/ω [s]。"""
    return 2.0 * math.pi / omega


def surface_elevation(flow: FlowField, t: float, X: float) -> float:
    """波面 elevation η(X,t) = a·cos(ωt − kX + ε) [m]。"""
    theta = flow.omega * t + flow.phase - flow.k * X
    return flow.amplitude * math.cos(theta)


def dynamic_pressure(flow: FlowField, t: float, X: float, Z: float) -> float:
    """入射波动压力 p_dyn = ρ·g·a·exp(kZ)·cos(ωt − kX + ε) [Pa]。"""
    theta = flow.omega * t + flow.phase - flow.k * X
    return flow.rho * flow.g * flow.amplitude * math.exp(flow.k * Z) * math.cos(theta)


def complex_state(
    flow: FlowField,
    t: float,
    r_GB: np.ndarray,
    u_x: np.ndarray,
    u_z: np.ndarray,
) -> Tuple[float, float, complex, np.ndarray]:
    """计算一步所需的复指数系数。

    Args:
        flow: 流场参数
        t:    当前时刻 [s]
        r_GB: 物体系原点在全局系的位置 (3,)，即 r_GB = r_ref_G − R_BG·r_ref_B
        u_x:  全局 X 轴在物体系中的方向（= R_BG^T·e_x）
        u_z:  全局 Z 轴在物体系中的方向（= R_BG^T·e_z）

    Returns:
        (k, th0, C, q)
            k   波数 [rad/m]
            th0 相位基准 θ0 = ωt + ε − k·r_GB,x（先减参考点，避免大数相消）
            C   复幅值 ρga·exp(k·r_GB,z)·exp(i·th0)
            q   复波矢 k·u_z − i·k·u_x（3 维复向量）
    """
    k = flow.k
    th0 = flow.omega * t + flow.phase - k * float(r_GB[0])

    C = (
        flow.rho
        * flow.g
        * flow.amplitude
        * math.exp(k * float(r_GB[2]))
        * complex(math.cos(th0), math.sin(th0))
    )

    q = k * np.asarray(u_z, dtype=np.float64) - 1j * k * np.asarray(u_x, dtype=np.float64)

    return k, th0, C, q


__all__ = [
    "wave_number",
    "dispersion_omega",
    "wave_period",
    "surface_elevation",
    "dynamic_pressure",
    "complex_state",
]

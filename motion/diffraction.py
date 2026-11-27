"""波浪广义速度与加速度（相对运动近似的驱动项）。

与 F-K 同一套无限水深线性理论：
    η = a·cos(ωt−kX+ε)，p_dyn = ρga·e^{kZ}·cos(ωt−kX+ε)
    v_w = [v_z, ∂v_z/∂X]，a_w = [a_z, ∂a_z/∂X]。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fk.types import FlowField, Status

from .types import MotionError


def wave_generalized_velocity(flow: FlowField, t: float, r_G: Any) -> np.ndarray:
    """返回形心处的波浪广义速度 [v_z, ∂v_z/∂X]；a=0 时全零。"""
    amp = float(flow.amplitude)
    if amp == 0.0:
        return np.zeros(2, dtype=np.float64)

    pos = np.asarray(r_G, dtype=np.float64).reshape(-1)
    if pos.size != 3:
        raise MotionError(Status.E_CONFIG, f"r_G 必须是 3 个分量，收到 {pos.size}")

    k = float(flow.k)
    omega = float(flow.omega)
    phase = omega * float(t) + float(flow.phase) - k * float(pos[0])
    decay = amp * math.exp(k * float(pos[2]))
    v_z = -omega * decay * math.sin(phase)
    v_theta = omega * k * decay * math.cos(phase)
    return np.array([v_z, v_theta], dtype=np.float64)


def wave_generalized_acceleration(flow: FlowField, t: float, r_G: Any) -> np.ndarray:
    """返回形心处的波浪广义加速度 [a_z, α_y]；a=0 时全零。"""
    amp = float(flow.amplitude)
    if amp == 0.0:
        return np.zeros(2, dtype=np.float64)

    pos = np.asarray(r_G, dtype=np.float64).reshape(-1)
    if pos.size != 3:
        raise MotionError(Status.E_CONFIG, f"r_G 必须是 3 个分量，收到 {pos.size}")

    k = float(flow.k)
    omega = float(flow.omega)
    phase = omega * float(t) + float(flow.phase) - k * float(pos[0])
    decay = amp * math.exp(k * float(pos[2]))
    scale = omega * omega * decay

    a_z = -scale * math.cos(phase)
    alpha_y = -scale * k * math.sin(phase)
    return np.array([a_z, alpha_y], dtype=np.float64)


__all__ = ["wave_generalized_velocity", "wave_generalized_acceleration"]

"""结果组装：物体系累加后旋转到全局系，并计算诊断量。"""

from __future__ import annotations

import numpy as np


def to_global(R: np.ndarray, vec_B: np.ndarray) -> np.ndarray:
    """物体系矢量 → 全局系矢量：v_G = R_BG·v_B。"""
    return np.asarray(R, dtype=np.float64) @ np.asarray(vec_B, dtype=np.float64)


def wetted_volume(F_buoy_z_G: float, rho: float, g: float) -> float:
    denom = float(rho) * float(g)
    if denom <= 0.0:
        return 0.0
    return float(F_buoy_z_G) / denom


def is_finite(*arrays: np.ndarray) -> bool:
    for a in arrays:
        if not np.all(np.isfinite(np.asarray(a, dtype=np.float64))):
            return False
    return True


__all__ = ["to_global", "wetted_volume", "is_finite"]

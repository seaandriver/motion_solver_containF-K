"""固定步长 RK4（每个 stage 调一次 F-K，F-K 无内部状态、可重复调用）。"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .dynamics import RHS, rhs
from .types import MotionCase


def rk4_step(
    t: float,
    y: Any,
    dt: float,
    case: MotionCase,
    lhs_inv: np.ndarray,
    f0: Optional[RHS] = None,
) -> np.ndarray:
    """RK4 推进一步：y_{n+1} = y_n + dt/6·(k1+2k2+2k3+k4)。

    f0 为步首已算好的右端，可省一次 F-K 调用。
    """
    vec = np.asarray(y, dtype=np.float64).reshape(-1)
    half = 0.5 * float(dt)

    k1 = (f0.ydot if f0 is not None else rhs(t, vec, case, lhs_inv).ydot)
    k2 = rhs(t + half, vec + half * k1, case, lhs_inv).ydot
    k3 = rhs(t + half, vec + half * k2, case, lhs_inv).ydot
    k4 = rhs(t + dt, vec + dt * k3, case, lhs_inv).ydot
    return vec + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


__all__ = ["rk4_step"]

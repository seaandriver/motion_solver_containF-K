"""质量特性：体积、形心、质量与绕形心的惯性张量。

以原点为锥顶做有符号四面体分解，再按平行轴定理搬到形心。
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..types import FKError, Status


def mass_properties(
    verts: np.ndarray,
    polys: Sequence[Sequence[int]],
    density: float,
) -> Dict[str, object]:
    """计算均质物体的质量特性。"""
    volume = 0.0
    m1 = np.zeros(3, dtype=np.float64)      # ∫ r dV
    m2 = np.zeros((3, 3), dtype=np.float64)  # ∫ r_i r_j dV

    for poly in polys:
        p0 = verts[poly[0]]
        for k in range(1, len(poly) - 1):
            a = verts[poly[k]]
            b = verts[poly[k + 1]]

            v_tet = float(np.dot(a, np.cross(b, p0))) / 6.0
            s = a + b + p0

            volume += v_tet
            m1 += v_tet * (s / 4.0)
            m2 += (v_tet / 20.0) * (
                np.outer(a, a) + np.outer(b, b) + np.outer(p0, p0) + np.outer(s, s)
            )

    if not np.isfinite(volume) or volume <= 0.0:
        raise FKError(
            Status.E_MESH,
            f"体积非正（V = {volume:.6e}），网格可能开口、朝向不一致或严重退化",
        )

    centroid = m1 / volume
    if not np.all(np.isfinite(centroid)):
        raise FKError(Status.E_MESH, "体积形心含 NaN/Inf")

    m2_cg = m2 - volume * np.outer(centroid, centroid)

    trace = float(np.trace(m2_cg))
    inertia = density * (trace * np.eye(3) - m2_cg)

    return {
        "volume": float(volume),
        "centroid": centroid,
        "inertia": inertia,
        "mass": float(density * volume),
        "second_moment": m2_cg,
    }


__all__ = ["mass_properties"]

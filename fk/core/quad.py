"""求积工具：多边形矩、三角形 Gauss 规则、凸多边形裁剪。"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def poly_moments(uv: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """凸多边形在局部坐标下的 0/1/2 阶矩：A, Sξ, Sη, Sξξ, Sξη, Sηη。"""
    p = np.asarray(uv, dtype=np.float64)
    x0, y0 = float(p[0, 0]), float(p[0, 1])

    A = 0.0
    Sx = 0.0
    Sy = 0.0
    Sxx = 0.0
    Sxy = 0.0
    Syy = 0.0

    for k in range(1, p.shape[0] - 1):
        u1 = float(p[k, 0]) - x0
        v1 = float(p[k, 1]) - y0
        u2 = float(p[k + 1, 0]) - x0
        v2 = float(p[k + 1, 1]) - y0

        ta = 0.5 * (u1 * v2 - u2 * v1)                       # 面积
        tu = ta * (u1 + u2) / 3.0                            # ∬u
        tv = ta * (v1 + v2) / 3.0                            # ∬v
        tuu = ta * (u1 * u1 + u1 * u2 + u2 * u2) / 6.0       # ∬u²
        tvv = ta * (v1 * v1 + v1 * v2 + v2 * v2) / 6.0       # ∬v²
        tuv = ta * (2.0 * u1 * v1 + 2.0 * u2 * v2 + u1 * v2 + u2 * v1) / 12.0

        A += ta
        Sx += x0 * ta + tu
        Sy += y0 * ta + tv
        Sxx += x0 * x0 * ta + 2.0 * x0 * tu + tuu
        Sxy += x0 * y0 * ta + x0 * tv + y0 * tu + tuv
        Syy += y0 * y0 * ta + 2.0 * y0 * tv + tvv

    return A, Sx, Sy, Sxx, Sxy, Syy


def _gauss7() -> Tuple[np.ndarray, np.ndarray]:
    """7 点、代数精度 5 的对称三角形规则（Dunavant）。"""
    a1, b1 = 0.0597158717897698, 0.4701420641051151
    a2, b2 = 0.7974269853530873, 0.1012865073234563
    w0 = 0.225
    w1 = 0.1323941527885062
    w2 = 0.1259391805448272
    bary = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [a1, b1, b1],
            [b1, a1, b1],
            [b1, b1, a1],
            [a2, b2, b2],
            [b2, a2, b2],
            [b2, b2, a2],
        ],
        dtype=np.float64,
    )
    w = np.array([w0, w1, w1, w1, w2, w2, w2], dtype=np.float64)
    return bary, w


def _gauss3() -> Tuple[np.ndarray, np.ndarray]:
    """3 点、代数精度 2 的对称三角形规则（1/6 点循环）。"""
    bary = np.array(
        [
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ],
        dtype=np.float64,
    )
    w = np.full(3, 1.0 / 3.0, dtype=np.float64)
    return bary, w


def gauss_triangle(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """返回三角形求积规则 (bary (K,3), w (K,))，Σw=1。"""
    if int(order) >= 7:
        return _gauss7()
    return _gauss3()


def triangle_area(uv: np.ndarray) -> float:
    a = uv[1] - uv[0]
    b = uv[2] - uv[0]
    return 0.5 * abs(float(a[0] * b[1] - a[1] * b[0]))


def clip_polygon(
    uv: np.ndarray,
    g: np.ndarray,
    tol: float = 0.0,
) -> Optional[np.ndarray]:
    """按半平面 g≤0 用 Sutherland-Hodgman 裁剪凸多边形。"""
    p = np.asarray(uv, dtype=np.float64)
    gv = np.asarray(g, dtype=np.float64)
    n = p.shape[0]

    out: List[np.ndarray] = []
    for i in range(n):
        j = (i + 1) % n
        gi = float(gv[i])
        gj = float(gv[j])
        inside_i = gi <= tol
        inside_j = gj <= tol

        if inside_i:
            out.append(p[i])

        if inside_i != inside_j:
            denom = gi - gj
            if denom != 0.0:
                t = gi / denom
                out.append(p[i] + t * (p[j] - p[i]))

    if len(out) < 3:
        return None

    poly = np.asarray(out, dtype=np.float64)
    keep = [0]
    scale = float(np.max(np.linalg.norm(poly, axis=1))) if poly.size else 1.0
    eps = 1e-14 * max(1.0, scale)
    for i in range(1, poly.shape[0]):
        if float(np.linalg.norm(poly[i] - poly[keep[-1]])) > eps:
            keep.append(i)
    if len(keep) >= 2 and float(np.linalg.norm(poly[keep[0]] - poly[keep[-1]])) <= eps:
        keep.pop()
    poly = poly[keep]
    if poly.shape[0] < 3:
        return None
    return poly


def fan_triangles(poly: np.ndarray) -> List[np.ndarray]:
    """凸多边形扇形三角化，返回若干 (3,2) 三角形。"""
    p = np.asarray(poly, dtype=np.float64)
    return [p[[0, k, k + 1]] for k in range(1, p.shape[0] - 1)]


__all__ = [
    "poly_moments",
    "gauss_triangle",
    "triangle_area",
    "clip_polygon",
    "fan_triangles",
]

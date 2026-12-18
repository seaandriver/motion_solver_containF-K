"""解析积分核：动压与浮力的面元解析积分。

J(α,β) = ∬ exp(αξ+βη) dξdη；F = -n·P，
M = -[(cref×n)·P + (e1×n)·Pξ + (e2×n)·Pη]。
|α|、|β| 很小时改用 Taylor + 多项式矩，避免除小量放大误差。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .quad import poly_moments

# Taylor 展开的启用阈值：max(|α|,|β|)·R_panel < TAYLOR_LIMIT
TAYLOR_LIMIT = 1e-3

# |s|<0.1 用级数，避免指数公式在小 s 处的相消误差
SERIES_LIMIT = 0.1
SERIES_TERMS = 12


def F_and_dF(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """F(s) = (e^s-1)/s，F'(s) = (s·e^s-e^s+1)/s²；小 |s| 用级数。"""
    s = np.asarray(s, dtype=np.complex128)
    small = np.abs(s) < SERIES_LIMIT

    F = np.empty_like(s)
    dF = np.empty_like(s)

    if np.any(small):
        ss = s[small]
        term = np.ones_like(ss)
        f_val = np.ones_like(ss)          # n=0: term/(0+1) = 1
        d_val = np.full_like(ss, 0.5)     # n=0: term/(0+2) = 1/2
        for n in range(1, SERIES_TERMS + 1):
            term = term * ss / n          # term_n = s^n/n!
            f_val += term / (n + 1)
            d_val += term / (n + 2)
        F[small] = f_val
        dF[small] = d_val

    big = ~small
    if np.any(big):
        sb = s[big]
        es = np.exp(sb)
        F[big] = (es - 1.0) / sb
        dF[big] = (sb * es - es + 1.0) / (sb * sb)

    return F, dF


def J_and_grad(alpha: complex, beta: complex, uv: np.ndarray) -> Tuple[complex, complex, complex]:
    """返回 (J, ∂J/∂α, ∂J/∂β)。"""
    p = np.asarray(uv, dtype=np.float64)
    nxt = np.roll(p, -1, axis=0)

    xi0 = p[:, 0]
    eta0 = p[:, 1]
    dxi = nxt[:, 0] - xi0
    deta = nxt[:, 1] - eta0

    gamma0 = alpha * xi0 + beta * eta0
    s = alpha * dxi + beta * deta
    F, dF = F_and_dF(s)

    if abs(beta) >= abs(alpha):
        w = -(dxi / beta) * np.exp(gamma0)
        J = np.sum(w * F)
        dJda = np.sum(w * (xi0 * F + dxi * dF))
        dJdb = np.sum(
            dxi * np.exp(gamma0) * (F / (beta * beta) - eta0 * F / beta - deta * dF / beta)
        )
    else:
        w = (deta / alpha) * np.exp(gamma0)
        J = np.sum(w * F)
        dJda = np.sum(
            deta * np.exp(gamma0) * (-F / (alpha * alpha) + xi0 * F / alpha + dxi * dF / alpha)
        )
        dJdb = np.sum(w * (eta0 * F + deta * dF))

    return complex(J), complex(dJda), complex(dJdb)


def J_and_grad_panel(
    alpha: complex,
    beta: complex,
    uv: np.ndarray,
    r_panel: float,
    moments: Optional[Tuple[float, float, float, float, float, float]] = None,
) -> Tuple[complex, complex, complex]:
    """返回 (J, ∂J/∂α, ∂J/∂β)；小 |α|,|β| 时用二阶 Taylor 避免除小量。"""
    scale = max(abs(alpha), abs(beta)) * max(float(r_panel), 1e-30)
    if scale < TAYLOR_LIMIT:
        mom = moments if moments is not None else poly_moments(uv)
        A, Sx, Sy, Sxx, Sxy, Syy = mom
        J = (
            A
            + alpha * Sx
            + beta * Sy
            + 0.5 * (alpha * alpha * Sxx + 2.0 * alpha * beta * Sxy + beta * beta * Syy)
        )
        dJda = Sx + alpha * Sxx + beta * Sxy
        dJdb = Sy + alpha * Sxy + beta * Syy
        return complex(J), complex(dJda), complex(dJdb)

    return J_and_grad(alpha, beta, uv)


def moment_arms(
    n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    cref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """预计算力矩公式里的三个常矢量：cref×n、e1×n、e2×n。

    它们只与根面元有关，细分时不变，所以每个根面元算一次即可
    （``np.cross`` 对小数组开销很大，放在热路径里会拖慢整个自适应循环）。
    """
    return np.cross(cref, n), np.cross(e1, n), np.cross(e2, n)


def force_moment_cached(
    n: np.ndarray,
    arms: Tuple[np.ndarray, np.ndarray, np.ndarray],
    P: float,
    Pxi: float,
    Peta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """用预计算的力矩臂组装 F 与 M（公式与 :func:`force_moment` 相同）。"""
    crefxn, e1xn, e2xn = arms
    F = -n * P
    M = -(crefxn * P + e1xn * Pxi + e2xn * Peta)
    return F, M


def force_moment(
    n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    cref: np.ndarray,
    P: float,
    Pxi: float,
    Peta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """由三个压力积分量 P、Pξ、Pη 组装 F 与 M。"""
    return force_moment_cached(n, moment_arms(n, e1, e2, cref), P, Pxi, Peta)


def panel_dyn(
    n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    cref: np.ndarray,
    lead: complex,
    J: complex,
    dJda: complex,
    dJdb: complex,
    arms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """动压单面元积分，lead = C·e^γ；arms 可省去叉乘。"""
    P = float(np.real(lead * J))
    Pxi = float(np.real(lead * dJda))
    Peta = float(np.real(lead * dJdb))
    if arms is None:
        return force_moment(n, e1, e2, cref, P, Pxi, Peta)
    return force_moment_cached(n, arms, P, Pxi, Peta)


def panel_buoy(
    n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    cref: np.ndarray,
    mom: Tuple[float, float, float, float, float, float],
    Zc: float,
    uz_e1: float,
    uz_e2: float,
    rho_g: float,
    w0: float,
    wxi: float,
    weta: float,
    arms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """浮力单面元解析积分：w0/wxi/weta 非零时为瞬时浮力 p_h=ρg(η-Z)；全 0 时为计算浮力 p=-ρgZ。"""
    A, Sx, Sy, Sxx, Sxy, Syy = mom

    P = rho_g * (w0 - Zc * A - uz_e1 * Sx - uz_e2 * Sy)
    Pxi = rho_g * (wxi - Zc * Sx - uz_e1 * Sxx - uz_e2 * Sxy)
    Peta = rho_g * (weta - Zc * Sy - uz_e1 * Sxy - uz_e2 * Syy)

    if arms is None:
        return force_moment(n, e1, e2, cref, P, Pxi, Peta)
    return force_moment_cached(n, arms, P, Pxi, Peta)


__all__ = [
    "TAYLOR_LIMIT",
    "SERIES_LIMIT",
    "SERIES_TERMS",
    "F_and_dF",
    "J_and_grad",
    "J_and_grad_panel",
    "moment_arms",
    "force_moment",
    "force_moment_cached",
    "panel_dyn",
    "panel_buoy",
]

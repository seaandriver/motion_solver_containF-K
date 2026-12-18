"""窄带自适应积分。

每个窄带根面元逐层细分：全干丢弃、深浸走解析、其余走数值叶子；
相邻两层的力/力矩相对变化小于 rel_tol 或达到 max_level 时停止。
子面元共享父面元的 c/e1/e2，只更新局部坐标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..types import FKOptions
from .analytic import (
    J_and_grad_panel,
    force_moment_cached,
    moment_arms,
    panel_buoy,
    panel_dyn,
)
from .classify import ANALYTIC, BAND, DRY, classify_cell
from .quad import clip_polygon, fan_triangles, gauss_triangle, poly_moments


@dataclass
class PanelContext:
    """一个窄带根面元的预计算量（子面元共用）。

    动压复指数每根面元只算一次：alpha=q·e1、beta=q·e2、gamma=q·c；
    X/Z 为局部坐标 (ξ,η) 的仿射函数。
    """

    n: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    c: np.ndarray
    cref: np.ndarray
    uv: np.ndarray
    area: float
    r_panel: float
    eps_geo: float

    alpha: complex
    beta: complex
    gamma: complex
    lead: complex

    alpha_h: complex
    beta_h: complex
    Ch: complex

    xc: float
    ax: float
    bx: float
    zc: float
    az: float
    bz: float
    uz_e1: float
    uz_e2: float

    th: float
    k: float
    amp: float
    rho_g: float

    floor_F: float
    floor_M: float

    arms: Tuple[np.ndarray, np.ndarray, np.ndarray] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.arms is None:
            self.arms = moment_arms(self.n, self.e1, self.e2, self.cref)


def split4(uv: np.ndarray) -> List[np.ndarray]:
    """把四边形/三角形分成 4 个相似子面元。"""
    p = np.asarray(uv, dtype=np.float64)

    if p.shape[0] == 4:
        m01 = 0.5 * (p[0] + p[1])
        m12 = 0.5 * (p[1] + p[2])
        m23 = 0.5 * (p[2] + p[3])
        m30 = 0.5 * (p[3] + p[0])
        ctr = 0.25 * (p[0] + p[1] + p[2] + p[3])
        return [
            np.array([p[0], m01, ctr, m30]),
            np.array([m01, p[1], m12, ctr]),
            np.array([ctr, m12, p[2], m23]),
            np.array([m30, ctr, m23, p[3]]),
        ]

    m01 = 0.5 * (p[0] + p[1])
    m12 = 0.5 * (p[1] + p[2])
    m20 = 0.5 * (p[2] + p[0])
    return [
        np.array([p[0], m01, m20]),
        np.array([m01, p[1], m12]),
        np.array([m20, m12, p[2]]),
        np.array([m01, m12, m20]),
    ]


def frame_origin_z(ctx: "PanelContext") -> float:
    """根面元局部坐标系原点的全局 Z。

    关键点：``poly_moments`` 返回的 (A, Sξ, …) 是**相对根面元局部坐标系原点**的矩，
    而不是相对子面元形心的矩。因此浮力公式里的 ``Zc`` 必须始终取根面元原点处的 Z
    （= ctx.zc），不能换成子面元的形心 Z —— 否则 az·(ξc·A)、bz·(ηc·A) 会被重复计入。
    """
    return ctx.zc


def analytic_cell(
    ctx: PanelContext,
    uv: np.ndarray,
    moments: Optional[Tuple[float, float, float, float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """深浸全湿单元的解析积分（瞬时浮力与计算浮力一起算）。"""
    mom = moments if moments is not None else poly_moments(uv)
    r_panel = float(np.sqrt(max(mom[0], 1e-300)))

    J, dJda, dJdb = J_and_grad_panel(ctx.alpha, ctx.beta, uv, r_panel, moments=mom)
    F_dyn, M_dyn = panel_dyn(
        ctx.n, ctx.e1, ctx.e2, ctx.cref, ctx.lead, J, dJda, dJdb, arms=ctx.arms
    )

    if ctx.amp > 0.0:
        Jh, dJhda, dJhdb = J_and_grad_panel(
            ctx.alpha_h, ctx.beta_h, uv, r_panel, moments=mom
        )
        w0 = ctx.amp * float(np.real(ctx.Ch * Jh))
        wxi = ctx.amp * float(np.real(ctx.Ch * dJhda))
        weta = ctx.amp * float(np.real(ctx.Ch * dJhdb))
    else:
        w0 = wxi = weta = 0.0

    F_buoy, M_buoy = panel_buoy(
        ctx.n,
        ctx.e1,
        ctx.e2,
        ctx.cref,
        mom,
        frame_origin_z(ctx),
        ctx.uz_e1,
        ctx.uz_e2,
        ctx.rho_g,
        w0,
        wxi,
        weta,
        arms=ctx.arms,
    )

    if ctx.amp > 0.0:
        F_buoy_calc, M_buoy_calc = panel_buoy(
            ctx.n,
            ctx.e1,
            ctx.e2,
            ctx.cref,
            mom,
            frame_origin_z(ctx),
            ctx.uz_e1,
            ctx.uz_e2,
            ctx.rho_g,
            0.0,
            0.0,
            0.0,
            arms=ctx.arms,
        )
    else:
        F_buoy_calc, M_buoy_calc = F_buoy, M_buoy

    return F_dyn, M_dyn, F_buoy, M_buoy, F_buoy_calc, M_buoy_calc, float(mom[0])


def numeric_leaf(
    ctx: PanelContext,
    uv: np.ndarray,
    order: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """窄带数值叶子：线性化自由面裁剪 + 三角形 Gauss 积分。

    线性化只用于裁剪，压力仍用精确 η 与 Z 计算。
    """
    p = np.asarray(uv, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)

    X = ctx.xc + ctx.ax * p[:, 0] + ctx.bx * p[:, 1]
    Z = ctx.zc + ctx.az * p[:, 0] + ctx.bz * p[:, 1]

    #    η = a·cos(θ0 − kX)，故 η'(X) = a·k·sin(θ0 − kX)
    cen = p.mean(axis=0)
    Xc = ctx.xc + ctx.ax * float(cen[0]) + ctx.bx * float(cen[1])
    theta_c = ctx.th - ctx.k * Xc
    eta_c = ctx.amp * float(np.cos(theta_c))
    slope = ctx.amp * ctx.k * float(np.sin(theta_c))

    g = Z - (eta_c + slope * (X - Xc))

    if np.all(g <= 0.0):
        poly = p
    else:
        clipped = clip_polygon(p, g)
        if clipped is None:
            return (zero.copy(), zero.copy(), zero.copy(), zero.copy(),
                    zero.copy(), zero.copy(), 0.0)
        poly = clipped

    bary, gw = gauss_triangle(order)
    tris = fan_triangles(poly)
    if not tris:
        return (zero.copy(), zero.copy(), zero.copy(), zero.copy(),
                zero.copy(), zero.copy(), 0.0)

    tri_arr = np.asarray(tris, dtype=np.float64)            # (M,3,2)
    e1v = tri_arr[:, 1] - tri_arr[:, 0]
    e2v = tri_arr[:, 2] - tri_arr[:, 0]
    areas = 0.5 * np.abs(e1v[:, 0] * e2v[:, 1] - e1v[:, 1] * e2v[:, 0])
    keep = areas > 0.0
    if not np.any(keep):
        return (zero.copy(), zero.copy(), zero.copy(), zero.copy(),
                zero.copy(), zero.copy(), 0.0)
    tri_arr = tri_arr[keep]
    areas = areas[keep]

    pts = np.matmul(bary[None, :, :], tri_arr)              # (M,K,2)
    xi = pts[:, :, 0]
    eta = pts[:, :, 1]
    w = gw[None, :] * areas[:, None]                        # (M,K)

    Xg = ctx.xc + ctx.ax * xi + ctx.bx * eta
    Zg = ctx.zc + ctx.az * xi + ctx.bz * eta
    theta = ctx.th - ctx.k * Xg
    cos_t = np.cos(theta)

    if ctx.amp > 0.0:
        p_dyn = ctx.rho_g * ctx.amp * np.exp(ctx.k * Zg) * cos_t
    else:
        p_dyn = np.zeros_like(Zg)
    p_h = ctx.rho_g * (ctx.amp * cos_t - Zg)
    p_h_calc = -ctx.rho_g * Zg

    P_dyn = float(np.sum(w * p_dyn))
    Pxi_dyn = float(np.sum(w * p_dyn * xi))
    Peta_dyn = float(np.sum(w * p_dyn * eta))

    P_h = float(np.sum(w * p_h))
    Pxi_h = float(np.sum(w * p_h * xi))
    Peta_h = float(np.sum(w * p_h * eta))

    P_h_calc = float(np.sum(w * p_h_calc))
    Pxi_h_calc = float(np.sum(w * p_h_calc * xi))
    Peta_h_calc = float(np.sum(w * p_h_calc * eta))

    area = float(np.sum(w))

    F_dyn, M_dyn = force_moment_cached(
        ctx.n, ctx.arms, P_dyn, Pxi_dyn, Peta_dyn
    )
    F_buoy, M_buoy = force_moment_cached(ctx.n, ctx.arms, P_h, Pxi_h, Peta_h)
    F_buoy_calc, M_buoy_calc = force_moment_cached(
        ctx.n, ctx.arms, P_h_calc, Pxi_h_calc, Peta_h_calc
    )
    return F_dyn, M_dyn, F_buoy, M_buoy, F_buoy_calc, M_buoy_calc, area


def relative_change(
    new: np.ndarray,
    old: np.ndarray,
    floor_F: float,
    floor_M: float,
) -> float:
    """两组 6 个矢量的最大相对变化；分母带 floor 防止除零放大。"""
    worst = 0.0
    for k, floor in (
        (0, floor_F),
        (1, floor_M),
        (2, floor_F),
        (3, floor_M),
        (4, floor_F),
        (5, floor_M),
    ):
        a = float(np.linalg.norm(new[k]))
        b = float(np.linalg.norm(old[k]))
        d = float(np.linalg.norm(new[k] - old[k]))
        denom = max(a, b, floor)
        if denom > 0.0:
            worst = max(worst, d / denom)
    return worst


@dataclass
class BandResult:
    F_dyn: np.ndarray
    M_dyn: np.ndarray
    F_buoy: np.ndarray
    M_buoy: np.ndarray
    F_buoy_calc: np.ndarray
    M_buoy_calc: np.ndarray
    area: float = 0.0
    n_analytic: int = 0
    n_gauss: int = 0
    max_level: int = 0
    converged: bool = False
    rel_error: float = 0.0
    leaves: List[Dict[str, object]] = field(default_factory=list)


def integrate_band(
    ctx: PanelContext,
    opt: FKOptions,
    want_leaves: bool = False,
) -> BandResult:
    """对一个窄带根面元逐层细分。"""
    cells: List[np.ndarray] = [np.asarray(ctx.uv, dtype=np.float64)]

    # 深浸贡献只累加一次
    deep = np.zeros((6, 3), dtype=np.float64)
    deep_area = 0.0
    deep_leaves: List[Dict[str, object]] = []
    n_analytic_total = 0

    prev: Optional[np.ndarray] = None
    level = 0
    rel_error = 0.0
    converged = False

    total = deep.copy()
    area = deep_area
    n_gauss = 0
    leaves_cur: List[Dict[str, object]] = []

    while True:
        total = deep.copy()
        area = deep_area
        n_gauss = 0
        leaves_cur = [] if want_leaves else []
        classified: List[Tuple[np.ndarray, int]] = []

        for uv in cells:
            cls = classify_cell(
                ctx.th,
                ctx.k,
                ctx.amp,
                uv,
                ctx.xc,
                ctx.ax,
                ctx.bx,
                ctx.zc,
                ctx.az,
                ctx.bz,
                ctx.eps_geo,
            )
            classified.append((uv, cls))
            if cls == DRY:
                continue

            if cls == ANALYTIC:
                fd, md, fb, mb, fbc, mbc, a_wet = analytic_cell(ctx, uv)
                # 深浸后不再细分，避免后续层重复计
                deep[0] += fd
                deep[1] += md
                deep[2] += fb
                deep[3] += mb
                deep[4] += fbc
                deep[5] += mbc
                deep_area += a_wet
                n_analytic_total += 1
                if want_leaves:
                    deep_leaves.append({"kind": "analytic", "uv": uv})
            else:
                fd, md, fb, mb, fbc, mbc, a_wet = numeric_leaf(
                    ctx, uv, opt.gauss_order
                )
                n_gauss += 1
                if want_leaves:
                    leaves_cur.append({"kind": "gauss", "uv": uv})

            total[0] += fd
            total[1] += md
            total[2] += fb
            total[3] += mb
            total[4] += fbc
            total[5] += mbc
            area += a_wet

        if level >= 1 and prev is not None:
            rel_error = relative_change(total, prev, ctx.floor_F, ctx.floor_M)
            if rel_error < opt.rel_tol:
                converged = True
                break

        if level >= int(opt.max_level):
            break

        children: List[np.ndarray] = []
        for uv, cls in classified:
            if cls == BAND:
                children.extend(split4(uv))
        if not children:
            converged = True
            break

        cells = children
        prev = total
        level += 1

    return BandResult(
        F_dyn=total[0].copy(),
        M_dyn=total[1].copy(),
        F_buoy=total[2].copy(),
        M_buoy=total[3].copy(),
        F_buoy_calc=total[4].copy(),
        M_buoy_calc=total[5].copy(),
        area=area,
        n_analytic=n_analytic_total,
        n_gauss=n_gauss,
        max_level=level,
        converged=converged,
        rel_error=rel_error,
        leaves=(deep_leaves + leaves_cur) if want_leaves else [],
    )


__all__ = [
    "PanelContext",
    "split4",
    "analytic_cell",
    "numeric_leaf",
    "frame_origin_z",
    "relative_change",
    "integrate_band",
    "BandResult",
]

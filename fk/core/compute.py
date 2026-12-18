"""compute 主流程。

纯函数：不修改 model、无全局状态、可重复/并发调用。
位姿/选项非法时返回对应 status，不抛异常。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..types import BodyModel, FKOptions, FKResult, FlowField, Pose, Status
from .adaptive import PanelContext, analytic_cell, integrate_band
from .assemble import is_finite, to_global, wetted_volume
from .classify import classify


def _error_result(status: Status, msg: str, elapsed_ms: float) -> FKResult:
    return FKResult(status=status, message=msg, elapsed_ms=elapsed_ms)


def _panel_context(
    model: BodyModel,
    p: int,
    ux: np.ndarray,
    uz: np.ndarray,
    rGB: np.ndarray,
    th: float,
    k: float,
    amp: float,
    rho_g: float,
    Cc: complex,
    qc: np.ndarray,
    qh: np.ndarray,
    ref_B: np.ndarray,
    eps_geo: float,
    floor_F: float,
    floor_M: float,
) -> PanelContext:
    pan = model.panels
    c = pan.c[p]
    n = pan.n[p]
    e1 = pan.e1[p]
    e2 = pan.e2[p]
    size = int(pan.psize[p])
    uv = np.array(pan.uv[p, :size], dtype=np.float64, copy=True)

    alpha = complex(np.dot(qc, e1))
    beta = complex(np.dot(qc, e2))
    gamma = complex(np.dot(qc, c))

    alpha_h = complex(np.dot(qh, e1))
    beta_h = complex(np.dot(qh, e2))

    xc = float(rGB[0] + np.dot(c, ux))
    zc = float(rGB[2] + np.dot(c, uz))
    ax = float(np.dot(e1, ux))
    bx = float(np.dot(e2, ux))
    az = float(np.dot(e1, uz))
    bz = float(np.dot(e2, uz))

    phase_c = th - k * xc
    Ch = complex(math.cos(phase_c), math.sin(phase_c))

    lead = Cc * np.exp(gamma)

    return PanelContext(
        n=n,
        e1=e1,
        e2=e2,
        c=c,
        cref=c - ref_B,
        uv=uv,
        area=float(pan.area[p]),
        r_panel=float(np.sqrt(max(pan.area[p], 1e-300))),
        eps_geo=eps_geo,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        lead=lead,
        alpha_h=alpha_h,
        beta_h=beta_h,
        Ch=Ch,
        xc=xc,
        ax=ax,
        bx=bx,
        zc=zc,
        az=az,
        bz=bz,
        uz_e1=float(np.dot(uz, e1)),
        uz_e2=float(np.dot(uz, e2)),
        th=th,
        k=k,
        amp=amp,
        rho_g=rho_g,
        floor_F=floor_F,
        floor_M=floor_M,
    )


def _compute_internal(
    model: BodyModel,
    pose: Pose,
    t: float,
    flow: FlowField,
    opt: Optional[FKOptions] = None,
    collect_leaves: bool = False,
) -> Tuple[FKResult, List[Dict[str, object]]]:
    """compute 的内部实现；collect_leaves 时同时返回窄带叶子。"""
    t_start = time.perf_counter()
    opt = FKOptions() if opt is None else opt

    problem = pose.validate()
    if problem is not None:
        return _error_result(Status.E_POSE, problem, (time.perf_counter() - t_start) * 1e3), []

    problem = opt.validate()
    if problem is not None:
        return _error_result(Status.E_CONFIG, problem, (time.perf_counter() - t_start) * 1e3), []

    if not math.isfinite(float(t)):
        return _error_result(
            Status.E_CONFIG, f"t 必须是有限值，收到 {t}", (time.perf_counter() - t_start) * 1e3
        ), []

    R = pose.R                        # 随体系 → 全局
    r_ref_G = pose.r                  # 参考点全局位置
    ref_B = opt.ref_point             # 参考点物体系坐标
    rGB = r_ref_G - R @ ref_B         # 物体系原点（形心）的全局位置
    ux = R[0, :].copy()               # 全局 X 轴在物体系中的方向（= R^T·e_x，即 R 的第 0 行）
    uz = R[2, :].copy()               # 全局 Z 轴在物体系中的方向（= R^T·e_z，即 R 的第 2 行）

    k = flow.k
    th = flow.omega * float(t) + flow.phase
    amp = flow.amplitude
    rho_g = flow.rho * flow.g

    Cc = rho_g * amp * math.exp(k * float(rGB[2])) * complex(
        math.cos(th - k * float(rGB[0])), math.sin(th - k * float(rGB[0]))
    )
    qc = k * uz - 1j * k * ux         # 动压复波矢
    qh = -1j * k * ux                 # 浮力波面部分复波矢（q_h = −i·k·u_x）

    eps_geo = float(opt.eps_geo) if opt.eps_geo is not None else float(model.eps_geo)
    floor_F = 1e-12 * rho_g * max(model.l_char, 1e-30) ** 3
    floor_M = floor_F * max(model.l_char, 1e-30)

    pan = model.panels
    verts_pad = model.verts[pan.vidx4]           # (P,4,3)，补位项被 psize 掩掉
    Xv = rGB[0] + verts_pad @ ux                 # (P,4)
    Zv = rGB[2] + verts_pad @ uz
    cls = classify(th, k, amp, Xv, Zv, pan.psize, eps_geo)

    analytic_mask = cls["analytic"]
    band_mask = cls["band"]

    sums = np.zeros((6, 3), dtype=np.float64)    # F_dyn, M_dyn, F_buoy, M_buoy, F_buoy_calc, M_buoy_calc（物体系）
    area_total = 0.0
    n_analytic = 0
    n_gauss = 0
    max_level = 0
    converged = True
    rel_error = 0.0
    leaves: List[Dict[str, object]] = []

    idx_analytic = np.nonzero(analytic_mask)[0]
    idx_band = np.nonzero(band_mask)[0]

    for p in idx_analytic:
        ctx = _panel_context(
            model, int(p), ux, uz, rGB, th, k, amp, rho_g, Cc, qc, qh,
            ref_B, eps_geo, floor_F, floor_M,
        )
        fd, md, fb, mb, fbc, mbc, a_wet = analytic_cell(ctx, ctx.uv)
        sums[0] += fd
        sums[1] += md
        sums[2] += fb
        sums[3] += mb
        sums[4] += fbc
        sums[5] += mbc
        area_total += a_wet
        n_analytic += 1

    for p in idx_band:
        ctx = _panel_context(
            model, int(p), ux, uz, rGB, th, k, amp, rho_g, Cc, qc, qh,
            ref_B, eps_geo, floor_F, floor_M,
        )
        res = integrate_band(ctx, opt, want_leaves=collect_leaves)
        sums[0] += res.F_dyn
        sums[1] += res.M_dyn
        sums[2] += res.F_buoy
        sums[3] += res.M_buoy
        sums[4] += res.F_buoy_calc
        sums[5] += res.M_buoy_calc
        area_total += res.area
        n_analytic += res.n_analytic
        n_gauss += res.n_gauss
        max_level = max(max_level, res.max_level)
        converged = converged and res.converged
        rel_error = max(rel_error, res.rel_error)
        if collect_leaves:
            for leaf in res.leaves:
                leaves.append({"panel": int(p), "kind": leaf["kind"], "uv": leaf["uv"]})

    if not is_finite(sums, np.array([area_total])):
        return _error_result(
            Status.E_NUMERICAL, "积分结果含 NaN/Inf（检查网格尺度、波幅与位姿）",
            (time.perf_counter() - t_start) * 1e3,
        ), []

    F_dyn = to_global(R, sums[0])
    M_dyn = to_global(R, sums[1])
    F_buoy = to_global(R, sums[2])
    M_buoy = to_global(R, sums[3])
    F_buoy_calc = to_global(R, sums[4])
    M_buoy_calc = to_global(R, sums[5])

    n_wet = int(np.count_nonzero(cls["wet"]))
    n_dry = int(np.count_nonzero(cls["dry"]))
    n_straddle = int(np.count_nonzero(cls["straddle"]))
    n_band = int(np.count_nonzero(band_mask))

    status = Status.OK if converged else Status.E_NOT_CONVERGED
    message = "" if converged else (
        f"窄带面元达到 max_level={opt.max_level} 仍未满足 rel_tol={opt.rel_tol:g}"
    )

    result = FKResult(
        F_dyn=F_dyn,
        M_dyn=M_dyn,
        F_buoy=F_buoy,
        M_buoy=M_buoy,
        F_buoy_calc=F_buoy_calc,
        M_buoy_calc=M_buoy_calc,
        wetted_area=float(area_total),
        wetted_volume=wetted_volume(float(F_buoy[2]), flow.rho, flow.g),
        n_wet=n_wet,
        n_dry=n_dry,
        n_straddle=n_straddle,
        n_band=n_band,
        n_analytic=n_analytic,
        n_gauss=n_gauss,
        max_level=max_level,
        converged=converged,
        rel_error=rel_error,
        elapsed_ms=(time.perf_counter() - t_start) * 1e3,
        status=status,
        message=message,
    )
    return result, leaves


def compute(
    model: BodyModel,
    pose: Pose,
    t: float,
    flow: FlowField,
    opt: Optional[FKOptions] = None,
) -> FKResult:
    """每个时间步的主入口；非法 pose/数值异常写入 status。"""
    result, _ = _compute_internal(model, pose, t, flow, opt, collect_leaves=False)
    return result


__all__ = ["compute", "_compute_internal"]

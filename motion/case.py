"""由配置装配计算用例：加载 OBJ、按吃水放置、组装 F-K 选项与流场。"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from fk.api import FKModel
from fk.types import FKError, Status

from .config import MotionConfig
from .dynamics import default_fk_options
from .placement import (
    body_vertices,
    body_z_extent,
    build_pose,
    describe_placement,
    initial_centroid_position,
    rotation_to_z,
)
from .types import MotionCase, MotionError


@dataclass(frozen=True)
class CaseInfo:
    source: str
    mesh_scale: float
    density: float
    volume: float
    mass: float
    inertia: np.ndarray          # 3x3，绕形心、物体系
    inertia_yy: float            # 绕全局 y 轴（过形心）
    l_char: float
    axis: str
    flip: bool
    draft: float
    r_G0: np.ndarray
    R_BG0: np.ndarray
    z_min_body: float
    z_max_body: float
    z_min_global: float
    z_max_global: float
    n_panels: int
    fk_options: Any
    enable_pitch: bool = True


def load_case(cfg: MotionConfig) -> MotionCase:
    """加载 OBJ 并按配置装配 MotionCase。"""
    cfg.validated()

    try:
        model = FKModel.from_file(
            cfg.obj_path,
            density=cfg.density,
            mesh_scale=cfg.mesh_scale,
            validate=True,
        )
    except FKError as exc:
        raise MotionError(exc.status, f"加载 OBJ 失败：{exc.msg}")

    R_BG0 = rotation_to_z(cfg.axis, cfg.flip)
    r_G0 = initial_centroid_position(model, cfg.draft, R_BG0)

    options = default_fk_options(
        rel_tol=cfg.rel_tol, max_level=cfg.max_level, gauss_order=cfg.gauss_order
    )
    problem = options.validate()
    if problem is not None:
        raise MotionError(Status.E_CONFIG, problem)

    return MotionCase(
        model=model,
        r_G0=r_G0,
        R_BG0=R_BG0,
        hydro=cfg.hydro,
        flow=cfg.flow,
        fk_options=options,
        dt=cfg.dt,
        t_end=cfg.t_end,
        q0=np.array(cfg.q0, dtype=np.float64),
        qd0=np.array(cfg.qd0, dtype=np.float64),
        csv_path=cfg.csv_path,
        title=os.path.basename(cfg.obj_path),
        source=cfg.obj_path,
        enable_pitch=bool(cfg.enable_pitch),
    )


def case_info(case: MotionCase, axis: str = "z", flip: bool = False) -> CaseInfo:
    z_min, z_max = body_z_extent(case.model, case.R_BG0)
    return CaseInfo(
        source=case.source,
        mesh_scale=float(case.model.mesh_scale),
        density=float(case.model.density),
        volume=float(case.model.volume),
        mass=case.mass,
        inertia=np.asarray(case.model.inertia, dtype=np.float64),
        inertia_yy=case.inertia_yy,
        l_char=float(case.model.l_char),
        axis=axis,
        flip=bool(flip),
        draft=float(-(z_min + float(case.r_G0[2]))),
        r_G0=np.asarray(case.r_G0, dtype=np.float64),
        R_BG0=np.asarray(case.R_BG0, dtype=np.float64),
        z_min_body=float(np.min(body_vertices(case.model)[:, 2])),
        z_max_body=float(np.max(body_vertices(case.model)[:, 2])),
        z_min_global=z_min + float(case.r_G0[2]),
        z_max_global=z_max + float(case.r_G0[2]),
        n_panels=int(case.model.panels.count),
        fk_options=case.fk_options,
        enable_pitch=bool(case.enable_pitch),
    )


def measure_compute_time(case: MotionCase, repeat: int = 1) -> float:
    """测一次 F-K compute 的墙钟耗时 [s]。"""
    pose = build_pose(np.zeros(2), case)
    best = float("inf")
    for _ in range(max(int(repeat), 1)):
        t0 = time.perf_counter()
        case.model.compute(pose, 0.0, case.flow, case.fk_options)
        best = min(best, time.perf_counter() - t0)
    return best


def describe_case(
    case: MotionCase,
    axis: str = "z",
    flip: bool = False,
    per_call_s: Optional[float] = None,
) -> str:
    """多行算例摘要（控制台/GUI 表头）。"""
    info = case_info(case, axis=axis, flip=flip)
    place = describe_placement(case.model, case.R_BG0, case.r_G0, info.draft)
    flow = case.flow
    lines = [
        f"OBJ          : {info.source}",
        f"网格         : mesh_scale={info.mesh_scale:g}，面元 {info.n_panels} 个，L={info.l_char:.6g} m",
        f"质量特性     : V={info.volume:.6g} m³，m={info.mass:.6g} kg，"
        f"ρs={info.density:g} kg/m³，J_y={info.inertia_yy:.6g} kg·m²",
        f"初始放置     : axis={axis}{' (flip)' if flip else ''}，draft={info.draft:.6g} m，"
        f"r_G0=({place['r_G0_x']:.6g}, {place['r_G0_y']:.6g}, {place['r_G0_z']:.6g}) m",
        f"全局 z 范围  : [{info.z_min_global:.6g}, {info.z_max_global:.6g}] m",
        f"流体         : ρ={flow.rho:g} kg/m³，g={flow.g:g} m/s²",
        f"波浪         : a={flow.amplitude:g} m，λ={flow.wavelength:g} m，ε={flow.phase:g} rad，"
        f"k={flow.k:.6g} 1/m，ω={flow.omega:.6g} rad/s，T={flow.period:.6g} s",
        (
            "自由度       : 垂荡 + 纵摇（2 DOF）"
            if case.enable_pitch
            else "自由度       : 仅垂荡（纵摇关闭；A55/B55/A35/B35 与 θ0/θ̇0 不参与计算）"
        ),
        f"常系数 A     : A33={case.hydro.A[0, 0]:.6g} kg，A55={case.hydro.A[1, 1]:.6g} kg·m²，"
        f"A35={case.hydro.A[0, 1]:.6g}",
        f"常系数 B     : B33={case.hydro.B[0, 0]:.6g} kg/s，B55={case.hydro.B[1, 1]:.6g} kg·m²/s，"
        f"B35={case.hydro.B[0, 1]:.6g}",
        f"时间推进     : dt={case.dt:g} s，t_end={case.t_end:g} s，{case.n_steps} 步，"
        f"RK4（{4 * case.n_steps + 1} 次 F-K 调用）",
        f"初始状态     : q0=[{case.q0[0]:g}, {case.q0[1]:g}]，qd0=[{case.qd0[0]:g}, {case.qd0[1]:g}]",
        f"输出         : {case.csv_path or '（不写 CSV）'}",
    ]
    if per_call_s is not None and per_call_s > 0.0:
        total = per_call_s * (4 * case.n_steps + 1)
        lines.insert(
            -1,
            f"预计耗时     : 单次 F-K ≈ {per_call_s * 1e3:.1f} ms，"
            f"整段 ≈ {total:.1f} s（{total / 60.0:.2f} min）",
        )
    return "\n".join(lines)


__all__ = ["CaseInfo", "load_case", "case_info", "describe_case", "measure_compute_time"]

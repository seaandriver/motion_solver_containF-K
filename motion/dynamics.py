"""运动方程右端：

    (M + A) q̈ = Q_FK + Q_buoy_calc + Q_grav + Q_diff - B q̇

    其中 Q_diff = A a_w + B v_w；B v_w 是入射波速度产生的阻尼激励。
    Q_buoy_calc 为计算浮力（−ρgZ 积分）；Q_buoy 为瞬时浮力（ρg(η−Z)，仅显示）。

力/力矩均为全局系、绕形心 G；恢复力已包含在 Q_buoy_calc 中，不再另加 C·q。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

from fk.types import FKOptions, FKResult, Pose, Status

from .diffraction import wave_generalized_acceleration, wave_generalized_velocity
from .placement import build_pose
from .types import MotionCase, MotionError


@dataclass
class RHS:
    ydot: np.ndarray
    qdd: np.ndarray
    Q_fk: np.ndarray
    Q_buoy: np.ndarray          # 瞬时浮力（仅显示）
    Q_buoy_calc: np.ndarray     # 计算浮力（参与运动方程）
    Q_grav: np.ndarray
    Q_diff: np.ndarray
    a_w: np.ndarray
    res: FKResult


def mass_matrix(case: MotionCase) -> np.ndarray:
    if not case.enable_pitch:
        return np.array([[case.mass]], dtype=np.float64)
    return np.diag([case.mass, case.inertia_yy])


def system_matrix(case: MotionCase) -> np.ndarray:
    if not case.enable_pitch:
        return np.array([[case.mass + float(case.hydro.A[0, 0])]], dtype=np.float64)
    return mass_matrix(case) + case.hydro.A


def build_lhs_inv(case: MotionCase) -> np.ndarray:
    """预先求 (M + A)⁻¹；关闭纵摇时为 1×1 的 (m + A33)⁻¹。"""
    lhs = system_matrix(case)
    if not case.enable_pitch:
        val = float(lhs[0, 0])
        if not np.isfinite(val) or val <= 0.0:
            raise MotionError(
                Status.E_CONFIG,
                f"m + A33 必须 > 0（收到 {val:.3e}），检查质量与附加质量输入",
            )
        return np.linalg.inv(lhs)
    det = float(np.linalg.det(lhs))
    scale = float(np.max(np.abs(lhs))) or 1.0
    if not np.isfinite(det) or abs(det) < 1e-12 * scale * scale:
        raise MotionError(
            Status.E_CONFIG,
            f"M + A 奇异（det = {det:.3e}），检查质量/惯量与附加质量输入",
        )
    return np.linalg.inv(lhs)


def fk_forces(case: MotionCase, pose: Pose, t: float) -> Tuple[np.ndarray, np.ndarray, FKResult]:
    """调用 F-K，返回 (Q_fk, Q_buoy, res)；E_NOT_CONVERGED 视为可用。

    Q_buoy 为瞬时浮力（仅显示）；计算浮力从 res.F_buoy_calc/M_buoy_calc 取。
    """
    res = case.model.compute(pose, t, case.flow, case.fk_options)
    if not res.ok:
        raise MotionError(
            res.status, f"F-K 求解失败（t = {t:.6g} s）：{res.message or res.status.name}"
        )
    Q_fk = np.array([res.F_dyn[2], res.M_dyn[1]], dtype=np.float64)
    Q_buoy = np.array([res.F_buoy[2], res.M_buoy[1]], dtype=np.float64)
    return Q_fk, Q_buoy, res


def rhs(t: float, y: Any, case: MotionCase, lhs_inv: np.ndarray) -> RHS:
    """运动方程右端；``y = [ζ, θ, ζ̇, θ̇]``。

    ``case.enable_pitch == False`` 时只解垂荡 1 DOF：θ、θ̇、θ̈ 恒为 0，
    矩阵退化为 1×1（只使用 A33、B33；A55/B55/A35/B35 忽略）。
    """
    vec = np.asarray(y, dtype=np.float64).reshape(-1)
    if vec.size != 4:
        raise MotionError(Status.E_CONFIG, f"状态向量必须是 4 维，收到 {vec.size}")
    q, qd = vec[:2], vec[2:]
    if not case.enable_pitch:
        q = np.array([q[0], 0.0], dtype=np.float64)
        qd = np.array([qd[0], 0.0], dtype=np.float64)

    pose = build_pose(q, case)
    Q_fk, Q_buoy, res = fk_forces(case, pose, t)
    Q_buoy_calc = np.array(
        [res.F_buoy_calc[2], res.M_buoy_calc[1]], dtype=np.float64
    )

    a_w = wave_generalized_acceleration(case.flow, t, pose.r)
    v_w = wave_generalized_velocity(case.flow, t, pose.r)
    Q_grav = np.array([-case.mass * case.g, 0.0], dtype=np.float64)

    if case.enable_pitch:
        Q_diff = case.hydro.A @ a_w + case.hydro.B @ v_w
        total = Q_fk + Q_buoy_calc + Q_grav + Q_diff - case.hydro.B @ qd
        qdd = lhs_inv @ total
        ydot = np.concatenate([qd, qdd])
    else:
        a33 = float(case.hydro.A[0, 0])
        b33 = float(case.hydro.B[0, 0])
        qfk = float(Q_fk[0])
        qbuoy = float(Q_buoy[0])
        qbuoy_calc = float(Q_buoy_calc[0])
        qgrav = float(Q_grav[0])
        qdiff = a33 * float(a_w[0]) + b33 * float(v_w[0])
        total_heave = qfk + qbuoy_calc + qgrav + qdiff - b33 * float(qd[0])
        qdd_zeta = float(lhs_inv[0, 0] * total_heave)
        Q_fk = np.array([qfk, 0.0], dtype=np.float64)
        Q_buoy = np.array([qbuoy, 0.0], dtype=np.float64)
        Q_buoy_calc = np.array([qbuoy_calc, 0.0], dtype=np.float64)
        Q_diff = np.array([qdiff, 0.0], dtype=np.float64)
        qdd = np.array([qdd_zeta, 0.0], dtype=np.float64)
        ydot = np.array([qd[0], 0.0, qdd_zeta, 0.0], dtype=np.float64)

    return RHS(
        ydot=ydot,
        qdd=np.asarray(qdd, dtype=np.float64),
        Q_fk=Q_fk,
        Q_buoy=Q_buoy,
        Q_buoy_calc=Q_buoy_calc,
        Q_grav=Q_grav,
        Q_diff=np.asarray(Q_diff, dtype=np.float64),
        a_w=a_w,
        res=res,
    )


def default_fk_options(**kwargs: Any) -> FKOptions:
    kwargs.setdefault("ref_point_B", (0.0, 0.0, 0.0))
    return FKOptions(**kwargs)


__all__ = [
    "RHS",
    "mass_matrix",
    "system_matrix",
    "build_lhs_inv",
    "fk_forces",
    "rhs",
    "default_fk_options",
]

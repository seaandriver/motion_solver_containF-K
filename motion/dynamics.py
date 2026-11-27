"""运动方程右端：

    (M + A) q̈ = Q_FK + Q_buoy + Q_grav + Q_diff - B q̇

    其中 Q_diff = A a_w + B v_w；B v_w 是入射波速度产生的阻尼激励。

力/力矩均为全局系、绕形心 G；恢复力已包含在 Q_buoy 中，不再另加 C·q。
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
    Q_buoy: np.ndarray
    Q_grav: np.ndarray
    Q_diff: np.ndarray
    a_w: np.ndarray
    res: FKResult


def mass_matrix(case: MotionCase) -> np.ndarray:
    return np.diag([case.mass, case.inertia_yy])


def system_matrix(case: MotionCase) -> np.ndarray:
    return mass_matrix(case) + case.hydro.A


def build_lhs_inv(case: MotionCase) -> np.ndarray:
    """预先求 (M + A)⁻¹。"""
    lhs = system_matrix(case)
    det = float(np.linalg.det(lhs))
    scale = float(np.max(np.abs(lhs))) or 1.0
    if not np.isfinite(det) or abs(det) < 1e-12 * scale * scale:
        raise MotionError(
            Status.E_CONFIG,
            f"M + A 奇异（det = {det:.3e}），检查质量/惯量与附加质量输入",
        )
    return np.linalg.inv(lhs)


def fk_forces(case: MotionCase, pose: Pose, t: float) -> Tuple[np.ndarray, np.ndarray, FKResult]:
    """调用 F-K，返回 (Q_fk, Q_buoy, res)；E_NOT_CONVERGED 视为可用。"""
    res = case.model.compute(pose, t, case.flow, case.fk_options)
    if not res.ok:
        raise MotionError(
            res.status, f"F-K 求解失败（t = {t:.6g} s）：{res.message or res.status.name}"
        )
    Q_fk = np.array([res.F_dyn[2], res.M_dyn[1]], dtype=np.float64)
    Q_buoy = np.array([res.F_buoy[2], res.M_buoy[1]], dtype=np.float64)
    return Q_fk, Q_buoy, res


def rhs(t: float, y: Any, case: MotionCase, lhs_inv: np.ndarray) -> RHS:
    """运动方程右端；``y = [ζ, θ, ζ̇, θ̇]``。"""
    vec = np.asarray(y, dtype=np.float64).reshape(-1)
    if vec.size != 4:
        raise MotionError(Status.E_CONFIG, f"状态向量必须是 4 维，收到 {vec.size}")
    q, qd = vec[:2], vec[2:]

    pose = build_pose(q, case)
    Q_fk, Q_buoy, res = fk_forces(case, pose, t)

    a_w = wave_generalized_acceleration(case.flow, t, pose.r)
    v_w = wave_generalized_velocity(case.flow, t, pose.r)
    Q_grav = np.array([-case.mass * case.g, 0.0], dtype=np.float64)
    Q_diff = case.hydro.A @ a_w + case.hydro.B @ v_w

    total = Q_fk + Q_buoy + Q_grav + Q_diff - case.hydro.B @ qd
    qdd = lhs_inv @ total
    ydot = np.concatenate([qd, qdd])

    return RHS(
        ydot=ydot,
        qdd=np.asarray(qdd, dtype=np.float64),
        Q_fk=Q_fk,
        Q_buoy=Q_buoy,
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

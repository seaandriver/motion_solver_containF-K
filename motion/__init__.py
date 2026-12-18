"""运动求解器（默认 2 自由度：垂荡 ζ、纵摇 θ；可关闭纵摇只算垂荡），耦合 F-K 力求解器，SI 单位。

全局系：原点静水面、Z 向上、X 沿波向、Y=Z×X；随体系原点在体积形心。
位姿：r_G = r_G0 + [0,0,ζ]，R_BG = R_y(θ)·R_BG0（θ>0 时物体 +X 端向下）。

波浪（无限水深线性理论）：
    η = a·cos(ωt−kX+ε)，p_dyn = ρga·e^{kZ}·cos(ωt−kX+ε)
    k = 2π/λ，ω = sqrt(g·k)

运动方程：
    (M + A) q̈ + B q̇ = Q_FK + Q_buoy_calc + Q_grav + Q_diff
    q = [ζ, θ]，M = diag(m, J_y)，Q_diff = A @ a_w + B @ v_w
    Q_FK = [F_dyn,z, M_dyn,y]，Q_buoy_calc = [F_buoy_calc,z, M_buoy_calc,y]（均绕形心 G）
    Q_buoy = [F_buoy,z, M_buoy,y] 为瞬时浮力，仅显示/诊断，不参与运动方程
"""

from __future__ import annotations

from .types import (
    HydroCoeffs,
    MotionCase,
    MotionError,
    MotionState,
    MotionSummary,
    StepRecord,
)
from .config import MotionConfig, load_config, save_config
from .case import CaseInfo, describe_case, load_case
from .placement import R_y, build_pose, initial_centroid_position, rotation_to_z
from .diffraction import wave_generalized_acceleration, wave_generalized_velocity
from .dynamics import fk_forces, mass_matrix, rhs
from .integrator import rk4_step
from .simulate import simulate, write_csv
from .stability import StabilityEstimate, describe_stability, estimate_stiffness

__version__ = "1.0.0"

__all__ = [
    "HydroCoeffs",
    "MotionCase",
    "MotionError",
    "MotionState",
    "MotionSummary",
    "StepRecord",
    "MotionConfig",
    "load_config",
    "save_config",
    "CaseInfo",
    "describe_case",
    "load_case",
    "R_y",
    "build_pose",
    "initial_centroid_position",
    "rotation_to_z",
    "wave_generalized_acceleration",
    "fk_forces",
    "mass_matrix",
    "rhs",
    "rk4_step",
    "simulate",
    "write_csv",
    "StabilityEstimate",
    "estimate_stiffness",
    "describe_stability",
    "__version__",
]

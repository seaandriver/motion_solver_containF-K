"""运动求解器的数据结构。

全局系 Z 向上、X 波向、Y=Z×X；随体系原点在体积形心；q=[ζ, θ]。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from fk.types import FKOptions, FKResult, FlowField, Status


class MotionError(Exception):
    """配置/数值错误；status 复用 fk.types.Status。"""

    def __init__(self, status: Status, msg: str):
        super().__init__(f"[{status.name}] {msg}")
        self.status = Status(status)
        self.msg = msg


def _as_vec2(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise MotionError(Status.E_CONFIG, f"{name} 必须是 2 个实数，收到 {value!r}")
    if arr.size != 2:
        raise MotionError(Status.E_CONFIG, f"{name} 必须是 2 个实数，收到 {value!r}")
    if not np.all(np.isfinite(arr)):
        raise MotionError(Status.E_CONFIG, f"{name} 含 NaN/Inf")
    arr = arr.copy()
    arr.setflags(write=False)
    return arr


def _as_mat2(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise MotionError(Status.E_CONFIG, f"{name} 必须是 2x2 实数矩阵，收到 {value!r}")
    if arr.size != 4:
        raise MotionError(Status.E_CONFIG, f"{name} 必须是 2x2 实数矩阵，收到 {value!r}")
    arr = arr.reshape(2, 2).copy()
    if not np.all(np.isfinite(arr)):
        raise MotionError(Status.E_CONFIG, f"{name} 含 NaN/Inf")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class MotionState:
    """运动状态 ``q = [ζ, θ]``（m, rad）与 ``qd = [ζ̇, θ̇]``。"""

    q: Any
    qd: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", _as_vec2(self.q, "state.q"))
        object.__setattr__(self, "qd", _as_vec2(self.qd, "state.qd"))

    @property
    def zeta(self) -> float:
        """垂荡 ζ [m]。"""
        return float(self.q[0])

    @property
    def theta(self) -> float:
        """纵摇 θ [rad]。"""
        return float(self.q[1])

    @property
    def zeta_dot(self) -> float:
        """垂荡速度 ζ̇ [m/s]。"""
        return float(self.qd[0])

    @property
    def theta_dot(self) -> float:
        """纵摇角速度 θ̇ [rad/s]。"""
        return float(self.qd[1])

    @property
    def y(self) -> np.ndarray:
        """RK4 状态向量 ``[ζ, θ, ζ̇, θ̇]``。"""
        return np.concatenate([self.q, self.qd])

    @classmethod
    def from_y(cls, y: Any) -> "MotionState":
        arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if arr.size != 4:
            raise MotionError(Status.E_CONFIG, f"状态向量必须是 4 维，收到 {arr.size}")
        return cls(q=arr[:2], qd=arr[2:])


@dataclass(frozen=True)
class HydroCoeffs:
    """heave-pitch 附加质量/阻尼（2×2，参考点 = 形心 G，SI）。"""

    A: Any = ((0.0, 0.0), (0.0, 0.0))
    B: Any = ((0.0, 0.0), (0.0, 0.0))

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", _as_mat2(self.A, "hydro.A"))
        object.__setattr__(self, "B", _as_mat2(self.B, "hydro.B"))

    @property
    def is_zero(self) -> bool:
        return not (np.any(self.A) or np.any(self.B))

    def to_dict(self) -> Dict[str, List[List[float]]]:
        return {"A": self.A.tolist(), "B": self.B.tolist()}


@dataclass
class MotionCase:
    """一次时间推进所需的全部输入。"""

    model: Any                    # fk.FKModel（只读几何 + 质量特性）
    r_G0: np.ndarray              # t=0 时的形心全局位置 (3,)
    R_BG0: np.ndarray             # t=0 时的随体系→全局旋转 (3,3)
    hydro: HydroCoeffs
    flow: FlowField
    fk_options: FKOptions
    dt: float
    t_end: float
    q0: np.ndarray                # 初始位移 [ζ0, θ0]
    qd0: np.ndarray               # 初始速度 [ζ̇0, θ̇0]
    csv_path: str = ""
    title: str = ""
    source: str = ""              # OBJ 路径（日志/诊断用）
    enable_pitch: bool = True     # False = 关闭纵摇自由度，只算垂荡（θ≡0）

    @property
    def mass(self) -> float:
        """物体质量 m [kg]。"""
        return float(self.model.mass)

    @property
    def inertia_yy(self) -> float:
        """绕全局 y 轴（过形心）的转动惯量 J_y = nᵀ·I·n，n = R_BG0ᵀ·e_y。"""
        n = np.asarray(self.R_BG0, dtype=np.float64)[1, :]
        return float(n @ np.asarray(self.model.inertia, dtype=np.float64) @ n)

    @property
    def rho(self) -> float:
        return float(self.flow.rho)

    @property
    def g(self) -> float:
        return float(self.flow.g)

    @property
    def n_steps(self) -> int:
        return int(round(self.t_end / self.dt))

    def state0(self) -> MotionState:
        return MotionState(q=self.q0, qd=self.qd0)


@dataclass
class StepRecord:
    """某时刻的完整快照（CSV 一行 + 实时进度一条）。"""

    step: int
    total_steps: int
    t: float
    y: np.ndarray                 # [ζ, θ, ζ̇, θ̇]
    qdd: np.ndarray               # [ζ̈, θ̈]
    Q_fk: np.ndarray
    Q_buoy: np.ndarray             # 瞬时浮力（仅显示）
    Q_buoy_calc: np.ndarray        # 计算浮力（参与运动方程）
    Q_grav: np.ndarray
    Q_diff: np.ndarray
    res: Optional[FKResult] = None
    elapsed_s: float = 0.0        # 墙钟时间（用于进度显示）

    @property
    def q(self) -> np.ndarray:
        return self.y[:2]

    @property
    def qd(self) -> np.ndarray:
        return self.y[2:]

    @property
    def Q_total(self) -> np.ndarray:
        """Q_FK + Q_buoy_calc + Q_grav + Q_diff。"""
        return self.Q_fk + self.Q_buoy_calc + self.Q_grav + self.Q_diff

    @property
    def zeta(self) -> float:
        """垂荡 ζ [m]。"""
        return float(self.y[0])

    @property
    def theta(self) -> float:
        """纵摇 θ [rad]。"""
        return float(self.y[1])

    @property
    def Fz_total(self) -> float:
        """z 向合力 [N]（不含辐射阻尼）。"""
        return float(self.Q_total[0])

    @property
    def My_total(self) -> float:
        """绕 y 的合力矩 [N·m]（不含辐射阻尼）。"""
        return float(self.Q_total[1])

    @property
    def status_name(self) -> str:
        return "NONE" if self.res is None else self.res.status.name


@dataclass
class MotionSummary:
    steps: int = 0
    total_steps: int = 0
    t_end: float = 0.0
    dt: float = 0.0
    elapsed_s: float = 0.0
    n_fk_calls: int = 0
    n_not_converged: int = 0
    max_abs_zeta: float = 0.0
    max_abs_theta: float = 0.0
    max_abs_qdd: float = 0.0
    max_wetted_volume: float = 0.0
    finite: bool = True
    interrupted: bool = False
    csv_path: str = ""
    static_residual: Optional[np.ndarray] = None   # t=0 的 Q_buoy + Q_grav
    records: List[StepRecord] = field(default_factory=list)

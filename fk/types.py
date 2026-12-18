"""F-K 力求解器的公共数据类型与轻量校验。

约定：SI 单位；全局系 Z 向上、X 沿波向、Y=Z×X；物体系原点在体积形心；
面元外法向指向流体，且 e1×e2=n。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Optional

import numpy as np


class Status(IntEnum):
    """计算/加载状态码。"""

    OK = 0
    E_IO = 1
    E_MESH = 2
    E_CONFIG = 3
    E_POSE = 4
    E_PRESSURE = 5
    E_NUMERICAL = 6
    E_NOT_CONVERGED = 7


class FKError(Exception):
    """加载/配置错误；compute 的数值问题写入 FKResult.status。"""

    def __init__(self, status: Status, msg: str):
        super().__init__(f"[{status.name}] {msg}")
        self.status = Status(status)
        self.msg = msg


@dataclass(frozen=True)
class Pose:
    """参考点位姿：r_ref_G [m]，R_BG 为随体系→全局系的正交旋转（det=+1）。"""

    r_ref_G: Any
    R_BG: Any

    @property
    def r(self) -> np.ndarray:
        return np.asarray(self.r_ref_G, dtype=np.float64).reshape(3)

    @property
    def R(self) -> np.ndarray:
        return np.asarray(self.R_BG, dtype=np.float64).reshape(3, 3)

    def validate(self) -> Optional[str]:
        """校验形状、有限性、正交性与 det=+1。"""
        try:
            r = np.asarray(self.r_ref_G, dtype=np.float64)
            R = np.asarray(self.R_BG, dtype=np.float64)
        except (TypeError, ValueError):
            return "pose 形状非法：r_ref_G 需 3 个分量，R_BG 需 3x3"
        if r.size != 3 or R.size != 9:
            return f"pose 形状非法：r_ref_G.size={r.size}（需 3），R_BG.size={R.size}（需 9）"
        r = r.reshape(3)
        R = R.reshape(3, 3)

        if not np.all(np.isfinite(r)):
            return "pose.r_ref_G 含 NaN/Inf"
        if not np.all(np.isfinite(R)):
            return "pose.R_BG 含 NaN/Inf"

        ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        if ortho_err > 1e-8:
            return f"R_BG 非正交（max|R^T R - I| = {ortho_err:.3e}）"

        det = float(np.linalg.det(R))
        if det <= 0.0:
            return f"R_BG 行列式必须为正（det = {det:.6f}），检测到反射变换"
        if abs(det - 1.0) > 1e-8:
            return f"R_BG 行列式偏离 +1（det = {det:.12f}）"
        return None


@dataclass(frozen=True)
class FlowField:
    """规则单向波流场（无限水深、线性理论），全部 SI。"""

    rho: float          # 流体密度 [kg/m^3]
    g: float            # 重力加速度 [m/s^2]
    amplitude: float    # 入射波幅 a [m]；a=0 表示静水（仅浮力）
    wavelength: float   # 波长 λ [m]
    phase: float = 0.0  # 初相位 ε [rad]，由运动求解器给定

    def __post_init__(self) -> None:
        for name in ("rho", "g", "amplitude", "wavelength", "phase"):
            val = getattr(self, name)
            try:
                fval = float(val)
            except (TypeError, ValueError):
                raise FKError(Status.E_CONFIG, f"flow.{name} 必须是实数，收到 {val!r}")
            if not math.isfinite(fval):
                raise FKError(Status.E_CONFIG, f"flow.{name} 必须是有限值，收到 {fval}")
            object.__setattr__(self, name, fval)

        if self.rho <= 0.0:
            raise FKError(Status.E_CONFIG, f"flow.rho 必须 > 0，收到 {self.rho}")
        if self.g <= 0.0:
            raise FKError(Status.E_CONFIG, f"flow.g 必须 > 0，收到 {self.g}")
        if self.wavelength <= 0.0:
            raise FKError(Status.E_CONFIG, f"flow.wavelength 必须 > 0，收到 {self.wavelength}")
        if self.amplitude < 0.0:
            raise FKError(Status.E_CONFIG, f"flow.amplitude 必须 >= 0，收到 {self.amplitude}")

    @property
    def k(self) -> float:
        """波数 k = 2π/λ [rad/m]。"""
        return 2.0 * math.pi / self.wavelength

    @property
    def omega(self) -> float:
        """圆频率 ω = sqrt(g·k) [rad/s]。"""
        return math.sqrt(self.g * self.k)

    @property
    def period(self) -> float:
        """周期 T = 2π/ω [s]。"""
        return 2.0 * math.pi / self.omega

    @property
    def celerity(self) -> float:
        """相速度 C = ω/k [m/s]。"""
        return self.omega / self.k


@dataclass(frozen=True)
class FKOptions:
    """F-K 求解选项；ref_point_B 为力矩参考点（物体系，默认形心）。"""

    ref_point_B: Any = (0.0, 0.0, 0.0)
    rel_tol: float = 1e-4
    max_level: int = 8
    gauss_order: int = 7
    eps_geo: Optional[float] = None
    diagnostics: bool = True

    @property
    def ref_point(self) -> np.ndarray:
        return np.asarray(self.ref_point_B, dtype=np.float64).reshape(3)

    def validate(self) -> Optional[str]:
        try:
            ref = self.ref_point
        except (TypeError, ValueError):
            return "options.ref_point_B 必须是 3 个实数"
        if not np.all(np.isfinite(ref)):
            return "options.ref_point_B 含 NaN/Inf"
        if not math.isfinite(float(self.rel_tol)) or float(self.rel_tol) <= 0.0:
            return f"options.rel_tol 必须 > 0，收到 {self.rel_tol}"
        if int(self.max_level) < 1:
            return f"options.max_level 必须 >= 1，收到 {self.max_level}"
        if int(self.gauss_order) not in (3, 7):
            return f"options.gauss_order 只支持 3 或 7，收到 {self.gauss_order}"
        if self.eps_geo is not None:
            if not math.isfinite(float(self.eps_geo)) or float(self.eps_geo) <= 0.0:
                return f"options.eps_geo 必须 > 0 或 None，收到 {self.eps_geo}"
        return None


def _zeros3() -> np.ndarray:
    return np.zeros(3, dtype=np.float64)


@dataclass
class FKResult:
    """一次 compute 的结果；力/力矩在全局系、绕参考点 r_ref_G。"""

    F_dyn: np.ndarray = None      # type: ignore[assignment]
    M_dyn: np.ndarray = None      # type: ignore[assignment]
    F_buoy: np.ndarray = None     # type: ignore[assignment]  # 瞬时浮力（ρg(η−Z)，仅显示/诊断）
    M_buoy: np.ndarray = None     # type: ignore[assignment]  # 瞬时浮力矩
    F_buoy_calc: np.ndarray = None   # type: ignore[assignment]  # 计算浮力（−ρgZ，参与运动方程）
    M_buoy_calc: np.ndarray = None   # type: ignore[assignment]  # 计算浮力矩
    wetted_area: float = 0.0      # 湿面积 [m^2]（裁剪后叶子面积之和）
    wetted_volume: float = 0.0    # 瞬时排水体积 [m^3] = F_buoy,z/(ρg)
    n_wet: int = 0                # 根面元：全湿计数
    n_dry: int = 0                # 根面元：全干计数
    n_straddle: int = 0           # 根面元：穿浪计数
    n_band: int = 0               # 进入自适应细分的根面元数
    n_analytic: int = 0           # 最终叶子：解析积分计数
    n_gauss: int = 0              # 最终叶子：Gauss 数值积分计数
    max_level: int = 0            # 实际达到的最大细分层
    converged: bool = True        # 所有窄带根面元是否满足 rel_tol
    rel_error: float = 0.0        # 窄带根面元的最大相对变化估计
    elapsed_ms: float = 0.0       # 本次 compute 耗时 [ms]
    status: Status = Status.OK    # 状态码
    message: str = ""             # 诊断信息（不参与计算，也不进 C 布局）

    def __post_init__(self) -> None:
        if self.F_dyn is None:
            self.F_dyn = _zeros3()
        if self.M_dyn is None:
            self.M_dyn = _zeros3()
        if self.F_buoy is None:
            self.F_buoy = _zeros3()
        if self.M_buoy is None:
            self.M_buoy = _zeros3()
        if self.F_buoy_calc is None:
            self.F_buoy_calc = _zeros3()
        if self.M_buoy_calc is None:
            self.M_buoy_calc = _zeros3()

    @property
    def ok(self) -> bool:
        """OK 或 E_NOT_CONVERGED 均视为可用。"""
        return self.status in (Status.OK, Status.E_NOT_CONVERGED)


@dataclass(frozen=True)
class PanelArrays:
    """面元缓存（只读）：vidx4/psize 为顶点索引与点数，c/n/e1/e2 为形心/法向/局部基
    （e1×e2=n），uv/tris 为局部坐标与三角形扇，area 为面积；缺省项用 -1 补齐。"""

    vidx4: np.ndarray
    psize: np.ndarray
    c: np.ndarray
    n: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    uv: np.ndarray
    area: np.ndarray
    tris: np.ndarray

    @property
    def count(self) -> int:
        return int(self.psize.shape[0])


@dataclass(frozen=True)
class BodyModel:
    """加载后只读的物体模型；质量特性由网格与密度自动算出。"""

    verts: np.ndarray
    panels: PanelArrays
    volume: float
    mass: float
    centroid: np.ndarray
    inertia: np.ndarray
    density: float
    mesh_scale: float
    l_char: float
    eps_geo: float
    shell_ids: np.ndarray

    @classmethod
    def from_file(
        cls,
        path: str,
        density: float,
        mesh_scale: float = 1.0,
        validate: bool = True,
    ) -> "BodyModel":
        """从 OBJ 文件加载并做一次性预处理。"""
        # 延迟导入，避免循环依赖
        from .geometry.body import load_body_model

        return load_body_model(
            path, density, mesh_scale=mesh_scale, validate=validate
        )


__all__ = [
    "Status",
    "FKError",
    "Pose",
    "FlowField",
    "FKOptions",
    "FKResult",
    "PanelArrays",
    "BodyModel",
]

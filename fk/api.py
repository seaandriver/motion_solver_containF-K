"""F-K 求解器公共 API：``FKModel`` 是只读几何 + 无状态 ``compute`` 的薄封装，
可在 RK4 的各个 stage 里重复调用。"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .core.compute import _compute_internal, compute as _compute
from .types import (
    BodyModel,
    FKError,
    FKOptions,
    FKResult,
    FlowField,
    PanelArrays,
    Pose,
)


class FKModel:
    """加载后只读的 F-K 模型。"""

    def __init__(self, body: BodyModel):
        object.__setattr__(self, "_body", body)

    @classmethod
    def from_file(
        cls,
        path: str,
        density: float,
        mesh_scale: float = 1.0,
        validate: bool = True,
    ) -> "FKModel":
        """从 OBJ 加载几何并计算质量特性。"""
        return cls(BodyModel.from_file(path, density, mesh_scale=mesh_scale, validate=validate))

    @property
    def volume(self) -> float:
        """体积 [m^3]。"""
        return self._body.volume

    @property
    def mass(self) -> float:
        """质量 [kg] = density·volume。"""
        return self._body.mass

    @property
    def centroid(self) -> np.ndarray:
        """体积形心，**输入网格坐标系**下的坐标 [m]。"""
        return self._body.centroid

    @property
    def inertia(self) -> np.ndarray:
        """绕形心的惯性张量 [kg·m^2]（物体系轴 = OBJ 轴平移到形心）。"""
        return self._body.inertia

    @property
    def panels(self) -> PanelArrays:
        """面元缓存（只读）。"""
        return self._body.panels

    @property
    def density(self) -> float:
        """均质物体密度 [kg/m^3]。"""
        return self._body.density

    @property
    def mesh_scale(self) -> float:
        """网格单位 → m 的缩放系数。"""
        return self._body.mesh_scale

    @property
    def l_char(self) -> float:
        """物体系包围盒最长边 [m]。"""
        return self._body.l_char

    @property
    def body(self) -> BodyModel:
        return self._body

    def compute(
        self,
        pose: Pose,
        t: float,
        flow: FlowField,
        options: Optional[FKOptions] = None,
    ) -> FKResult:
        """计算该时刻的动压力、瞬时浮力与计算浮力（全局系，绕参考点）。

        F_buoy/M_buoy 为瞬时浮力 ρg(η−Z)（仅显示）；F_buoy_calc/M_buoy_calc
        为计算浮力 −ρgZ（参与运动方程）。
        """
        return _compute(self._body, pose, t, flow, options)

    def buoyancy(
        self,
        pose: Pose,
        flow: FlowField,
        options: Optional[FKOptions] = None,
    ) -> FKResult:
        """静水浮力（a=0）；不做静水平衡判断。"""
        static = FlowField(
            rho=flow.rho,
            g=flow.g,
            amplitude=0.0,
            wavelength=flow.wavelength,
            phase=flow.phase,
        )
        return _compute(self._body, pose, t=0.0, flow=static, opt=options)

    def compute_with_leaves(
        self,
        pose: Pose,
        t: float,
        flow: FlowField,
        options: Optional[FKOptions] = None,
    ) -> Tuple[FKResult, List[Dict[str, object]]]:
        """调试接口：返回结果 + 窄带叶子（局部坐标），供 OBJ 导出。"""
        return _compute_internal(self._body, pose, t, flow, options, collect_leaves=True)


__all__ = ["FKModel"]

"""运动求解器配置（GUI 与命令行共用）。

常系数 A/B 按 Capytaine 自由度号读写（3=heave、5=pitch）；物理量全部由用户提供。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

from fk.types import FlowField, Status

from .placement import AXIS_CHOICES
from .types import HydroCoeffs, MotionError

# 按 Capytaine 自由度号给出的标量系数名
SCALAR_COEFFS: Tuple[str, ...] = ("A33", "A55", "A35", "B33", "B55", "B35")


def _num(container: Dict[str, Any], key: str, where: str, default: Optional[float] = None) -> float:
    if key not in container:
        if default is None:
            raise MotionError(Status.E_CONFIG, f"配置缺少字段 {where}.{key}")
        return float(default)
    val = container[key]
    try:
        fval = float(val)
    except (TypeError, ValueError):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where}.{key} 必须是数值，收到 {val!r}")
    if not math.isfinite(fval):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where}.{key} 必须是有限值")
    return fval


def _flatten(value: Any) -> Iterator[Any]:
    for item in value:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            yield item


def _pair(value: Any, where: str, default: Sequence[float]) -> Tuple[float, float]:
    """解析 2 个分量；失败报 E_CONFIG。"""
    if value is None:
        return (float(default[0]), float(default[1]))
    try:
        arr = list(_flatten(value))
    except TypeError:
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 必须是 2 个数值")
    if len(arr) != 2:
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 必须是 2 个数值，收到 {value!r}")
    try:
        out = (float(arr[0]), float(arr[1]))
    except (TypeError, ValueError):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 必须是 2 个数值，收到 {value!r}")
    if not all(math.isfinite(v) for v in out):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 必须是有限值")
    return out


def _mat2(value: Any, where: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """解析 2x2 矩阵：``[[a,b],[c,d]]`` 或 ``[a,b,c,d]``。"""
    if value is None:
        raise MotionError(Status.E_CONFIG, f"配置缺少字段 {where}")
    try:
        flat = [float(v) for v in _flatten(value)]
    except (TypeError, ValueError):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 必须是 2x2 数值矩阵")
    if len(flat) != 4:
        raise MotionError(
            Status.E_CONFIG, f"配置字段 {where} 必须是 2x2 数值矩阵，收到 {value!r}"
        )
    if not all(math.isfinite(v) for v in flat):
        raise MotionError(Status.E_CONFIG, f"配置字段 {where} 含 NaN/Inf")
    return ((flat[0], flat[1]), (flat[2], flat[3]))


@dataclass(frozen=True)
class MotionConfig:
    """运动求解器配置；A/B 为 [heave, pitch] 顺序的 2×2 对称矩阵。

    ``enable_pitch=False`` 时关闭纵摇自由度（只算垂荡 1 DOF，仅使用 A33/B33）。
    """

    obj_path: str
    density: float
    draft: float
    amplitude: float
    wavelength: float
    dt: float
    t_end: float
    A: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    B: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    mesh_scale: float = 1.0
    axis: str = "z"
    flip: bool = False
    rho: float = 1000.0
    g: float = 9.81
    phase: float = 0.0
    rel_tol: float = 1e-4
    max_level: int = 8
    gauss_order: int = 7
    q0: Tuple[float, float] = (0.0, 0.0)
    qd0: Tuple[float, float] = (0.0, 0.0)
    csv_path: str = ""
    progress_every_s: float = 0.5
    enable_pitch: bool = True      # False = 关闭纵摇自由度，只算垂荡

    @property
    def flow(self) -> FlowField:
        return FlowField(
            rho=self.rho,
            g=self.g,
            amplitude=self.amplitude,
            wavelength=self.wavelength,
            phase=self.phase,
        )

    @property
    def hydro(self) -> HydroCoeffs:
        return HydroCoeffs(A=self.A, B=self.B)

    @property
    def omega(self) -> float:
        """圆频率 ω = sqrt(g·k) [rad/s]。"""
        return self.flow.omega

    @property
    def period(self) -> float:
        """波浪周期 T = 2π/ω [s]。"""
        return self.flow.period

    @property
    def A33(self) -> float:
        """垂荡附加质量 [kg]。"""
        return float(self.A[0][0])

    @property
    def A55(self) -> float:
        """纵摇附加质量 [kg·m²]。"""
        return float(self.A[1][1])

    @property
    def A35(self) -> float:
        """垂荡-纵摇耦合附加质量（圆柱恒为 0）。"""
        return float(self.A[0][1])

    @property
    def B33(self) -> float:
        """垂荡阻尼 [kg/s]。"""
        return float(self.B[0][0])

    @property
    def B55(self) -> float:
        """纵摇阻尼 [kg·m²/s]。"""
        return float(self.B[1][1])

    @property
    def B35(self) -> float:
        """垂荡-纵摇耦合阻尼（圆柱恒为 0）。"""
        return float(self.B[0][1])

    @classmethod
    def from_scalars(
        cls,
        *,
        A33: float,
        A55: float,
        B33: float,
        B55: float,
        A35: float = 0.0,
        B35: float = 0.0,
        **kwargs: Any,
    ) -> "MotionConfig":
        """按自由度号装配 2×2 系数（A35=A53、B35=B53）。"""
        kwargs["A"] = ((A33, A35), (A35, A55))
        kwargs["B"] = ((B33, B35), (B35, B55))
        return cls(**kwargs)

    def check(self) -> Optional[str]:
        """校验字段；合法返回 None，否则返回错误说明。"""
        if not str(self.obj_path).strip():
            return "请填写 OBJ 网格文件路径"
        if not os.path.isfile(self.obj_path):
            return f"OBJ 文件不存在：{self.obj_path}"
        if not (self.density > 0.0):
            return f"物体密度必须 > 0，收到 {self.density}"
        if not (self.mesh_scale > 0.0):
            return f"网格单位→m 必须 > 0，收到 {self.mesh_scale}"
        if not (self.draft >= 0.0):
            return f"吃水必须 >= 0，收到 {self.draft}"
        if str(self.axis).strip().lower() not in AXIS_CHOICES:
            return f"对称轴必须是 {AXIS_CHOICES} 之一，收到 {self.axis!r}"
        if not (self.rho > 0.0):
            return f"流体密度必须 > 0，收到 {self.rho}"
        if not (self.g > 0.0):
            return f"重力加速度必须 > 0，收到 {self.g}"
        if not (self.amplitude >= 0.0):
            return f"波幅必须 >= 0，收到 {self.amplitude}"
        if not (self.wavelength > 0.0):
            return f"波长必须 > 0，收到 {self.wavelength}"
        if not (self.rel_tol > 0.0):
            return f"fk.rel_tol 必须 > 0，收到 {self.rel_tol}"
        if int(self.max_level) < 1:
            return f"fk.max_level 必须 >= 1，收到 {self.max_level}"
        if int(self.gauss_order) not in (3, 7):
            return f"fk.gauss_order 只支持 3 或 7，收到 {self.gauss_order}"
        if not (self.dt > 0.0):
            return f"时间步 dt 必须 > 0，收到 {self.dt}"
        if not (self.t_end > 0.0):
            return f"计算总时长必须 > 0，收到 {self.t_end}"
        if self.dt > self.t_end:
            return f"时间步 dt={self.dt} 大于总时长 {self.t_end}"
        if not bool(self.enable_pitch):
            if abs(float(self.q0[1])) > 0.0 or abs(float(self.qd0[1])) > 0.0:
                return "关闭纵摇自由度时，初始纵摇 θ0 与初始纵摇角速度 θ̇0 必须为 0"
        if not (self.progress_every_s > 0.0):
            return f"进度刷新间隔必须 > 0，收到 {self.progress_every_s}"
        for name, mat in (("coeff.A", self.A), ("coeff.B", self.B)):
            scale = max(abs(float(mat[0][0])), abs(float(mat[1][1])), abs(float(mat[0][1])), 1.0)
            if abs(float(mat[0][1]) - float(mat[1][0])) > 1e-12 * scale:
                return (
                    f"{name} 必须对称（A35 = A53 / B35 = B53）。"
                    "若系数来自非形心参考点，请先做参考点换算："
                    "横向平移 dx 会引入 A53 += dx·A33 这类非对称项；"
                    "本求解器的力矩参考点固定为形心 G（ref_point_B=(0,0,0)）"
                )
        try:
            self.hydro
        except MotionError as exc:
            return exc.msg
        return None

    def validated(self) -> "MotionConfig":
        """校验失败时抛 MotionError。"""
        problem = self.check()
        if problem is not None:
            raise MotionError(Status.E_CONFIG, problem)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """转成可写 JSON 的字典。"""
        return {
            "obj": {
                "path": self.obj_path,
                "density": self.density,
                "mesh_scale": self.mesh_scale,
                "draft": self.draft,
                "axis": self.axis,
                "flip": bool(self.flip),
            },
            "fluid": {"rho": self.rho, "g": self.g},
            "wave": {
                "amplitude": self.amplitude,
                "wavelength": self.wavelength,
                "phase": self.phase,
            },
            "dofs": {"heave": True, "pitch": bool(self.enable_pitch)},
            "coeff": {
                "A33": self.A33,
                "A55": self.A55,
                "A35": self.A35,
                "B33": self.B33,
                "B55": self.B55,
                "B35": self.B35,
            },
            "fk": {
                "rel_tol": self.rel_tol,
                "max_level": int(self.max_level),
                "gauss_order": int(self.gauss_order),
            },
            "time": {"dt": self.dt, "t_end": self.t_end},
            "init": {"q": list(self.q0), "qd": list(self.qd0)},
            "out": {"csv": self.csv_path},
            "progress": {"every_s": self.progress_every_s},
        }

    def with_changes(self, **kwargs: Any) -> "MotionConfig":
        """返回替换了若干字段的新配置；也接受 A33/A55/... 标量系数。"""
        scalars = {key: kwargs.pop(key) for key in SCALAR_COEFFS if key in kwargs}
        if scalars:
            a35 = float(scalars.get("A35", self.A35))
            b35 = float(scalars.get("B35", self.B35))
            kwargs["A"] = (
                (float(scalars.get("A33", self.A33)), a35),
                (a35, float(scalars.get("A55", self.A55))),
            )
            kwargs["B"] = (
                (float(scalars.get("B33", self.B33)), b35),
                (b35, float(scalars.get("B55", self.B55))),
            )
        return replace(self, **kwargs)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MotionConfig":
        """从 JSON 字典构造（物理范围由 check 校验）。"""
        if not isinstance(raw, dict):
            raise MotionError(Status.E_CONFIG, "配置顶层必须是 JSON 对象")

        obj = raw.get("obj", {})
        if not isinstance(obj, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 obj 必须是对象")
        path = obj.get("path")
        if path is None:
            raise MotionError(Status.E_CONFIG, "配置缺少字段 obj.path")

        fluid = raw.get("fluid", {})
        if not isinstance(fluid, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 fluid 必须是对象")
        wave = raw.get("wave", {})
        if not isinstance(wave, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 wave 必须是对象")
        dofs = raw.get("dofs", {})
        if not isinstance(dofs, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 dofs 必须是对象")

        # rho/g 也兼容写在 wave 段
        rho = _num(fluid, "rho", "fluid") if "rho" in fluid else _num(wave, "rho", "wave")
        g = _num(fluid, "g", "fluid") if "g" in fluid else _num(wave, "g", "wave")

        coeff = raw.get("coeff", {})
        if not isinstance(coeff, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 coeff 必须是对象")
        if "A" in coeff or "B" in coeff:
            # 兼容《运动求解器_代码实现框架》§10 的 2×2 写法
            mat_a = _mat2(coeff.get("A"), "coeff.A")
            mat_b = _mat2(coeff.get("B"), "coeff.B")
        else:
            # 推荐写法：按 Capytaine 自由度号只给对角项，A35/B35 可选
            a33 = _num(coeff, "A33", "coeff")
            a55 = _num(coeff, "A55", "coeff")
            a35 = _num(coeff, "A35", "coeff", 0.0)
            b33 = _num(coeff, "B33", "coeff")
            b55 = _num(coeff, "B55", "coeff")
            b35 = _num(coeff, "B35", "coeff", 0.0)
            mat_a = ((a33, a35), (a35, a55))
            mat_b = ((b33, b35), (b35, b55))

        fk = raw.get("fk", {})
        if not isinstance(fk, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 fk 必须是对象")
        timing = raw.get("time", {})
        if not isinstance(timing, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 time 必须是对象")
        init = raw.get("init", {})
        if not isinstance(init, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 init 必须是对象")
        out = raw.get("out", {})
        if not isinstance(out, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 out 必须是对象")
        progress = raw.get("progress", {})
        if not isinstance(progress, dict):
            raise MotionError(Status.E_CONFIG, "配置字段 progress 必须是对象")

        return cls(
            obj_path=str(path),
            density=_num(obj, "density", "obj"),
            draft=_num(obj, "draft", "obj"),
            amplitude=_num(wave, "amplitude", "wave"),
            wavelength=_num(wave, "wavelength", "wave"),
            dt=_num(timing, "dt", "time"),
            t_end=_num(timing, "t_end", "time"),
            A=mat_a,
            B=mat_b,
            mesh_scale=_num(obj, "mesh_scale", "obj", 1.0),
            axis=str(obj.get("axis", "z")),
            flip=bool(obj.get("flip", False)),
            rho=rho,
            g=g,
            phase=_num(wave, "phase", "wave", 0.0),
            rel_tol=_num(fk, "rel_tol", "fk", 1e-4),
            max_level=int(_num(fk, "max_level", "fk", 8.0)),
            gauss_order=int(_num(fk, "gauss_order", "fk", 7.0)),
            q0=_pair(init.get("q"), "init.q", (0.0, 0.0)),
            qd0=_pair(init.get("qd"), "init.qd", (0.0, 0.0)),
            csv_path=str(out.get("csv", "")),
            progress_every_s=_num(progress, "every_s", "progress", 0.5),
            enable_pitch=bool(dofs.get("pitch", True)),
        )

    @classmethod
    def from_flat(cls, values: Dict[str, Any]) -> "MotionConfig":
        """从扁平字典构造，另支持标量系数。"""
        scalars = {key: values[key] for key in SCALAR_COEFFS if key in values}
        kwargs = {k: v for k, v in values.items() if k in cls.__dataclass_fields__}
        cfg = cls(**kwargs)  # type: ignore[arg-type]
        return cfg.with_changes(**scalars) if scalars else cfg


def load_config(path: str) -> MotionConfig:
    """读取并校验 JSON 配置。"""
    if not os.path.isfile(path):
        raise MotionError(Status.E_IO, f"配置文件不存在：{path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except OSError as exc:
        raise MotionError(Status.E_IO, f"无法读取配置文件 {path}：{exc}")
    except json.JSONDecodeError as exc:
        raise MotionError(Status.E_CONFIG, f"配置文件不是合法 JSON：{exc}")
    return MotionConfig.from_dict(raw).validated()


def save_config(cfg: MotionConfig, path: str) -> None:
    """写出 JSON 配置（UTF-8）。"""
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, ensure_ascii=False, indent=2)
        fh.write("\n")


__all__ = ["SCALAR_COEFFS", "MotionConfig", "load_config", "save_config"]

"""独立运行/调试用的 JSON 配置读取与校验。

字段包括 mesh/body/fluid/wave/fk 五段；与运动求解器耦合时，流场以
运动求解器传入的 ``FlowField`` 为准。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict

from .types import FKError, FKOptions, FlowField, Status


@dataclass(frozen=True)
class FKConfig:
    """一份可直接用于 ``FKModel.from_file`` + ``compute`` 的配置。"""

    mesh_path: str
    mesh_scale: float
    density: float
    flow: FlowField
    options: FKOptions


def _require(section: Dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise FKError(Status.E_CONFIG, f"配置缺少字段 {where}.{key}")
    return section[key]


def _as_float(section: Dict[str, Any], key: str, where: str) -> float:
    val = _require(section, key, where)
    try:
        return float(val)
    except (TypeError, ValueError):
        raise FKError(Status.E_CONFIG, f"配置字段 {where}.{key} 必须是数值，收到 {val!r}")


def load_config(path: str) -> FKConfig:
    """读取并校验 JSON 配置。"""
    if not os.path.isfile(path):
        raise FKError(Status.E_IO, f"配置文件不存在：{path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except OSError as exc:
        raise FKError(Status.E_IO, f"无法读取配置文件 {path}：{exc}")
    except json.JSONDecodeError as exc:
        raise FKError(Status.E_CONFIG, f"配置文件不是合法 JSON：{exc}")

    if not isinstance(raw, dict):
        raise FKError(Status.E_CONFIG, "配置文件顶层必须是 JSON 对象")

    mesh = raw.get("mesh", {})
    if not isinstance(mesh, dict):
        raise FKError(Status.E_CONFIG, "配置字段 mesh 必须是对象")
    mesh_path = str(_require(mesh, "path", "mesh"))
    mesh_scale = _as_float(mesh, "scale", "mesh") if "scale" in mesh else 1.0
    if mesh_scale <= 0.0:
        raise FKError(Status.E_CONFIG, f"mesh.scale 必须 > 0，收到 {mesh_scale}")

    body = raw.get("body", {})
    if not isinstance(body, dict):
        raise FKError(Status.E_CONFIG, "配置字段 body 必须是对象")
    density = _as_float(body, "density", "body")

    fluid = raw.get("fluid", {})
    if not isinstance(fluid, dict):
        raise FKError(Status.E_CONFIG, "配置字段 fluid 必须是对象")
    rho = _as_float(fluid, "rho", "fluid")
    g = _as_float(fluid, "g", "fluid")

    wave = raw.get("wave", {})
    if not isinstance(wave, dict):
        raise FKError(Status.E_CONFIG, "配置字段 wave 必须是对象")
    amplitude = _as_float(wave, "amplitude", "wave")
    wavelength = _as_float(wave, "wavelength", "wave")
    phase = _as_float(wave, "phase", "wave") if "phase" in wave else 0.0

    flow = FlowField(rho=rho, g=g, amplitude=amplitude, wavelength=wavelength, phase=phase)

    fk = raw.get("fk", {})
    if not isinstance(fk, dict):
        raise FKError(Status.E_CONFIG, "配置字段 fk 必须是对象")

    ref_point = fk.get("ref_point_B", (0.0, 0.0, 0.0))
    try:
        ref_point = tuple(float(v) for v in ref_point)
    except (TypeError, ValueError):
        raise FKError(Status.E_CONFIG, f"fk.ref_point_B 必须是 3 个数，收到 {ref_point!r}")
    if len(ref_point) != 3:
        raise FKError(Status.E_CONFIG, f"fk.ref_point_B 必须是 3 个数，收到 {ref_point!r}")

    options = FKOptions(
        ref_point_B=ref_point,
        rel_tol=float(fk.get("rel_tol", FKOptions.rel_tol)),
        max_level=int(fk.get("max_level", FKOptions.max_level)),
        gauss_order=int(fk.get("gauss_order", FKOptions.gauss_order)),
        eps_geo=(None if fk.get("eps_geo", None) is None else float(fk["eps_geo"])),
        diagnostics=bool(fk.get("diagnostics", FKOptions.diagnostics)),
    )
    problem = options.validate()
    if problem is not None:
        raise FKError(Status.E_CONFIG, problem)

    return FKConfig(
        mesh_path=mesh_path,
        mesh_scale=mesh_scale,
        density=density,
        flow=flow,
        options=options,
    )


__all__ = ["FKConfig", "load_config"]

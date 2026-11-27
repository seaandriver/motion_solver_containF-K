"""BodyModel 加载入口：读取 OBJ、缩放、校验、质量特性、面元缓存。"""

from __future__ import annotations

import math

import numpy as np

from ..io.obj_io import read_obj
from ..types import BodyModel, FKError, Status
from .massprops import mass_properties
from .panelize import build_panels
from .validate import bbox_scale, validate_mesh


def load_body_model(
    path: str,
    density: float,
    mesh_scale: float = 1.0,
    validate: bool = True,
) -> BodyModel:
    """加载 OBJ 并构建只读 BodyModel。"""
    try:
        density = float(density)
        mesh_scale = float(mesh_scale)
    except (TypeError, ValueError):
        raise FKError(Status.E_CONFIG, "density 与 mesh_scale 必须是实数")
    if not math.isfinite(density) or density <= 0.0:
        raise FKError(Status.E_CONFIG, f"物体密度必须 > 0，收到 {density}")
    if not math.isfinite(mesh_scale) or mesh_scale <= 0.0:
        raise FKError(Status.E_CONFIG, f"mesh_scale 必须 > 0，收到 {mesh_scale}")

    verts, faces = read_obj(path)
    verts = np.asarray(verts, dtype=np.float64) * mesh_scale

    l_char_raw = bbox_scale(verts)
    if l_char_raw <= 0.0:
        raise FKError(Status.E_MESH, "网格包围盒为零：所有顶点重合")

    wverts, polys, shells = validate_mesh(verts, faces, l_char_raw, checks=validate)

    props = mass_properties(wverts, polys, density)
    centroid = np.asarray(props["centroid"], dtype=np.float64)

    body_verts = wverts - centroid

    panels, l_char = build_panels(body_verts, polys)

    eps_geo = 1e-9 * max(1.0, l_char)

    body_verts.setflags(write=False)
    centroid.setflags(write=False)
    inertia = np.asarray(props["inertia"], dtype=np.float64)
    inertia.setflags(write=False)
    shells = np.asarray(shells, dtype=np.int64)
    shells.setflags(write=False)

    return BodyModel(
        verts=body_verts,
        panels=panels,
        volume=float(props["volume"]),
        mass=float(props["mass"]),
        centroid=centroid,
        inertia=inertia,
        density=density,
        mesh_scale=mesh_scale,
        l_char=l_char,
        eps_geo=eps_geo,
        shell_ids=shells,
    )


__all__ = ["load_body_model"]

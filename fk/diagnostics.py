"""诊断与调试导出：湿体积反算、窄带叶子导出 OBJ。"""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .types import BodyModel, FKError, Status


def wetted_volume(F_buoy_z: float, rho: float, g: float) -> float:
    """V_wet = F_buoy,z/(ρg) [m^3]。"""
    denom = float(rho) * float(g)
    if denom <= 0.0:
        return 0.0
    return float(F_buoy_z) / denom


def leaf_polygons(
    model: BodyModel,
    leaves: Sequence[Dict[str, object]],
) -> List[Tuple[np.ndarray, str, int]]:
    out: List[Tuple[np.ndarray, str, int]] = []
    pan = model.panels
    for leaf in leaves:
        p = int(leaf["panel"])
        uv = np.asarray(leaf["uv"], dtype=np.float64)
        c = pan.c[p]
        e1 = pan.e1[p]
        e2 = pan.e2[p]
        # r_B = c + ξ·e1 + η·e2
        verts = c[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        out.append((verts, str(leaf.get("kind", "")), p))
    return out


def export_leaves_obj(
    model: BodyModel,
    leaves: Sequence[Dict[str, object]],
    path: str,
    title: str = "fk_leaves",
) -> str:
    """把叶子多边形成物体系 OBJ，返回写入路径。"""
    polys = leaf_polygons(model, leaves)

    lines = [f"# {title}", f"# leaves: {len(polys)}"]
    vertex_offset = 1
    for verts, kind, panel in polys:
        lines.append(f"# leaf kind={kind} panel={panel}")
        for v in verts:
            lines.append(f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}")
        idx = " ".join(str(vertex_offset + i) for i in range(verts.shape[0]))
        lines.append(f"f {idx}")
        vertex_offset += verts.shape[0]

    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError as exc:
        raise FKError(Status.E_IO, f"无法写入 OBJ {path}：{exc}")

    return path


def export_model_obj(model: BodyModel, path: str) -> str:
    """把整块物体系网格导出为 OBJ（顶点已平移到体积形心）。"""
    lines = ["# fk body (body frame, origin = volume centroid)"]
    for v in model.verts:
        lines.append(f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}")
    for p in range(model.panels.count):
        size = int(model.panels.psize[p])
        idx = " ".join(str(int(i) + 1) for i in model.panels.vidx4[p, :size])
        lines.append(f"f {idx}")

    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError as exc:
        raise FKError(Status.E_IO, f"无法写入 OBJ {path}：{exc}")
    return path


__all__ = ["wetted_volume", "leaf_polygons", "export_leaves_obj", "export_model_obj"]

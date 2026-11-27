"""面元缓存：外法向、面内正交基 (e1,e2)、形心、局部坐标、面积与三角形扇。"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from ..types import FKError, PanelArrays, Status


def _unit(vec: np.ndarray, what: str) -> np.ndarray:
    """归一化；零长度直接报 E_MESH（说明面元退化）。"""
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise FKError(Status.E_MESH, f"{what} 长度为 0，面元退化")
    return vec / norm


def build_panels(
    verts: np.ndarray,
    polys: Sequence[Sequence[int]],
) -> Tuple[PanelArrays, float]:
    """建立面元缓存，返回 (PanelArrays, L_char)。"""
    n_panel = len(polys)
    vidx4 = -np.ones((n_panel, 4), dtype=np.int32)
    psize = np.zeros(n_panel, dtype=np.int32)
    c_arr = np.zeros((n_panel, 3), dtype=np.float64)
    n_arr = np.zeros((n_panel, 3), dtype=np.float64)
    e1_arr = np.zeros((n_panel, 3), dtype=np.float64)
    e2_arr = np.zeros((n_panel, 3), dtype=np.float64)
    uv_arr = np.zeros((n_panel, 4, 2), dtype=np.float64)
    area_arr = np.zeros(n_panel, dtype=np.float64)
    tris = -np.ones((n_panel, 2, 3), dtype=np.int32)

    for p, poly in enumerate(polys):
        k = len(poly)
        if k not in (3, 4):
            raise FKError(Status.E_MESH, f"面元 {p} 有 {k} 个顶点，核心层只支持 3/4 边")

        v = np.asarray(verts[list(poly)], dtype=np.float64)

        n = _unit(np.cross(v[1] - v[0], v[2] - v[0]), f"面元 {p} 法向")

        edge = v[1] - v[0]
        e1 = edge - n * float(np.dot(edge, n))
        if float(np.linalg.norm(e1)) <= 1e-14 * max(1.0, float(np.linalg.norm(edge))):
            # 第一条边几乎平行于法向（不可能，除非退化），改用第二条边
            edge = v[2] - v[0]
            e1 = edge - n * float(np.dot(edge, n))
        e1 = _unit(e1, f"面元 {p} 面内基 e1")

        e2 = np.cross(n, e1)
        e2 = _unit(e2, f"面元 {p} 面内基 e2")

        c = v.mean(axis=0)
        rel = v - c
        uv = np.zeros((4, 2), dtype=np.float64)
        uv[:k, 0] = rel @ e1
        uv[:k, 1] = rel @ e2

        signed = 0.5 * float(
            np.sum(uv[:k, 0] * np.roll(uv[:k, 1], -1) - np.roll(uv[:k, 0], -1) * uv[:k, 1])
        )
        if signed < 0.0:
            uv[:k] = uv[:k][::-1]
            signed = -signed
        if signed <= 0.0:
            raise FKError(Status.E_MESH, f"面元 {p} 面积为 0")

        vidx4[p, :k] = np.asarray(poly, dtype=np.int32)
        psize[p] = k
        c_arr[p] = c
        n_arr[p] = n
        e1_arr[p] = e1
        e2_arr[p] = e2
        uv_arr[p, :k] = uv[:k]
        area_arr[p] = signed

        tris[p, 0] = [0, 1, 2]
        if k == 4:
            tris[p, 1] = [0, 2, 3]

    if verts.size:
        l_char = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
    else:
        l_char = 0.0

    def _ro(a: np.ndarray) -> np.ndarray:
        a.setflags(write=False)
        return a

    panels = PanelArrays(
        vidx4=_ro(vidx4),
        psize=_ro(psize),
        c=_ro(c_arr),
        n=_ro(n_arr),
        e1=_ro(e1_arr),
        e2=_ro(e2_arr),
        uv=_ro(uv_arr),
        area=_ro(area_arr),
        tris=_ro(tris),
    )
    return panels, l_char


__all__ = ["build_panels"]

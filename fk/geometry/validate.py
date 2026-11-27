"""网格加载期预处理：焊接 → 去重/三角化 → 水密/朝向 → 壳体分组。

顺序不可交换；compute 阶段不再做拓扑检查。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from ..types import FKError, Status


def bbox_scale(verts: np.ndarray) -> float:
    """包围盒最长边，作为网格特征长度 L_char [m]。"""
    if verts.size == 0:
        return 0.0
    ext = verts.max(axis=0) - verts.min(axis=0)
    return float(np.max(ext))


def _newell_normal(v: np.ndarray) -> np.ndarray:
    """多边形法向的未归一化版本：n = Σ v_i × v_{i+1}。

    对平面多边形，|n| = 2·面积；对轻微翘曲的多边形，方向仍稳定。
    """
    n = np.zeros(3, dtype=np.float64)
    k = v.shape[0]
    for i in range(k):
        n += np.cross(v[i], v[(i + 1) % k])
    return n


def _is_convex_planar_quad(v: np.ndarray, n_unit: np.ndarray, tol_plane: float) -> bool:
    dist = np.abs((v - v[0]) @ n_unit)
    if float(dist.max()) > tol_plane:
        return False

    for i in range(4):
        a = v[i]
        b = v[(i + 1) % 4]
        c = v[(i + 2) % 4]
        if float(np.dot(np.cross(b - a, c - b), n_unit)) <= 0.0:
            return False
    return True


def _split_quad(v: np.ndarray, n_unit: np.ndarray) -> List[List[int]]:
    """拆成两个与 n 同向的三角形。"""
    for tris in ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]):
        ok = True
        for t in tris:
            a, b, c = v[t[0]], v[t[1]], v[t[2]]
            area_vec = np.cross(b - a, c - a)
            if float(np.dot(area_vec, n_unit)) <= 0.0:
                ok = False
                break
        if ok:
            return tris
    raise FKError(Status.E_MESH, "四边形无法三角化（两条对角线都产生反向/零面积三角形）")


def weld_vertices(verts: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """按容差焊接顶点（格点哈希 + 27 邻域）。"""
    n = verts.shape[0]
    remap = np.empty(n, dtype=np.int64)
    if tol <= 0.0:
        # 容差非正：不做合并，直接透传（调用方保证 tol>0）
        return verts.copy(), np.arange(n, dtype=np.int64)

    inv = 1.0 / tol
    buckets: dict = {}
    out: List[np.ndarray] = []

    for i in range(n):
        v = verts[i]
        key = (
            int(np.floor(v[0] * inv)),
            int(np.floor(v[1] * inv)),
            int(np.floor(v[2] * inv)),
        )
        found = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for cand in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if float(np.linalg.norm(out[cand] - v)) <= tol:
                            found = cand
                            break
                    if found >= 0:
                        break
                if found >= 0:
                    break
            if found >= 0:
                break

        if found >= 0:
            remap[i] = found
        else:
            remap[i] = len(out)
            idx = len(out)
            out.append(v.copy())
            buckets.setdefault(key, []).append(idx)

    return np.asarray(out, dtype=np.float64).reshape(-1, 3), remap


def _collapse_repeats(face: Sequence[int]) -> List[int]:
    """去掉面内连续重复（含首尾）的顶点索引。"""
    out: List[int] = []
    for idx in face:
        if not out or out[-1] != idx:
            out.append(idx)
    while len(out) >= 2 and out[0] == out[-1]:
        out.pop()
    return out


def prepare_faces(
    verts: np.ndarray,
    faces: Sequence[Sequence[int]],
    verts_src: np.ndarray,
    tol_plane: float,
    face_error: bool,
) -> List[List[int]]:
    """去重 + 边长三角化 + 四边形拆分，返回 3/4 边的多边形列表。

    Args:
        verts:     焊接后的顶点
        faces:     焊接映射后的面（0 基索引）
        verts_src: 原始（焊接前）顶点，仅用于报错时给出行号信息可读性
        tol_plane: 平面性容差 [m]
        face_error: True 时退化面直接报 E_MESH

    Returns:
        多边形列表：每个元素是长度为 3 或 4 的顶点索引列表（绕向保持原样）
    """
    del verts_src  # 仅用于错误信息，当前实现不需要
    polys: List[List[int]] = []

    for fi, raw in enumerate(faces):
        face = _collapse_repeats(list(raw))

        if len(face) < 3 or len(set(face)) != len(face):
            if face_error:
                raise FKError(
                    Status.E_MESH,
                    f"面 {fi} 退化（{len(raw)} 个顶点折合 {len(face)} 个不同顶点，含重复点）",
                )
            continue

        v = verts[face]
        area_vec = _newell_normal(v)
        area2 = float(np.linalg.norm(area_vec))
        if area2 <= 0.0:
            if face_error:
                raise FKError(Status.E_MESH, f"面 {fi} 面积为零（所有顶点共线）")
            continue

        if len(face) == 4:
            n_unit = area_vec / area2
            if _is_convex_planar_quad(v, n_unit, tol_plane):
                polys.append(face)
            else:
                for tri in _split_quad(v, n_unit):
                    polys.append([face[j] for j in tri])
            continue

        if len(face) == 3:
            polys.append(face)
            continue

        for k in range(1, len(face) - 1):
            tri = [face[0], face[k], face[k + 1]]
            tv = verts[tri]
            if float(np.linalg.norm(_newell_normal(tv))) <= 0.0:
                raise FKError(Status.E_MESH, f"面 {fi} 三角化后出现零面积三角形")
            polys.append(tri)

    if not polys:
        raise FKError(Status.E_MESH, "网格中没有有效的 3/4 边面元")
    return polys


def check_watertight(polys: Sequence[Sequence[int]]) -> None:
    """检查每条有向边恰好出现一次且反向边存在（水密 + 朝向一致）。"""
    directed: dict = {}
    for poly in polys:
        k = len(poly)
        for a in range(k):
            e = (poly[a], poly[(a + 1) % k])
            directed[e] = directed.get(e, 0) + 1

    for (i, j), count in directed.items():
        if count != 1:
            raise FKError(
                Status.E_MESH,
                f"有向边 ({i}->{j}) 出现 {count} 次：网格非流形或相邻面朝向不一致",
            )
        if (j, i) not in directed:
            raise FKError(
                Status.E_MESH,
                f"有向边 ({i}->{j}) 缺少反向配对：网格不封闭或该边只被一个面使用",
            )


def signed_volume(verts: np.ndarray, polys: Sequence[Sequence[int]]) -> float:
    """有符号体积 V = Σ det(a,b,c)/6（以原点为锥顶的四面体分解）。"""
    total = 0.0
    for poly in polys:
        a = verts[poly[0]]
        for k in range(1, len(poly) - 1):
            b = verts[poly[k]]
            c = verts[poly[k + 1]]
            total += float(np.dot(a, np.cross(b, c))) / 6.0
    return total


def flip_faces(polys: List[List[int]]) -> List[List[int]]:
    """整体翻转面的绕向（把朝内的法向翻到朝外）。"""
    return [list(reversed(p)) for p in polys]


def shell_ids(verts: np.ndarray, polys: Sequence[Sequence[int]]) -> np.ndarray:
    """并查集：按共享顶点把面元分成连通壳体，返回每个面元的壳体编号。"""
    parent = list(range(verts.shape[0]))

    def find(x: int) -> int:
        # 路径压缩
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for poly in polys:
        k = len(poly)
        for a in range(k):
            union(poly[a], poly[(a + 1) % k])

    ids = np.array([find(p[0]) for p in polys], dtype=np.int64)
    uniq, inverse = np.unique(ids, return_inverse=True)
    del uniq
    return inverse.astype(np.int64)


def validate_mesh(
    verts: np.ndarray,
    faces: Sequence[Sequence[int]],
    l_char: float,
    checks: bool = True,
) -> Tuple[np.ndarray, List[List[int]], np.ndarray]:
    """完整加载期预处理：焊接、三角化、可选水密/朝向校验、壳体分组。"""
    scale = max(1.0, float(l_char))
    tol_weld = 1e-9 * scale       # 焊接容差
    tol_plane = 1e-8 * scale      # 四边形平面性容差

    wverts, remap = weld_vertices(verts, tol_weld)

    wfaces = [[int(remap[i]) for i in f] for f in faces]

    polys = prepare_faces(wverts, wfaces, verts, tol_plane, face_error=checks)

    if checks:
        check_watertight(polys)

        v_signed = signed_volume(wverts, polys)
        if v_signed <= 0.0:
            if v_signed >= -1e-18:
                raise FKError(Status.E_MESH, "有符号体积为零：网格无体积（薄壳/开口）")
            polys = flip_faces(polys)
            v_signed = -v_signed
        if v_signed <= 0.0:
            raise FKError(Status.E_MESH, f"有符号体积非法：{v_signed}")

    shells = shell_ids(wverts, polys)
    return wverts, polys, shells


__all__ = [
    "bbox_scale",
    "weld_vertices",
    "prepare_faces",
    "check_watertight",
    "signed_volume",
    "flip_faces",
    "shell_ids",
    "validate_mesh",
]

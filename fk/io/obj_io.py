"""最小 OBJ 解析器：只读取 v 与 f，其余记录忽略。

f 支持 ``1 2 3``、``1/1 2/2 3/3``、``1//1 ...``、``1/1/1 ...``，
负索引按 OBJ 规范相对当前顶点数解释。
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

from ..types import FKError, Status


def _parse_face_index(token: str, n_verts: int, lineno: int, path: str) -> int:
    """把 ``f`` 的一个顶点 token 转成 0 基索引；越界/非法抛 E_IO。"""
    head = token.split("/", 1)[0]
    try:
        raw = int(head)
    except ValueError:
        raise FKError(Status.E_IO, f"{path}:{lineno} 面索引非法：{token!r}")

    if raw == 0:
        raise FKError(Status.E_IO, f"{path}:{lineno} 面索引不能为 0（OBJ 从 1 开始）")
    # 负索引：相对当前顶点数（-1 → 最后一个）
    idx = raw - 1 if raw > 0 else n_verts + raw
    if idx < 0 or idx >= n_verts:
        raise FKError(
            Status.E_IO,
            f"{path}:{lineno} 面索引 {raw} 越界（当前顶点数 {n_verts}）",
        )
    return idx


def read_obj(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    """读取 OBJ 文件。

    Returns:
        verts: (V,3) float64 顶点坐标（未缩放）
        faces: 面列表，每个面是 0 基顶点索引列表（保留原始多边形边数）

    Raises:
        FKError(E_IO): 文件不存在、无法读取、或记录格式非法
    """
    if not os.path.isfile(path):
        raise FKError(Status.E_IO, f"OBJ 文件不存在：{path}")

    verts: List[List[float]] = []
    faces: List[List[int]] = []

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue

                tok = s.split()
                key = tok[0]

                if key == "v":
                    if len(tok) < 4:
                        raise FKError(Status.E_IO, f"{path}:{lineno} 顶点记录字段不足：{s!r}")
                    try:
                        verts.append([float(tok[1]), float(tok[2]), float(tok[3])])
                    except ValueError:
                        raise FKError(Status.E_IO, f"{path}:{lineno} 顶点坐标非法：{s!r}")

                elif key == "f":
                    if len(tok) < 4:
                        raise FKError(
                            Status.E_IO,
                            f"{path}:{lineno} 面至少需要 3 个顶点，收到 {len(tok) - 1} 个",
                        )
                    idx = [
                        _parse_face_index(t, len(verts), lineno, path)
                        for t in tok[1:]
                    ]
                    faces.append(idx)
    except OSError as exc:
        raise FKError(Status.E_IO, f"无法读取 OBJ 文件 {path}：{exc}")

    if not verts:
        raise FKError(Status.E_IO, f"{path} 中没有顶点（v）记录")
    if not faces:
        raise FKError(Status.E_IO, f"{path} 中没有面（f）记录")

    return np.asarray(verts, dtype=np.float64), faces


__all__ = ["read_obj"]

"""建系、初始放置与位姿构造。

全局系：原点静水面、Z 向上、X 沿波向、Y=Z×X；随体系原点在体积形心。
r_G(t) = r_G0 + [0,0,ζ]，R_BG(t) = R_y(θ)·R_BG0。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from fk.types import Pose, Status

from .types import MotionCase, MotionError

# 允许的对称轴取值（大小写不敏感）
AXIS_CHOICES: Tuple[str, ...] = ("z", "x", "y", "-z", "-x", "-y")


def R_y(theta: float) -> np.ndarray:
    """绕全局 +Y 的右手旋转；θ>0 时物体 +X 端向下。"""
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64
    )


def axis_vector(axis: str, flip: bool = False) -> np.ndarray:
    if not isinstance(axis, str):
        raise MotionError(Status.E_CONFIG, f"obj.axis 必须是 {AXIS_CHOICES} 之一，收到 {axis!r}")
    key = axis.strip().lower()
    if key not in AXIS_CHOICES:
        raise MotionError(Status.E_CONFIG, f"obj.axis 必须是 {AXIS_CHOICES} 之一，收到 {axis!r}")
    sign = -1.0 if key.startswith("-") else 1.0
    vec = np.zeros(3, dtype=np.float64)
    vec["xyz".index(key[-1])] = sign * (-1.0 if flip else 1.0)
    return vec


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把单位向量 a 转到单位向量 b 的最小旋转（Rodrigues）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        # 反向：绕任一与 a 垂直的轴转 180°
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def rotation_to_z(axis: str = "z", flip: bool = False) -> np.ndarray:
    """返回 R_BG0：把 OBJ 的 axis 轴转到全局 +Z。"""
    vec = axis_vector(axis, flip=flip)
    R = _rotation_between(vec, np.array([0.0, 0.0, 1.0]))
    # 数值上再正交化一次，保证 Pose.validate 的 1e-8 判据一定通过
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0.0:      # 理论上不会发生，兜底
        u[:, -1] *= -1.0
        R = u @ vt
    return R


def body_vertices(model: Any) -> np.ndarray:
    body = getattr(model, "body", None)
    verts = getattr(body, "verts", None)
    if verts is None:
        verts = getattr(model, "verts", None)
    if verts is None:
        raise MotionError(Status.E_CONFIG, "模型没有顶点数据（需要 fk.FKModel 或 BodyModel）")
    return np.asarray(verts, dtype=np.float64)


def body_z_extent(model: Any, R_BG0: np.ndarray) -> Tuple[float, float]:
    uz = np.asarray(R_BG0, dtype=np.float64)[2, :]
    proj = body_vertices(model) @ uz
    return float(proj.min()), float(proj.max())


def initial_centroid_position(
    model: Any,
    draft: float,
    R_BG0: np.ndarray,
    x: float = 0.0,
    y: float = 0.0,
) -> np.ndarray:
    """按吃水放置：物体最低点落在 z=-draft。"""
    draft = float(draft)
    if not math.isfinite(draft) or draft < 0.0:
        raise MotionError(Status.E_CONFIG, f"obj.draft 必须 >= 0，收到 {draft}")
    z_min, _ = body_z_extent(model, R_BG0)
    return np.array([float(x), float(y), -draft - z_min], dtype=np.float64)


def build_pose_from(q: Any, r_G0: np.ndarray, R_BG0: np.ndarray) -> Pose:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size != 2:
        raise MotionError(Status.E_CONFIG, f"q 必须是 [ζ, θ] 两个分量，收到 {arr.size}")
    r_G = np.asarray(r_G0, dtype=np.float64) + np.array([0.0, 0.0, arr[0]])
    R_BG = R_y(float(arr[1])) @ np.asarray(R_BG0, dtype=np.float64)
    return Pose(r_ref_G=r_G, R_BG=R_BG)


def build_pose(q: Any, case: MotionCase) -> Pose:
    return build_pose_from(q, case.r_G0, case.R_BG0)


def describe_placement(
    model: Any, R_BG0: np.ndarray, r_G0: np.ndarray, draft: float
) -> Dict[str, float]:
    z_min, z_max = body_z_extent(model, R_BG0)
    verts = body_vertices(model)
    return {
        "body_x_min": float(verts[:, 0].min()),
        "body_x_max": float(verts[:, 0].max()),
        "body_y_min": float(verts[:, 1].min()),
        "body_y_max": float(verts[:, 1].max()),
        "body_z_min": float(verts[:, 2].min()),
        "body_z_max": float(verts[:, 2].max()),
        "global_z_min": z_min + float(r_G0[2]),
        "global_z_max": z_max + float(r_G0[2]),
        "r_G0_x": float(r_G0[0]),
        "r_G0_y": float(r_G0[1]),
        "r_G0_z": float(r_G0[2]),
        "draft": float(draft),
    }


__all__ = [
    "AXIS_CHOICES",
    "R_y",
    "axis_vector",
    "rotation_to_z",
    "body_vertices",
    "body_z_extent",
    "initial_centroid_position",
    "build_pose",
    "build_pose_from",
    "describe_placement",
]

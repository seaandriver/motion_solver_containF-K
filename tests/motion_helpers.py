"""运动求解器测试辅助：临时网格与解析参考解。"""

from __future__ import annotations

import atexit
import math
import os
import shutil
import tempfile
from typing import List

import numpy as np

from motion.placement import rotation_to_z

_TEMP_DIRS: List[str] = []


def _make_temp_dir() -> str:
    path = tempfile.mkdtemp(prefix="motion_test_")
    _TEMP_DIRS.append(path)
    return path


@atexit.register
def _cleanup_temp_dirs() -> None:
    for path in _TEMP_DIRS:
        shutil.rmtree(path, ignore_errors=True)
    _TEMP_DIRS.clear()


def cylinder_obj_text(
    radius: float,
    height: float,
    segments: int = 96,
    axis: str = "z",
) -> str:
    if radius <= 0.0 or height <= 0.0:
        raise ValueError("radius / height 必须 > 0")
    n = max(int(segments), 8)
    hz = 0.5 * height

    ang = 2.0 * math.pi * np.arange(n) / n
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)

    verts = np.vstack(
        [
            np.column_stack([ring, np.full(n, -hz)]),   # 1..n     底环
            np.column_stack([ring, np.full(n, hz)]),    # n+1..2n  顶环
            np.array([[0.0, 0.0, -hz]]),                # 2n+1     底心
            np.array([[0.0, 0.0, hz]]),                 # 2n+2     顶心
        ]
    )

    R = rotation_to_z(axis)                 # axis → +Z
    verts = verts @ R                       # 等价于 (Rᵀ·v)；把 +Z 转回 axis

    lines = [f"# motion test cylinder r={radius} h={height} axis={axis}"]
    lines += [f"v {x:.17g} {y:.17g} {z:.17g}" for (x, y, z) in verts]

    c_bot, c_top = 2 * n + 1, 2 * n + 2
    faces = []
    for i in range(n):
        j = (i + 1) % n
        b_i, b_j = i + 1, j + 1
        t_i, t_j = n + i + 1, n + j + 1
        faces.append((c_bot, b_j, b_i))          # 底盘，外法向 −z
        faces.append((c_top, t_i, t_j))          # 顶盘，外法向 +z
        faces.append((b_i, b_j, t_j, t_i))       # 侧壁，外法向朝外
    lines += ["f " + " ".join(str(k) for k in f) for f in faces]
    return "\n".join(lines) + "\n"


def write_cylinder(
    radius: float,
    height: float,
    directory: str = None,
    name: str = "cylinder.obj",
    segments: int = 96,
    axis: str = "z",
) -> str:
    directory = directory or _make_temp_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(cylinder_obj_text(radius, height, segments=segments, axis=axis))
    return path


def bessel_j0(x: float) -> float:
    term = 1.0
    acc = 1.0
    for m in range(1, 80):
        term *= -((x / 2.0) ** 2) / (m * m)
        acc += term
        if abs(term) < 1e-18 * max(abs(acc), 1.0):
            break
    return acc


def bessel_j1(x: float) -> float:
    term = x / 2.0
    acc = term
    for m in range(1, 80):
        term *= -((x / 2.0) ** 2) / (m * (m + 1))
        acc += term
        if abs(term) < 1e-18 * max(abs(acc), 1.0):
            break
    return acc


def reference_fz_full_submerged_cylinder(
    radius: float,
    z_bottom: float,
    z_top: float,
    rho: float,
    g: float,
    amp: float,
    wavelength: float,
    phase: float,
) -> float:
    k = 2.0 * math.pi / wavelength
    coef = rho * g * amp * math.cos(phase) * 2.0 * math.pi * radius * bessel_j1(k * radius) / k
    return float(coef * (math.exp(k * z_bottom) - math.exp(k * z_top)))


_CYL_PATH = None
_MODEL_CACHE = {}


def default_cylinder_path() -> str:
    global _CYL_PATH
    if _CYL_PATH is None:
        _CYL_PATH = write_cylinder(0.05, 0.15, name="cyl_r005_h015.obj", segments=96)
    return _CYL_PATH


_BOX_PATH = None


def box_obj_text(lx: float, ly: float, lz: float) -> str:
    verts = [
        (0.0, 0.0, 0.0),
        (lx, 0.0, 0.0),
        (lx, ly, 0.0),
        (0.0, ly, 0.0),
        (0.0, 0.0, lz),
        (lx, 0.0, lz),
        (lx, ly, lz),
        (0.0, ly, lz),
    ]
    faces = [
        (1, 4, 3, 2),   # bottom −z
        (5, 6, 7, 8),   # top    +z
        (1, 2, 6, 5),   # front  −y
        (2, 3, 7, 6),   # right  +x
        (3, 4, 8, 7),   # back   +y
        (4, 1, 5, 8),   # left   −x
    ]
    lines = ["# motion test box"]
    lines += [f"v {x:.17g} {y:.17g} {z:.17g}" for (x, y, z) in verts]
    lines += ["f " + " ".join(str(i) for i in f) for f in faces]
    return "\n".join(lines) + "\n"


def write_box_path(lx: float, ly: float, lz: float, name: str = "box.obj") -> str:
    directory = _make_temp_dir()
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(box_obj_text(lx, ly, lz))
    return path


def default_box_path() -> str:
    global _BOX_PATH
    if _BOX_PATH is None:
        _BOX_PATH = write_box_path(0.2, 0.2, 0.2, name="box_020.obj")
    return _BOX_PATH


def get_model(density: float = 500.0, path: str = None, mesh_scale: float = 1.0):
    from fk import FKModel

    obj_path = path or default_cylinder_path()
    key = (obj_path, float(density), float(mesh_scale))
    model = _MODEL_CACHE.get(key)
    if model is None:
        model = FKModel.from_file(obj_path, density=density, mesh_scale=mesh_scale, validate=True)
        _MODEL_CACHE[key] = model
    return model


def make_config(**overrides):
    from motion.config import MotionConfig

    scalars = {
        key: overrides.pop(key)
        for key in ("A33", "A55", "A35", "B33", "B55", "B35")
        if key in overrides
    }
    params = dict(
        obj_path=default_cylinder_path(),
        density=500.0,
        draft=0.075,
        amplitude=0.02,
        wavelength=1.0,
        dt=0.01,
        t_end=0.2,
        rho=1000.0,
        g=9.81,
        phase=0.0,
        csv_path="",
    )
    params.update(overrides)
    cfg = MotionConfig(**params)
    return cfg.with_changes(**scalars) if scalars else cfg


def make_box_config(**overrides):
    params = dict(
        obj_path=default_box_path(),
        density=500.0,
        draft=0.1,
        amplitude=0.01,
        wavelength=4.0,
        dt=0.002,
        t_end=0.02,
        rho=1000.0,
        g=9.81,
        phase=0.0,
        csv_path="",
    )
    params.update(overrides)
    return make_config(**params)


def make_case(**overrides):
    from motion.case import load_case

    return load_case(make_config(**overrides))



__all__ = [
    "cylinder_obj_text",
    "write_cylinder",
    "bessel_j0",
    "bessel_j1",
    "reference_fz_full_submerged_cylinder",
]

"""时间推进与 CSV 输出（单个文件，边算边写，不产生中间文件）。"""

from __future__ import annotations

import csv
import os
import time
from typing import Any, Callable, Iterable, List, Optional

import numpy as np

from fk.types import Status

from .dynamics import build_lhs_inv, rhs
from .integrator import rk4_step
from .placement import build_pose
from .types import MotionCase, MotionError, MotionSummary, StepRecord

# CSV 列（顺序固定）
CSV_COLUMNS: List[str] = [
    "t",
    "q_zeta",
    "q_theta",
    "qd_zeta",
    "qd_theta",
    "qdd_zeta",
    "qdd_theta",
    "Fz_dyn",
    "My_dyn",
    "Fz_buoy",
    "My_buoy",
    "Fz_buoy_calc",
    "My_buoy_calc",
    "Fz_diff",
    "My_diff",
    "Fz_grav",
    "My_grav",
    "Fz_total",
    "My_total",
    "wetted_volume",
    "wetted_area",
    "status",
    "converged",
]


def record_row(rec: StepRecord) -> List[Any]:
    total = rec.Q_total
    res = rec.res
    return [
        rec.t,
        rec.y[0],
        rec.y[1],
        rec.y[2],
        rec.y[3],
        rec.qdd[0],
        rec.qdd[1],
        rec.Q_fk[0],
        rec.Q_fk[1],
        rec.Q_buoy[0],
        rec.Q_buoy[1],
        rec.Q_buoy_calc[0],
        rec.Q_buoy_calc[1],
        rec.Q_diff[0],
        rec.Q_diff[1],
        rec.Q_grav[0],
        rec.Q_grav[1],
        total[0],
        total[1],
        0.0 if res is None else res.wetted_volume,
        0.0 if res is None else res.wetted_area,
        rec.status_name,
        "" if res is None else int(bool(res.converged)),
    ]


def _open_csv(path: str):
    """打开 CSV 写入器，自动建目录。"""
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    fh = open(path, "w", encoding="utf-8", newline="")
    writer = csv.writer(fh, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    return fh, writer


def write_csv(path: str, records: Iterable[StepRecord]) -> None:
    """把记录写成 CSV（测试/后处理用）。"""
    fh, writer = _open_csv(path)
    try:
        for rec in records:
            writer.writerow(record_row(rec))
    finally:
        fh.close()


def _make_record(
    step: int, total: int, t: float, y: np.ndarray, f, elapsed: float
) -> StepRecord:
    return StepRecord(
        step=step,
        total_steps=total,
        t=float(t),
        y=np.array(y, dtype=np.float64, copy=True),
        qdd=np.array(f.qdd, dtype=np.float64, copy=True),
        Q_fk=np.array(f.Q_fk, dtype=np.float64, copy=True),
        Q_buoy=np.array(f.Q_buoy, dtype=np.float64, copy=True),
        Q_buoy_calc=np.array(f.Q_buoy_calc, dtype=np.float64, copy=True),
        Q_grav=np.array(f.Q_grav, dtype=np.float64, copy=True),
        Q_diff=np.array(f.Q_diff, dtype=np.float64, copy=True),
        res=f.res,
        elapsed_s=float(elapsed),
    )


def simulate(
    case: MotionCase,
    progress: Optional[Callable[[StepRecord], None]] = None,
    keep_records: bool = False,
) -> MotionSummary:
    """固定步长 RK4 从 t=0 推进到 t_end。

    每步 4 次 F-K：步首复用上一步末的收尾求值（k1），再算 k2/k3/k4。
    """
    if not (case.dt > 0.0) or not np.isfinite(case.dt):
        raise MotionError(Status.E_CONFIG, f"time.dt 必须 > 0，收到 {case.dt}")
    if not (case.t_end > 0.0) or not np.isfinite(case.t_end):
        raise MotionError(Status.E_CONFIG, f"time.t_end 必须 > 0，收到 {case.t_end}")

    total = case.n_steps
    if total < 1:
        raise MotionError(
            Status.E_CONFIG, f"t_end/dt = {case.t_end / case.dt:.6g} 不足一个时间步"
        )

    lhs_inv = build_lhs_inv(case)
    t_wall = time.perf_counter()

    summary = MotionSummary(
        total_steps=total, t_end=case.t_end, dt=case.dt, csv_path=case.csv_path
    )

    y = np.concatenate(
        [
            np.asarray(case.q0, dtype=np.float64),
            np.asarray(case.qd0, dtype=np.float64),
        ]
    )
    if not case.enable_pitch:
        y[1] = 0.0
        y[3] = 0.0
    n_fk = 0
    f = rhs(0.0, y, case, lhs_inv)          # t=0 收尾求值，也是第 1 步的 k1
    n_fk += 1
    # t=0 静水残差（只反映吃水/密度是否匹配）
    still = case.model.buoyancy(build_pose(y[:2], case), case.flow, case.fk_options)
    summary.static_residual = np.array(
        [
            still.F_buoy[2] - case.mass * case.g,
            still.M_buoy[1] if case.enable_pitch else 0.0,
        ]
    )

    fh = None
    writer = None
    if case.csv_path:
        fh, writer = _open_csv(case.csv_path)

    last_flush = time.perf_counter()
    try:
        rec = _make_record(0, total, 0.0, y, f, time.perf_counter() - t_wall)
        if writer is not None:
            writer.writerow(record_row(rec))
        if keep_records:
            summary.records.append(rec)
        if progress is not None:
            progress(rec)

        t = 0.0
        for step in range(1, total + 1):
            y = rk4_step(t, y, case.dt, case, lhs_inv, f0=f)
            t = step * case.dt                 # 避免累加舍入漂移
            n_fk += 3                          # k2/k3/k4；k1 复用上一步收尾
            f = rhs(t, y, case, lhs_inv)
            n_fk += 1

            rec = _make_record(step, total, t, y, f, time.perf_counter() - t_wall)
            summary.steps = step
            if writer is not None:
                writer.writerow(record_row(rec))
            if keep_records:
                summary.records.append(rec)

            summary.max_abs_zeta = max(summary.max_abs_zeta, abs(float(y[0])))
            summary.max_abs_theta = max(summary.max_abs_theta, abs(float(y[1])))
            summary.max_abs_qdd = max(
                summary.max_abs_qdd, float(np.max(np.abs(rec.qdd)))
            )
            if f.res is not None:
                summary.max_wetted_volume = max(
                    summary.max_wetted_volume, float(f.res.wetted_volume)
                )
                if not f.res.converged:
                    summary.n_not_converged += 1

            if progress is not None:
                progress(rec)

            finite = bool(np.all(np.isfinite(y)) and np.all(np.isfinite(rec.qdd)))
            summary.finite = summary.finite and finite
            now = time.perf_counter()
            if writer is not None and now - last_flush >= 1.0:
                fh.flush()
                last_flush = now
            if not finite:
                raise MotionError(
                    Status.E_NUMERICAL,
                    f"t = {t:.6g} s 出现 NaN/Inf（检查网格尺度、波幅、位姿与 A/B 输入）",
                )
    except KeyboardInterrupt:
        summary.interrupted = True
    finally:
        if fh is not None:
            fh.close()

    summary.n_fk_calls = n_fk
    summary.elapsed_s = time.perf_counter() - t_wall
    return summary


__all__ = ["CSV_COLUMNS", "record_row", "write_csv", "simulate"]

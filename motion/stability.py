"""静稳性诊断：用静水浮力中心差分估计静刚度。

C33 = -dF_buoy,z/dζ，C55 = -dM_buoy,y/dθ，GM = C55/(ρgV_wet)；只做诊断，
不参与时间推进。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from fk.types import FlowField, Status

from .placement import build_pose
from .types import MotionCase, MotionError


@dataclass(frozen=True)
class StabilityEstimate:
    C33: float
    C55: float
    GM: float
    wetted_volume: float
    heave_stable: bool
    pitch_stable: bool

    @property
    def note(self) -> str:
        if self.heave_stable and self.pitch_stable:
            return "静稳定"
        bad = []
        if not self.heave_stable:
            bad.append("垂荡")
        if not self.pitch_stable:
            bad.append("纵摇")
        return "静不稳定（" + "、".join(bad) + "）"


def estimate_stiffness(case: MotionCase, dq: float = 1e-3) -> StabilityEstimate:
    """静水中心差分；dq 为垂荡 [m] / 纵摇 [rad] 步长。"""
    dq = float(dq)
    if not (dq > 0.0):
        raise MotionError(Status.E_CONFIG, f"差分步长必须 > 0，收到 {dq}")
    static = FlowField(
        rho=case.flow.rho,
        g=case.flow.g,
        amplitude=0.0,
        wavelength=case.flow.wavelength,
        phase=case.flow.phase,
    )

    def buoy(q: Tuple[float, float]) -> Tuple[float, float, float]:
        pose = build_pose(q, case)
        res = case.model.buoyancy(pose, static, case.fk_options)
        if not res.ok:
            raise MotionError(res.status, f"静水浮力计算失败：{res.message}")
        return float(res.F_buoy[2]), float(res.M_buoy[1]), float(res.wetted_volume)

    f_p, _, v_p = buoy((dq, 0.0))
    f_m, _, v_m = buoy((-dq, 0.0))
    _, m_p, _ = buoy((0.0, dq))
    _, m_m, _ = buoy((0.0, -dq))

    C33 = -(f_p - f_m) / (2.0 * dq)
    C55 = -(m_p - m_m) / (2.0 * dq)
    volume = 0.5 * (v_p + v_m)
    gm = C55 / (case.rho * case.g * volume) if volume > 0.0 else float("nan")

    return StabilityEstimate(
        C33=float(C33),
        C55=float(C55),
        GM=float(gm),
        wetted_volume=float(volume),
        heave_stable=C33 > 0.0,
        pitch_stable=C55 > 0.0,
    )


def describe_stability(est: Optional[StabilityEstimate]) -> str:
    if est is None:
        return "静稳性：未计算"
    return (
        f"静稳性：C33={est.C33:.6g} N/m，C55={est.C55:.6g} N·m/rad，"
        f"GM={est.GM:.6g} m → {est.note}"
    )


__all__ = ["StabilityEstimate", "estimate_stiffness", "describe_stability"]

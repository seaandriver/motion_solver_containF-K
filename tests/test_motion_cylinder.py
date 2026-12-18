"""圆柱算例端到端一致性：运动求解器的位姿/波场 → F-K 解析参考解。

- 全浸圆柱的 Fz_dyn 与 Bessel 闭式解对比（坐标、相位、深度衰减全部参与）；
- t = T/2 时 Fz 反号（η = a·cos(ωt − kX + ε) 的相位口径）；
- 半浸圆柱静水平衡 Q_buoy + Q_grav ≈ 0，湿体积 = V/2，且垂荡不产生纵摇力矩。
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from fk.types import FKOptions, FlowField

from motion.dynamics import fk_forces
from motion.placement import build_pose
from motion.types import HydroCoeffs, MotionCase
from tests.motion_helpers import (
    bessel_j1,
    get_model,
    reference_fz_full_submerged_cylinder,
    write_cylinder,
)

RHO = 1000.0
G = 9.81
RADIUS = 0.05
HEIGHT = 0.15


def _case(flow: FlowField, z_G: float, model=None) -> MotionCase:
    return MotionCase(
        model=model if model is not None else get_model(),
        r_G0=np.array([0.0, 0.0, z_G]),
        R_BG0=np.eye(3),
        hydro=HydroCoeffs(),
        flow=flow,
        fk_options=FKOptions(),
        dt=0.01,
        t_end=0.01,
        q0=np.zeros(2),
        qd0=np.zeros(2),
    )


class TestCylinderFkConsistency(unittest.TestCase):

    def test_fully_submerged_fz_matches_bessel(self) -> None:
        flow = FlowField(rho=RHO, g=G, amplitude=0.02, wavelength=1.0, phase=0.3)
        z_G = -0.2
        case = _case(flow, z_G)
        t = 0.37

        Q_fk, _, res = fk_forces(case, build_pose([0.0, 0.0], case), t)
        self.assertTrue(res.ok, res.message)

        reference = reference_fz_full_submerged_cylinder(
            RADIUS,
            z_G - 0.5 * HEIGHT,
            z_G + 0.5 * HEIGHT,
            RHO,
            G,
            flow.amplitude,
            flow.wavelength,
            phase=flow.omega * t + flow.phase,   # x_G = 0
        )
        self.assertLess(abs((Q_fk[0] - reference) / reference), 3e-3)
        self.assertLess(abs(res.F_dyn[1]), 1e-9)
        self.assertLess(abs(res.M_dyn[0]), 1e-9)

    def test_half_period_sign_flip(self) -> None:
        flow = FlowField(rho=RHO, g=G, amplitude=0.02, wavelength=1.0, phase=0.3)
        case = _case(flow, -0.2)
        pose = build_pose([0.0, 0.0], case)
        f0, _, _ = fk_forces(case, pose, 0.0)
        f1, _, _ = fk_forces(case, pose, 0.5 * flow.period)
        self.assertGreater(abs(f0[0]), 1e-3)
        self.assertAlmostEqual(float(f1[0] / f0[0]), -1.0, places=9)

    def test_mesh_convergence(self) -> None:
        flow = FlowField(rho=RHO, g=G, amplitude=0.02, wavelength=1.0, phase=0.3)
        t = 0.37
        reference = reference_fz_full_submerged_cylinder(
            RADIUS, -0.275, -0.125, RHO, G, flow.amplitude, flow.wavelength,
            phase=flow.omega * t + flow.phase,
        )
        errors = []
        for seg in (32, 64):
            path = write_cylinder(RADIUS, HEIGHT, name=f"cyl_conv_{seg}.obj", segments=seg)
            case = _case(flow, -0.2, model=get_model(path=path))
            Q_fk, _, _ = fk_forces(case, build_pose([0.0, 0.0], case), t)
            errors.append(abs((Q_fk[0] - reference) / reference))
        self.assertGreater(errors[0], errors[1])
        self.assertLess(errors[1], 2.0e-3)

    def test_surface_piercing_buoyancy_calc_and_instant(self) -> None:
        flow = FlowField(rho=RHO, g=G, amplitude=0.02, wavelength=1.0, phase=0.0)
        case = _case(flow, 0.0)              # 形心在平均水面 → 半浸圆柱
        pose = build_pose([0.0, 0.0], case)
        Q_fk, Q_buoy, res = fk_forces(case, pose, 0.0)

        mg = case.mass * G
        k = flow.k
        factor = 2.0 * bessel_j1(k * RADIUS) / (k * RADIUS)
        c_a = RHO * G * math.pi * RADIUS * RADIUS * flow.amplitude * factor
        depth = 0.5 * HEIGHT

        # 计算浮力：−ρgZ 积分，q=0 时为静水浮力 mg
        self.assertAlmostEqual(float(res.F_buoy_calc[2]) / mg, 1.0, places=9)
        # 瞬时浮力额外包含水线面波面项 ρgη
        self.assertAlmostEqual(float(res.F_buoy[2]) - mg, c_a, delta=2.0e-3)
        self.assertAlmostEqual(float(Q_buoy[0]) - mg, c_a, delta=2.0e-3)
        # 动压力：底面 p_dyn 积分（含深度衰减与 Bessel 因子）
        expected_dyn = c_a * math.exp(-k * depth)
        self.assertAlmostEqual(float(Q_fk[0]), expected_dyn, delta=5.0e-3)
        # 参与运动方程的总波致垂荡力不再含 ρgη 双计项
        total_wave = float(Q_fk[0] + res.F_buoy_calc[2] - mg)
        self.assertAlmostEqual(total_wave, expected_dyn, delta=5.0e-3)


class TestCylinderHydrostatics(unittest.TestCase):

    def test_balanced_at_half_draft(self) -> None:
        model = get_model()
        static = FlowField(rho=RHO, g=G, amplitude=0.0, wavelength=1.0, phase=0.0)
        case = _case(static, 0.0, model=model)      # 形心在水面 → 半浸
        Q_fk, Q_buoy, res = fk_forces(case, build_pose([0.0, 0.0], case), 0.0)

        self.assertLess(abs(Q_fk[0]), 1e-12)
        residual = Q_buoy[0] + (-case.mass * case.g)
        self.assertLess(abs(residual) / (case.mass * case.g), 1e-9)
        self.assertAlmostEqual(res.wetted_volume / (model.volume / 2.0), 1.0, places=9)
        self.assertLess(abs(Q_buoy[1]), 1e-12)

    def test_heave_has_no_pitch_moment(self) -> None:
        model = get_model()
        static = FlowField(rho=RHO, g=G, amplitude=0.0, wavelength=1.0, phase=0.0)
        case = _case(static, 0.0, model=model)
        Q_fk, Q_buoy, res = fk_forces(case, build_pose([0.01, 0.0], case), 0.0)
        self.assertGreater(abs(Q_buoy[0]), 1e-3)
        self.assertLess(abs(res.M_buoy[1]), 1e-10 * max(abs(Q_buoy[0]), 1.0))
        self.assertLess(abs(Q_buoy[1]) / max(abs(Q_buoy[0]), 1.0), 1e-10)


if __name__ == "__main__":
    unittest.main()

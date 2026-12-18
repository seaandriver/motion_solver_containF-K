"""运动求解器：波浪广义加速度、质量矩阵、F-K 力包装与运动方程右端。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from fk.flow.wave import surface_elevation
from fk.types import FlowField, Status

from motion.dynamics import build_lhs_inv, fk_forces, mass_matrix, rhs, system_matrix
from motion.diffraction import wave_generalized_acceleration, wave_generalized_velocity
from motion.placement import build_pose
from motion.types import HydroCoeffs, MotionError
from tests.motion_helpers import make_case, make_box_config


class TestWaveAcceleration(unittest.TestCase):

    def setUp(self) -> None:
        self.flow = FlowField(rho=1000.0, g=9.81, amplitude=0.02, wavelength=1.0, phase=0.3)
        self.t = 1.7
        self.r_G = np.array([0.12, -0.05, 0.08])

    def test_matches_closed_form(self) -> None:
        a_w = wave_generalized_acceleration(self.flow, self.t, self.r_G)
        k, omega, amp = self.flow.k, self.flow.omega, self.flow.amplitude
        phase = omega * self.t + self.flow.phase - k * self.r_G[0]
        decay = amp * math.exp(k * self.r_G[2])
        self.assertAlmostEqual(a_w[0], -omega**2 * decay * math.cos(phase), places=12)
        self.assertAlmostEqual(a_w[1], -omega**2 * decay * k * math.sin(phase), places=12)

    def test_consistent_with_fk_surface_elevation(self) -> None:
        h = 1e-4
        eta = lambda tt: surface_elevation(self.flow, tt, float(self.r_G[0]))
        eta_tt = (eta(self.t + h) - 2.0 * eta(self.t) + eta(self.t - h)) / (h * h)
        a_z = wave_generalized_acceleration(self.flow, self.t, self.r_G)[0]
        expected = eta_tt * math.exp(self.flow.k * self.r_G[2])
        self.assertAlmostEqual(float(a_z), expected, delta=1e-6)

    def test_zero_amplitude(self) -> None:
        static = FlowField(rho=1000.0, g=9.81, amplitude=0.0, wavelength=1.0, phase=0.3)
        np.testing.assert_array_equal(
            wave_generalized_acceleration(static, 1.7, self.r_G), np.zeros(2)
        )


class TestWaveVelocity(unittest.TestCase):

    def setUp(self) -> None:
        self.flow = FlowField(rho=1000.0, g=9.81, amplitude=0.02, wavelength=1.0, phase=0.3)
        self.t = 1.7
        self.r_G = np.array([0.12, -0.05, 0.08])

    def test_matches_closed_form(self) -> None:
        v_w = wave_generalized_velocity(self.flow, self.t, self.r_G)
        k, omega, amp = self.flow.k, self.flow.omega, self.flow.amplitude
        phase = omega * self.t + self.flow.phase - k * self.r_G[0]
        decay = amp * math.exp(k * self.r_G[2])
        self.assertAlmostEqual(v_w[0], -omega * decay * math.sin(phase), places=12)
        self.assertAlmostEqual(v_w[1], omega * k * decay * math.cos(phase), places=12)

    def test_pitch_velocity_is_heave_velocity_gradient(self) -> None:
        h = 1e-6
        r_plus = self.r_G.copy()
        r_minus = self.r_G.copy()
        r_plus[0] += h
        r_minus[0] -= h
        v_z_plus = wave_generalized_velocity(self.flow, self.t, r_plus)[0]
        v_z_minus = wave_generalized_velocity(self.flow, self.t, r_minus)[0]
        gradient_x = (v_z_plus - v_z_minus) / (2.0 * h)
        v_theta = wave_generalized_velocity(self.flow, self.t, self.r_G)[1]
        self.assertAlmostEqual(v_theta, gradient_x, places=8)

    def test_zero_amplitude(self) -> None:
        static = FlowField(rho=1000.0, g=9.81, amplitude=0.0, wavelength=1.0, phase=0.3)
        np.testing.assert_array_equal(
            wave_generalized_velocity(static, 1.7, self.r_G), np.zeros(2)
        )


class TestMassMatrix(unittest.TestCase):

    def test_diag(self) -> None:
        case = make_case()
        M = mass_matrix(case)
        self.assertAlmostEqual(M[0, 0], case.model.mass, places=15)
        self.assertAlmostEqual(M[1, 1], float(case.model.inertia[1, 1]), places=15)
        self.assertEqual(M[0, 1], 0.0)
        np.testing.assert_allclose(system_matrix(case), M + case.hydro.A)

    def test_inertia_axis_x_object(self) -> None:
        from tests.motion_helpers import write_cylinder

        path = write_cylinder(0.05, 0.15, name="cyl_axis_x2.obj", segments=32, axis="x")
        case = make_case(obj_path=path, axis="x", draft=0.06)
        self.assertAlmostEqual(case.inertia_yy, float(case.model.inertia[1, 1]), places=12)

    def test_heave_only_matrices_and_lhs(self) -> None:
        case = make_case(
            enable_pitch=False, A33=1.5, A55=0.05, A35=0.2, B33=0.4, B55=0.002, B35=0.03
        )
        self.assertEqual(mass_matrix(case).shape, (1, 1))
        self.assertAlmostEqual(mass_matrix(case)[0, 0], case.mass, places=15)
        np.testing.assert_allclose(system_matrix(case), [[case.mass + 1.5]])
        inv = build_lhs_inv(case)
        self.assertEqual(inv.shape, (1, 1))
        self.assertAlmostEqual(inv[0, 0], 1.0 / (case.mass + 1.5), places=12)

    def test_heave_only_negative_mass_rejected(self) -> None:
        base = make_case()
        case = make_case(enable_pitch=False, A33=-base.mass)
        with self.assertRaises(MotionError):
            build_lhs_inv(case)


class TestFkForces(unittest.TestCase):

    def test_matches_direct_compute(self) -> None:
        case = make_case(amplitude=0.02, wavelength=1.0)
        pose = build_pose([0.01, 0.02], case)
        t = 0.37
        Q_fk, Q_buoy, res = fk_forces(case, pose, t)
        direct = case.model.compute(pose, t, case.flow, case.fk_options)
        self.assertTrue(direct.ok, direct.message)
        self.assertEqual(Q_fk[0], direct.F_dyn[2])
        self.assertEqual(Q_fk[1], direct.M_dyn[1])
        self.assertEqual(Q_buoy[0], direct.F_buoy[2])
        self.assertEqual(Q_buoy[1], direct.M_buoy[1])
        self.assertNotEqual(float(direct.F_buoy_calc[2]), float(direct.F_buoy[2]))
        self.assertEqual(res.status, Status.OK)

    def test_repeatable(self) -> None:
        case = make_case()
        pose = build_pose([0.005, -0.01], case)
        r1 = case.model.compute(pose, 0.21, case.flow, case.fk_options)
        r2 = case.model.compute(pose, 0.21, case.flow, case.fk_options)
        np.testing.assert_array_equal(r1.F_dyn, r2.F_dyn)
        np.testing.assert_array_equal(r1.M_dyn, r2.M_dyn)
        np.testing.assert_array_equal(r1.F_buoy, r2.F_buoy)
        np.testing.assert_array_equal(r1.M_buoy, r2.M_buoy)
        np.testing.assert_array_equal(r1.F_buoy_calc, r2.F_buoy_calc)
        np.testing.assert_array_equal(r1.M_buoy_calc, r2.M_buoy_calc)


class TestRhs(unittest.TestCase):

    def test_terms(self) -> None:
        hydro = HydroCoeffs(
            A=((2.0, 0.0), (0.0, 0.05)),
            B=((0.4, 0.03), (0.03, 0.002)),
        )
        case = make_case(A=hydro.A, B=hydro.B)
        lhs_inv = build_lhs_inv(case)
        y = np.array([0.004, 0.006, 0.02, -0.01])
        t = 0.13
        out = rhs(t, y, case, lhs_inv)

        self.assertAlmostEqual(out.Q_grav[0], -case.mass * case.g, places=12)
        self.assertEqual(out.Q_grav[1], 0.0)

        pose = build_pose(y[:2], case)
        a_w = wave_generalized_acceleration(case.flow, t, pose.r)
        v_w = wave_generalized_velocity(case.flow, t, pose.r)
        np.testing.assert_allclose(out.a_w, a_w, atol=0.0)
        np.testing.assert_allclose(out.Q_diff, case.hydro.A @ a_w + case.hydro.B @ v_w, atol=0.0)

        total = out.Q_fk + out.Q_buoy_calc + out.Q_grav + out.Q_diff - case.hydro.B @ y[2:]
        np.testing.assert_allclose(out.qdd, lhs_inv @ total, atol=0.0)
        self.assertNotEqual(float(out.Q_buoy_calc[0]), float(out.Q_buoy[0]))
        np.testing.assert_allclose(out.ydot[:2], y[2:], atol=0.0)
        np.testing.assert_allclose(out.ydot[2:], out.qdd, atol=0.0)

    def test_singular_system_rejected(self) -> None:
        base = make_case()
        case = make_case(A=((-base.mass, 0.0), (0.0, -base.inertia_yy)))
        with self.assertRaises(MotionError):
            build_lhs_inv(case)

    def test_heave_only_rhs_locks_pitch(self) -> None:
        case = make_case(
            enable_pitch=False, A33=1.0, B33=0.5, A55=0.1, B55=0.01, A35=0.2, B35=0.03
        )
        lhs_inv = build_lhs_inv(case)
        # 即使传入非零 θ/θ̇，也应被锁定为 0
        y = np.array([0.004, 0.7, 0.02, -0.5])
        t = 0.13
        out = rhs(t, y, case, lhs_inv)

        self.assertEqual(float(out.ydot[1]), 0.0)
        self.assertEqual(float(out.ydot[3]), 0.0)
        self.assertEqual(float(out.qdd[1]), 0.0)
        self.assertEqual(float(out.Q_fk[1]), 0.0)
        self.assertEqual(float(out.Q_buoy[1]), 0.0)
        self.assertEqual(float(out.Q_buoy_calc[1]), 0.0)
        self.assertEqual(float(out.Q_diff[1]), 0.0)

        pose = build_pose([y[0], 0.0], case)
        Q_fk, _, res = fk_forces(case, pose, t)
        a_w = wave_generalized_acceleration(case.flow, t, pose.r)
        v_w = wave_generalized_velocity(case.flow, t, pose.r)
        qdiff = 1.0 * a_w[0] + 0.5 * v_w[0]
        total = (
            float(Q_fk[0])
            + float(res.F_buoy_calc[2])
            - case.mass * case.g
            + qdiff
            - 0.5 * y[2]
        )
        self.assertAlmostEqual(float(out.qdd[0]), total / (case.mass + 1.0), places=12)
        self.assertAlmostEqual(float(lhs_inv[0, 0] * total), float(out.qdd[0]), places=12)


if __name__ == "__main__":
    unittest.main()

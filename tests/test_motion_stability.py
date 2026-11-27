"""运动求解器：静稳性诊断（C33 / C55 / GM）。"""

from __future__ import annotations

import unittest

import numpy as np

from motion.stability import describe_stability, estimate_stiffness
from tests.motion_helpers import get_model, make_case, write_box_path


class TestStability(unittest.TestCase):

    def test_flat_box_is_stable(self) -> None:
        path = write_box_path(0.4, 0.4, 0.05, name="flat_box.obj")
        case = make_case(obj_path=path, draft=0.025, amplitude=0.0, wavelength=4.0)
        est = estimate_stiffness(case)

        expected_c33 = case.rho * case.g * 0.4 * 0.4
        self.assertAlmostEqual(est.C33 / expected_c33, 1.0, places=6)
        self.assertTrue(est.heave_stable)
        self.assertTrue(est.pitch_stable)
        self.assertGreater(est.GM, 0.0)
        self.assertIn("静稳定", est.note)
        self.assertIn("C33", describe_stability(est))

    def test_tall_cylinder_is_pitch_unstable(self) -> None:
        case = make_case(draft=0.075, amplitude=0.0)
        est = estimate_stiffness(case)
        self.assertTrue(est.heave_stable)
        self.assertFalse(est.pitch_stable)
        self.assertLess(est.GM, 0.0)
        self.assertIn("纵摇", est.note)

        gm_theory = 0.05**2 / (4.0 * 0.075) - 0.15 / 4.0
        self.assertAlmostEqual(est.GM, gm_theory, delta=2e-4)   # 96 段折面近似


if __name__ == "__main__":
    unittest.main()

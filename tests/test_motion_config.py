"""运动求解器：配置装配与 JSON 读写。"""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

from motion.config import MotionConfig, load_config, save_config
from motion.types import MotionError
from tests.motion_helpers import default_cylinder_path, make_config


class TestConfig(unittest.TestCase):

    def test_scalar_coefficients(self) -> None:
        raw = {
            "obj": {"path": default_cylinder_path(), "density": 500.0, "draft": 0.075},
            "fluid": {"rho": 1000.0, "g": 9.81},
            "wave": {"amplitude": 0.02, "wavelength": 1.0, "phase": 0.0},
            "coeff": {"A33": 1.5, "A55": 0.02, "B33": 0.3, "B55": 0.001},
            "time": {"dt": 0.01, "t_end": 1.0},
        }
        cfg = MotionConfig.from_dict(raw)
        np.testing.assert_allclose(cfg.hydro.A, [[1.5, 0.0], [0.0, 0.02]])
        np.testing.assert_allclose(cfg.hydro.B, [[0.3, 0.0], [0.0, 0.001]])
        self.assertIsNone(cfg.check())

    def test_full_matrix_compatibility(self) -> None:
        raw = {
            "obj": {"path": default_cylinder_path(), "density": 500.0, "draft": 0.075},
            "fluid": {"rho": 1000.0, "g": 9.81},
            "wave": {"amplitude": 0.02, "wavelength": 1.0},
            "coeff": {"A": [[1.5, 0.01], [0.01, 0.02]], "B": [[0.3, 0.0], [0.0, 0.0]]},
            "time": {"dt": 0.01, "t_end": 1.0},
        }
        cfg = MotionConfig.from_dict(raw)
        self.assertAlmostEqual(cfg.A35, 0.01, places=15)
        self.assertAlmostEqual(cfg.A33, 1.5, places=15)

    def test_rho_from_wave_section(self) -> None:
        raw = {
            "obj": {"path": default_cylinder_path(), "density": 500.0, "draft": 0.075},
            "wave": {"rho": 1025.0, "g": 9.8, "amplitude": 0.02, "wavelength": 1.0},
            "coeff": {"A33": 0.0, "A55": 0.0, "B33": 0.0, "B55": 0.0},
            "time": {"dt": 0.01, "t_end": 1.0},
        }
        cfg = MotionConfig.from_dict(raw)
        self.assertEqual(cfg.rho, 1025.0)
        self.assertEqual(cfg.g, 9.8)

    def test_missing_field(self) -> None:
        with self.assertRaises(MotionError):
            MotionConfig.from_dict({"obj": {"path": "x.obj"}})

    def test_validation_messages(self) -> None:
        cfg = make_config(wavelength=-1.0)
        self.assertIn("波长", cfg.check() or "")
        cfg = make_config(A=((1.0, 0.5), (0.0, 1.0)))
        self.assertIn("对称", cfg.check() or "")
        cfg = make_config(obj_path=os.path.join("no_such_dir", "x.obj"))
        self.assertIn("不存在", cfg.check() or "")

    def test_json_round_trip(self) -> None:
        cfg = make_config(A33=2.0, A55=0.05, B33=0.4, B55=0.002)
        path = os.path.join(os.path.dirname(default_cylinder_path()), "cfg.json")
        save_config(cfg, path)
        back = load_config(path)
        self.assertEqual(back.A33, 2.0)
        self.assertEqual(back.A55, 0.05)
        self.assertEqual(back.csv_path, cfg.csv_path)
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.assertIn("A33", raw["coeff"])
        self.assertNotIn("A", raw["coeff"])

    def test_omega_and_period(self) -> None:
        cfg = make_config(wavelength=1.0, g=9.81)
        k = 2.0 * np.pi / 1.0
        self.assertAlmostEqual(cfg.omega, float(np.sqrt(9.81 * k)), places=12)
        self.assertAlmostEqual(cfg.period, 2.0 * np.pi / cfg.omega, places=12)

    def test_pitch_disabled_json_round_trip(self) -> None:
        cfg = make_config(enable_pitch=False)
        path = os.path.join(os.path.dirname(default_cylinder_path()), "cfg_nopitch.json")
        save_config(cfg, path)
        back = load_config(path)
        self.assertFalse(back.enable_pitch)
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.assertFalse(raw["dofs"]["pitch"])

    def test_pitch_disabled_rejects_theta_initial(self) -> None:
        cfg = make_config(enable_pitch=False)
        self.assertIn("纵摇", cfg.with_changes(q0=(0.0, 0.01)).check() or "")
        self.assertIn("纵摇", cfg.with_changes(qd0=(0.0, 0.01)).check() or "")


if __name__ == "__main__":
    unittest.main()

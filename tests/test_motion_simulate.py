"""运动求解器：时间推进、CSV 与时历曲线输出。"""

from __future__ import annotations

import csv
import os
import unittest

import numpy as np

from motion.plot import read_history, save_time_history
from motion.simulate import CSV_COLUMNS, simulate
from tests.motion_helpers import make_case, make_box_config, default_box_path


def _out_path(name: str = "out.csv") -> str:
    return os.path.join(os.path.dirname(default_box_path()), name)


class TestSimulate(unittest.TestCase):

    def test_csv_rows_and_columns(self) -> None:
        cfg = make_box_config(dt=0.002, t_end=0.02, csv_path=_out_path("rows.csv"))
        case = make_case(**cfg.__dict__)
        summary = simulate(case)

        self.assertEqual(summary.steps, 10)
        self.assertEqual(summary.total_steps, 10)
        self.assertTrue(summary.finite)
        self.assertEqual(summary.n_fk_calls, 4 * 10 + 1)

        with open(cfg.csv_path, "r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(list(rows[0].keys()), CSV_COLUMNS)
        self.assertEqual(len(rows), 11)                    # t=0 + 10 步
        self.assertAlmostEqual(float(rows[0]["t"]), 0.0, places=15)
        self.assertAlmostEqual(float(rows[-1]["t"]), 0.02, places=12)
        for name in (
            "q_zeta",
            "q_theta",
            "Fz_total",
            "My_total",
            "Fz_buoy",
            "Fz_buoy_calc",
            "wetted_volume",
        ):
            self.assertTrue(np.all(np.isfinite([float(r[name]) for r in rows])), name)

    def test_static_equilibrium_stays_put(self) -> None:
        cfg = make_box_config(amplitude=0.0, dt=0.002, t_end=0.05)
        case = make_case(**cfg.__dict__)
        summary = simulate(case)
        self.assertLess(summary.max_abs_zeta, 1e-9)
        self.assertLess(summary.max_abs_theta, 1e-9)
        self.assertIsNotNone(summary.static_residual)
        self.assertLess(abs(float(summary.static_residual[0])) / (case.mass * case.g), 1e-9)

    def test_free_decay_bounded_and_damped_by_B(self) -> None:
        cfg = make_box_config(amplitude=0.0, dt=0.005, t_end=1.2, q0=(0.005, 0.0))
        undamped = simulate(make_case(**cfg.__dict__), keep_records=True)
        self.assertGreater(undamped.max_abs_zeta, 0.004)
        self.assertLess(undamped.max_abs_zeta, 0.0051)
        self.assertTrue(undamped.finite)

        damped_cfg = cfg.with_changes(B33=50.0)
        damped = simulate(make_case(**damped_cfg.__dict__), keep_records=True)

        def tail_peak(summary) -> float:
            vals = np.array([rec.zeta for rec in summary.records])
            tail = vals[int(0.75 * len(vals)):]
            return float(np.max(np.abs(tail)))

        self.assertLess(tail_peak(damped), 0.1 * tail_peak(undamped))

    def test_pitch_decay_bounded(self) -> None:
        cfg = make_box_config(amplitude=0.0, dt=0.002, t_end=0.2, q0=(0.0, 0.01))
        summary = simulate(make_case(**cfg.__dict__))
        self.assertTrue(summary.finite)
        self.assertGreater(summary.max_abs_theta, 0.005)
        self.assertLess(summary.max_abs_theta, 0.02)

    def test_dt_convergence(self) -> None:
        base = make_box_config(amplitude=0.01, dt=0.004, t_end=0.08, q0=(0.002, 0.0))
        coarse = simulate(make_case(**base.__dict__), keep_records=True)
        fine = simulate(make_case(**base.with_changes(dt=0.002).__dict__), keep_records=True)

        z_c = coarse.records[-1].zeta
        z_f = fine.records[-1].zeta
        self.assertLess(abs(z_c - z_f) / max(abs(z_f), 1e-9), 1e-2)
        th_c = coarse.records[-1].theta
        th_f = fine.records[-1].theta
        self.assertLess(abs(th_c - th_f) / max(abs(th_f), 1e-6), 1e-2)

    def test_progress_callback(self) -> None:
        cfg = make_box_config(dt=0.002, t_end=0.01)
        case = make_case(**cfg.__dict__)
        steps = []
        simulate(case, progress=lambda rec: steps.append(rec.step))
        self.assertEqual(steps, list(range(case.n_steps + 1)))

    def test_zero_amplitude_zero_added_mass_baseline(self) -> None:
        cfg = make_box_config(amplitude=0.01, dt=0.002, t_end=0.01)
        case = make_case(**cfg.__dict__)
        summary = simulate(case, keep_records=True)
        rec = summary.records[-1]
        M = np.diag([case.mass, case.inertia_yy])
        np.testing.assert_allclose(
            rec.qdd, np.linalg.solve(M, rec.Q_total), atol=1e-10, rtol=1e-10
        )

    def test_heave_only_pitch_stays_zero(self) -> None:
        cfg = make_box_config(amplitude=0.01, dt=0.002, t_end=0.006, enable_pitch=False)
        case = make_case(**cfg.__dict__)
        summary = simulate(case, keep_records=True)
        self.assertTrue(summary.finite)
        self.assertEqual(summary.max_abs_theta, 0.0)
        for rec in summary.records:
            self.assertEqual(float(rec.y[1]), 0.0)
            self.assertEqual(float(rec.y[3]), 0.0)
            self.assertEqual(float(rec.qdd[1]), 0.0)
            self.assertEqual(float(rec.Q_total[1]), 0.0)


class TestTimeHistoryOutput(unittest.TestCase):

    def test_read_history(self) -> None:
        cfg = make_box_config(dt=0.002, t_end=0.01, csv_path=_out_path("hist.csv"))
        simulate(make_case(**cfg.__dict__))
        history = read_history(cfg.csv_path)
        self.assertEqual(history["t"].size, 6)
        self.assertEqual(history["q_zeta"].size, 6)
        self.assertAlmostEqual(float(history["t"][-1]), 0.01, places=12)

    def test_save_time_history(self) -> None:
        base = os.path.dirname(default_box_path())
        cfg = make_box_config(dt=0.002, t_end=0.02, csv_path=os.path.join(base, "plot.csv"))
        simulate(make_case(**cfg.__dict__))

        path = save_time_history(cfg.csv_path)
        self.assertTrue(os.path.isfile(path), path)
        self.assertGreater(os.path.getsize(path), 1000)
        self.assertIn(os.path.splitext(path)[1].lower(), (".png", ".svg"))


if __name__ == "__main__":
    unittest.main()

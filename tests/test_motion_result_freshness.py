"""GUI 结果校验：只有本次计算写出的 CSV 才允许显示。"""

from __future__ import annotations

import os
import tempfile
import time
import unittest

from gui.motion_app import result_is_fresh
from motion.launcher import child_error_log_path, console_command


class TestResultIsFresh(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "result.csv")

    def test_missing_file_is_not_fresh(self) -> None:
        self.assertFalse(result_is_fresh(self.path, time.time()))
        self.assertFalse(result_is_fresh("", time.time()))

    def test_old_file_is_not_fresh(self) -> None:
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("t\n")
        old = time.time() - 3600.0
        os.utime(self.path, (old, old))
        self.assertFalse(result_is_fresh(self.path, time.time()))

    def test_file_written_after_start_is_fresh(self) -> None:
        started = time.time() - 5.0
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("t\n")
        self.assertTrue(result_is_fresh(self.path, started))

    def test_clock_tolerance(self) -> None:
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("t\n")
        started = time.time() + 0.5
        self.assertTrue(result_is_fresh(self.path, started, tolerance_s=1.5))


class TestConsoleCommand(unittest.TestCase):
    def test_child_gets_error_log_and_pause(self) -> None:
        cfg = os.path.join("results", "demo.motion.json")
        cmd = console_command(cfg, pause=True)
        self.assertIn("--error-log", cmd)
        self.assertEqual(cmd[-1], "--pause")
        self.assertIn(str(child_error_log_path(cfg)), cmd)

    def test_pause_can_be_disabled(self) -> None:
        cmd = console_command("demo.motion.json", pause=False)
        self.assertNotIn("--pause", cmd)


if __name__ == "__main__":
    unittest.main()

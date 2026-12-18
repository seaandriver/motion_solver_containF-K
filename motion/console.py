"""控制台实时进度报告（GUI 点"开始计算"后弹出的命令行窗口就用它）。"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Any, Optional, TextIO

import numpy as np

from .case import describe_case
from .placement import build_pose
from .stability import describe_stability
from .types import MotionCase, MotionSummary, StepRecord


def set_console_title(text: str) -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.kernel32.SetConsoleTitleW(str(text))
    except Exception:      # pragma: no cover
        pass


class ConsoleReporter:
    """按固定间隔打印时间步进度，收尾打印汇总。"""

    def __init__(
        self,
        every_s: float = 0.5,
        stream: Optional[TextIO] = None,
        title: bool = True,
    ):
        self.every_s = float(every_s)
        self.stream = stream if stream is not None else sys.stdout
        self.title = bool(title)
        self._last_print = 0.0
        self._t0 = time.perf_counter()
        self._case: Optional[MotionCase] = None
        self._axis = "z"
        self._flip = False

    def say(self, text: str = "") -> None:
        """打印并 flush；终端失效时停用输出。"""
        if self.stream is None:
            return
        try:
            print(text, file=self.stream, flush=True)
        except (OSError, ValueError, UnicodeError):
            self.stream = None

    def start(
        self,
        case: MotionCase,
        axis: str = "z",
        flip: bool = False,
        per_call_s: Optional[float] = None,
        stability: Optional[Any] = None,
    ) -> None:
        """打印表头与算例摘要。"""
        self._case = case
        self._axis = axis
        self._flip = flip
        self._t0 = time.perf_counter()
        self._last_print = 0.0
        if self.title:
            set_console_title("运动求解器 - 计算进行中")
        self.say("=" * 96)
        dof_text = (
            "2 自由度：垂荡 ζ / 纵摇 θ"
            if case.enable_pitch
            else "1 自由度：仅垂荡 ζ（纵摇关闭）"
        )
        self.say(f"运动求解器（{dof_text}）— 耦合 F-K 力求解器")
        self.say("-" * 96)
        for line in describe_case(case, axis=axis, flip=flip, per_call_s=per_call_s).splitlines():
            self.say(line)
        if stability is not None:
            self.say(describe_stability(stability))
            stable = stability.heave_stable and (
                stability.pitch_stable or not case.enable_pitch
            )
            if not stable:
                if not case.enable_pitch:
                    text = "ζ 会随时间持续增大（垂荡静不稳定）"
                elif not stability.heave_stable and not stability.pitch_stable:
                    text = "θ 与 ζ 会随时间持续增大"
                elif not stability.heave_stable:
                    text = "ζ 会随时间持续增大（垂荡静不稳定）"
                else:
                    text = "θ 会随时间持续增大（纵摇静不稳定，GM<0）"
                self.say(
                    f"               ⚠ 初始位姿静不稳定：{text}，"
                    "这是几何/配重问题，不是数值发散；"
                    "请调整吃水/密度或改用带压载的几何。"
                )
        self.say("-" * 96)

    def __call__(self, rec: StepRecord) -> None:
        if rec.step == 0:
            self._print_static_check(rec)
            self._print_progress(rec)
            return

        now = time.perf_counter()
        if self.every_s > 0.0 and (now - self._last_print) < self.every_s:
            return
        self._print_progress(rec)

    def _print_static_check(self, rec: StepRecord) -> None:
        case = self._case
        if case is None:
            return
        pose = build_pose(rec.q, case)
        still = case.model.buoyancy(pose, case.flow, case.fk_options)
        stat = np.array(
            [
                still.F_buoy[2] - case.mass * case.g,
                still.M_buoy[1] if case.enable_pitch else 0.0,
            ]
        )
        mass_g = abs(case.mass * case.g) or 1.0
        self.say(
            "静水核对 t=0 : F_buoy,z − m·g = "
            f"{stat[0]:+.6e} N（相对 m·g：{abs(stat[0]) / mass_g:.2e}），"
            f"M_buoy,y = {stat[1]:+.6e} N·m"
        )
        self.say(
            "               当前 t=0："
            f"Q_dyn = [{rec.Q_fk[0]:+.4e} N, {rec.Q_fk[1]:+.4e} N·m]，"
            f"瞬时浮力 Q_buoy = [{rec.Q_buoy[0]:+.4e} N, {rec.Q_buoy[1]:+.4e} N·m]（仅显示），"
            f"计算浮力 Q_buoy_calc = [{rec.Q_buoy_calc[0]:+.4e} N, {rec.Q_buoy_calc[1]:+.4e} N·m]"
        )
        if abs(stat[0]) / mass_g > 1e-3:
            self.say(
                "               ⚠ 静水浮力与重力不平衡：吃水与物体密度可能不匹配，"
                "会出现初始瞬态（物理结果，本求解器不做平衡搜索）"
            )
        self.say("-" * 96)

    def _print_progress(self, rec: StepRecord) -> None:
        self._last_print = time.perf_counter()
        elapsed = max(rec.elapsed_s, 1e-9)
        rate = rec.step / elapsed if rec.step > 0 else 0.0
        remain = (rec.total_steps - rec.step) / rate if rate > 0.0 else float("inf")
        pct = 100.0 * rec.step / rec.total_steps if rec.total_steps else 0.0

        self.say(
            f"[{pct:6.2f}%] 步 {rec.step}/{rec.total_steps}  t={rec.t:9.4f} s  "
            f"ζ={rec.y[0]:+10.5f} m  θ={rec.y[1]:+10.6f} rad  "
            f"Fz={rec.Fz_total:+12.4e} N  My={rec.My_total:+12.4e} N·m  "
            f"{rate:7.1f} 步/s  ETA {remain:6.1f} s"
        )
        if self.title:
            set_console_title(
                f"运动求解器  {pct:5.1f}%  t={rec.t:.3f} s  步 {rec.step}/{rec.total_steps}"
            )

    def finish(self, summary: MotionSummary) -> None:
        self.say("=" * 96)
        if summary.interrupted:
            self.say("计算被中断（Ctrl+C），已保留已完成的时间步。")
        else:
            self.say("计算完成。")
        rate = summary.steps / summary.elapsed_s if summary.elapsed_s > 0 else 0.0
        self.say(
            f"步数 {summary.steps}/{summary.total_steps}，用时 {summary.elapsed_s:.3f} s"
            f"（{rate:.1f} 步/s），F-K 调用 {summary.n_fk_calls} 次"
        )
        self.say(
            f"最大 |ζ| = {summary.max_abs_zeta:.6e} m，"
            f"最大 |θ| = {summary.max_abs_theta:.6e} rad，"
            f"最大 |q̈| = {summary.max_abs_qdd:.6e}"
        )
        if summary.n_not_converged:
            self.say(
                f"⚠ 有 {summary.n_not_converged} 个时间步 F-K 窄带未满足 rel_tol"
                "（status=E_NOT_CONVERGED，结果仍可用；可减小 dt 或提高 max_level）"
            )
        if summary.static_residual is not None:
            self.say(f"t=0 静态残差 Q_buoy+Q_grav = {summary.static_residual}")
        self.say(f"CSV  : {summary.csv_path or '（未写文件）'}")
        if self.title:
            set_console_title(
                f"运动求解器 - 完成（{summary.steps} 步，{summary.elapsed_s:.1f} s）"
            )
        self.say("=" * 96)


__all__ = ["ConsoleReporter", "set_console_title"]

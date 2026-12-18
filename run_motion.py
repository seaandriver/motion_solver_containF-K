"""运动求解器入口：无参数打开 GUI；``--config`` 或显式参数走命令行计算。"""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
import traceback
from datetime import datetime
from typing import Optional, Sequence

from fk.types import Status

from motion.case import load_case, measure_compute_time
from motion.config import MotionConfig, load_config
from motion.console import ConsoleReporter
from motion.launcher import default_csv_path
from motion.simulate import simulate
from motion.stability import estimate_stiffness
from motion.types import MotionError

# 没有 --config 时，命令行必须给的字段
_REQUIRED_CLI = ("obj", "density", "draft", "amplitude", "wavelength", "dt", "t_end")

_ERROR_LOG: Optional[str] = None
_ERROR_LOG_FH = None


def _say(text: str = "", stream=None) -> None:
    target = sys.stdout if stream is None else stream
    if target is None:
        return
    try:
        print(text, file=target, flush=True)
    except (OSError, ValueError, UnicodeError):
        pass


def _init_error_log(path: Optional[str]) -> None:
    """初始化子进程日志，并接管 faulthandler。"""
    global _ERROR_LOG, _ERROR_LOG_FH
    if not path:
        return
    try:
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        _ERROR_LOG_FH = open(path, "w", encoding="utf-8", errors="backslashreplace")
        _ERROR_LOG_FH.write(
            f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 启动\n"
            f"  python = {sys.executable}\n"
            f"  cwd    = {os.getcwd()}\n"
            f"  argv   = {sys.argv}\n"
        )
        _ERROR_LOG_FH.flush()
        _ERROR_LOG = path
        try:
            faulthandler.enable(file=_ERROR_LOG_FH, all_threads=True)
        except (OSError, ValueError):
            pass
    except (OSError, ValueError):
        _ERROR_LOG = None
        _ERROR_LOG_FH = None


def _log_error(text: str) -> None:
    if _ERROR_LOG_FH is None:
        return
    try:
        _ERROR_LOG_FH.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
        _ERROR_LOG_FH.flush()
    except (OSError, ValueError):
        pass


def _pause(enabled: bool) -> None:
    """没有控制台/stdin 时直接跳过。"""
    if not enabled:
        return
    try:
        input("按 Enter 键关闭窗口...")
    except (EOFError, OSError, KeyboardInterrupt):
        pass


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_motion",
        description="运动求解器（默认 2 自由度：垂荡 ζ、纵摇 θ；--no-pitch 只算垂荡），耦合 F-K 力求解器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--gui", action="store_true", help="打开图形界面（无参数时默认打开）")
    p.add_argument("--config", help="从 JSON 配置文件读取全部参数")
    p.add_argument("--error-log", help="启动信息与未捕获异常写入该日志（GUI 子进程用）")

    g = p.add_argument_group("物体 / 网格")
    g.add_argument("--obj", help="OBJ 网格路径")
    g.add_argument("--density", type=float, help="物体密度 ρs [kg/m³]")
    g.add_argument("--mesh-scale", type=float, default=1.0, help="网格单位→m")
    g.add_argument("--draft", type=float, help="吃水 [m]（最低点到静水面）")
    g.add_argument("--axis", default="z", choices=["z", "x", "y", "-z", "-x", "-y"],
                   help="OBJ 对称轴（圆柱轴）方向；会先转到全局 +Z")
    g.add_argument("--flip", action="store_true", help="把对称轴反向")

    w = p.add_argument_group("流体 / 波浪")
    w.add_argument("--rho", type=float, default=1000.0, help="流体密度 [kg/m³]")
    w.add_argument("--g", type=float, default=9.81, help="重力加速度 [m/s²]")
    w.add_argument("--amplitude", "-a", type=float, help="波幅 a [m]（0=静水）")
    w.add_argument("--wavelength", "-l", type=float, help="波长 λ [m]")
    w.add_argument("--phase", type=float, default=0.0, help="初相位 ε [rad]")

    c = p.add_argument_group("Capytaine 常系数（参考点 = 形心 G，自由度号 3=heave、5=pitch）")
    c.add_argument("--A33", type=float, default=0.0, help="垂荡附加质量 [kg]")
    c.add_argument("--A55", type=float, default=0.0, help="纵摇附加质量 [kg·m²]")
    c.add_argument("--A35", type=float, default=0.0, help="耦合项 A35=A53（圆柱为 0）")
    c.add_argument("--B33", type=float, default=0.0, help="垂荡阻尼 [kg/s]")
    c.add_argument("--B55", type=float, default=0.0, help="纵摇阻尼 [kg·m²/s]")
    c.add_argument("--B35", type=float, default=0.0, help="耦合项 B35=B53（圆柱为 0）")

    f = p.add_argument_group("F-K 精度")
    f.add_argument("--rel-tol", type=float, default=1e-4, help="窄带自适应相对误差")
    f.add_argument("--max-level", type=int, default=8, help="自适应最大细分层")
    f.add_argument("--gauss-order", type=int, default=7, choices=[3, 7], help="数值叶子 Gauss 点数")

    t = p.add_argument_group("时间推进 / 输出")
    t.add_argument("--dt", type=float, help="时间步 [s]")
    t.add_argument("--t-end", type=float, help="计算总时长 [s]")
    t.add_argument("--q0", type=float, nargs=2, metavar=("ZETA0", "THETA0"), default=[0.0, 0.0],
                   help="初始垂荡 [m] 与纵摇 [rad]")
    t.add_argument("--qd0", type=float, nargs=2, metavar=("ZDOT0", "TDOT0"), default=[0.0, 0.0],
                   help="初始垂荡速度 [m/s] 与纵摇角速度 [rad/s]")
    t.add_argument("--csv", default="", help="输出 CSV 路径（空=<程序目录>/results/motion_result.csv）")
    t.add_argument("--no-pitch", action="store_true", help="关闭纵摇自由度，只计算垂荡（1 DOF）")
    t.add_argument("--progress-every", type=float, default=0.5, help="进度刷新间隔 [s]")
    t.add_argument("--pause", action="store_true", help="结束后等待回车（手动命令行用）")
    t.add_argument("--quiet", action="store_true", help="不打印实时进度")
    t.add_argument("--no-plot", action="store_true", help="不生成时历曲线图")
    return p


def _config_from_args(args: argparse.Namespace) -> MotionConfig:
    """把命令行参数拼成配置；缺必填项时报错。"""
    missing = [name for name in _REQUIRED_CLI if getattr(args, name) is None]
    if missing:
        raise MotionError(
            Status.E_CONFIG,
            "缺少必填参数：" + "、".join("--" + m.replace("_", "-") for m in missing)
            + "（或改用 --config 指定 JSON 配置，或不带参数打开 GUI）",
        )
    csv_path = args.csv or str(default_csv_path())
    return MotionConfig(
        obj_path=args.obj,
        density=args.density,
        draft=args.draft,
        amplitude=args.amplitude,
        wavelength=args.wavelength,
        dt=args.dt,
        t_end=args.t_end,
        A=((args.A33, args.A35), (args.A35, args.A55)),
        B=((args.B33, args.B35), (args.B35, args.B55)),
        mesh_scale=args.mesh_scale,
        axis=args.axis,
        flip=args.flip,
        rho=args.rho,
        g=args.g,
        phase=args.phase,
        rel_tol=args.rel_tol,
        max_level=args.max_level,
        gauss_order=args.gauss_order,
        q0=(args.q0[0], args.q0[1]),
        qd0=(args.qd0[0], args.qd0[1]),
        csv_path=csv_path,
        progress_every_s=args.progress_every,
        enable_pitch=not bool(args.no_pitch),
    )


def run_cli(
    cfg: MotionConfig,
    quiet: bool = False,
    pause: bool = False,
    make_plot: bool = True,
) -> int:
    """跑一次完整算例；返回进程退出码。"""
    reporter: Optional[ConsoleReporter] = None if quiet else ConsoleReporter(cfg.progress_every_s)

    try:
        case = load_case(cfg)
    except MotionError as exc:
        _log_error(f"加载失败：{exc}")
        _say(f"加载失败：{exc}", sys.stderr)
        _pause(pause)
        return 2

    if reporter is not None:
        per_call = measure_compute_time(case)
        try:
            stability = estimate_stiffness(case)
        except MotionError as exc:
            _say(f"提示：静稳性诊断失败（{exc}）", flush=True)
            stability = None
        reporter.start(
            case, axis=cfg.axis, flip=cfg.flip, per_call_s=per_call, stability=stability
        )
    else:
        _say(f"开始计算：{cfg.obj_path}，{case.n_steps} 步")

    _log_error(
        f"配置：obj={cfg.obj_path}，csv={cfg.csv_path}，dt={cfg.dt:g}，"
        f"t_end={cfg.t_end:g}，{case.n_steps} 步"
    )

    try:
        summary = simulate(case, progress=reporter)
    except MotionError as exc:
        _log_error(f"计算失败：{exc}")
        _say(f"计算失败：{exc}", sys.stderr)
        _pause(pause)
        return 3

    if reporter is not None:
        reporter.finish(summary)
    elif summary.interrupted:
        _say(
            f"计算被中断（Ctrl+C），已保留 {summary.steps}/{summary.total_steps} 步，"
            f"CSV={summary.csv_path}"
        )
    else:
        _say(
            f"完成：{summary.steps} 步，用时 {summary.elapsed_s:.3f} s，CSV={summary.csv_path}"
        )

    if summary.interrupted:
        _log_error("计算被中断（Ctrl+C），已保留已完成的时间步")
        _say("计算被中断（Ctrl+C），已保留已完成的时间步", sys.stderr)
        _pause(pause)
        return 4

    if make_plot and summary.csv_path and summary.steps > 0:
        try:
            from motion.plot import save_time_history

            png = save_time_history(summary.csv_path)
            _say(f"时历曲线：{png}")
        except Exception as exc:      # 出图失败不影响计算结果
            _say(f"提示：时历曲线未生成（{exc}）")

    _log_error(
        f"正常结束：{summary.steps}/{summary.total_steps} 步，"
        f"CSV={summary.csv_path or '（未写文件）'}"
    )
    _pause(pause)
    return 0


def launch_gui() -> int:
    from gui.motion_app import main as gui_main

    return gui_main()


def _main(args: argparse.Namespace, argv: Sequence[str]) -> int:
    if args.gui or (not argv):
        return launch_gui()

    try:
        cfg = load_config(args.config) if args.config else _config_from_args(args)
        if getattr(args, "no_pitch", False):
            cfg = cfg.with_changes(enable_pitch=False)
        cfg.validated()
    except MotionError as exc:
        _log_error(f"配置错误：{exc}")
        _say(f"配置错误：{exc}", sys.stderr)
        _pause(getattr(args, "pause", False))
        return 2

    return run_cli(cfg, quiet=args.quiet, pause=args.pause, make_plot=not args.no_plot)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)

    if args.error_log or args.config:
        _init_error_log(args.error_log or (args.config + ".error.log"))

    try:
        return _main(args, argv)
    except BaseException:
        message = traceback.format_exc()
        _log_error("未捕获异常：\n" + message)
        _say(message, sys.stderr)
        _pause(getattr(args, "pause", False))
        return 1
    finally:
        _log_error("进程退出")


if __name__ == "__main__":
    sys.exit(main())

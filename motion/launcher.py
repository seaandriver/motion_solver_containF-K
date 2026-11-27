"""GUI 计算进程的启动方式：在新控制台里跑 ``run_motion.py --config``。

输出默认写到程序目录下的 ``results/``。
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import List

# Windows: 让子进程拥有自己的控制台窗口
CREATE_NEW_CONSOLE = 0x00000010


def is_frozen() -> bool:
    """是否由 PyInstaller 打包运行。"""
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    """exe 所在目录（源码运行时为仓库根目录）。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def default_output_dir() -> Path:
    """默认输出目录：``<程序目录>/results``。"""
    return app_dir() / "results"


def default_csv_path(name: str = "motion_result.csv") -> Path:
    return default_output_dir() / name


def child_error_log_path(cfg_path: str) -> Path:
    """子进程错误日志：``<config>.error.log``。"""
    return Path(str(cfg_path) + ".error.log")


def _console_python() -> str:
    """源码运行时把 pythonw 换成带控制台的 python。"""
    exe = sys.executable
    if os.name == "nt" and exe.lower().endswith("pythonw.exe"):
        candidate = exe[: -len("pythonw.exe")] + "python.exe"
        if os.path.isfile(candidate):
            return candidate
    return exe


def console_command(cfg_path: str, pause: bool = True) -> List[str]:
    if is_frozen():
        cmd = [sys.executable, "--config", str(cfg_path)]
    else:
        cmd = [_console_python(), str(app_dir() / "run_motion.py"), "--config", str(cfg_path)]
    cmd.extend(["--error-log", str(child_error_log_path(cfg_path))])
    if pause:
        cmd.append("--pause")
    return cmd


def spawn_console_run(cfg_path: str, pause: bool = True) -> subprocess.Popen:
    """在新控制台窗口启动计算进程（不阻塞 GUI）。"""
    flags = CREATE_NEW_CONSOLE if os.name == "nt" else 0
    return subprocess.Popen(
        console_command(cfg_path, pause=pause), cwd=str(app_dir()), creationflags=flags
    )


def hide_own_console() -> bool:
    """双击 exe 且独占控制台时隐藏它。"""
    if os.name != "nt":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return False
        pids = (ctypes.c_uint32 * 4)()
        count = int(kernel32.GetConsoleProcessList(pids, 4))
        if count > 1:
            return False
        ctypes.windll.user32.ShowWindow(hwnd, 0)   # SW_HIDE
        return True
    except Exception:      # pragma: no cover - 平台相关，失败不影响 GUI
        return False


__all__ = [
    "CREATE_NEW_CONSOLE",
    "is_frozen",
    "app_dir",
    "default_output_dir",
    "default_csv_path",
    "child_error_log_path",
    "console_command",
    "spawn_console_run",
    "hide_own_console",
]

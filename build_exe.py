"""PyInstaller 单文件打包（备选方案）。

注意：会把整个 Python 运行时打进 exe（约 40 MB），可能被杀软拦截。
日常双击建议用 build_launcher.py 生成的轻量启动器。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "motion_solver"


def build(clean: bool = False) -> int:
    if clean:
        for folder in ("build", "dist"):
            target = ROOT / folder
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)

    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        NAME,
        "--distpath",
        str(ROOT),
        "--workpath",
        str(ROOT / "build"),
        "--specpath",
        str(ROOT / "build"),
        "--paths",
        str(ROOT),
        "--collect-submodules",
        "fk",
        "--collect-submodules",
        "motion",
        "--collect-submodules",
        "gui",
        "--hidden-import",
        "matplotlib.backends.backend_tkagg",
        "--exclude-module",
        "tests",
        "--exclude-module",
        "pytest",
        str(ROOT / "run_motion.py"),
    ]
    print(">", " ".join(args), flush=True)
    code = subprocess.call(args, cwd=str(ROOT))
    if code == 0:
        exe = ROOT / f"{NAME}.exe"
        size = exe.stat().st_size / 1024 / 1024 if exe.exists() else 0.0
        print(f"\n完成：{exe}（{size:.1f} MB，单文件）", flush=True)
        print("双击即可打开界面；点“开始计算”会弹出命令行窗口实时打印时间步。", flush=True)
    return code


def main(argv: list = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    return build(clean="--clean" in argv)


if __name__ == "__main__":
    raise SystemExit(main())

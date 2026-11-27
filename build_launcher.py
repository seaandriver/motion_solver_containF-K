"""编译轻量启动器：launcher.cs → motion_solver.exe（不打包 Python）。

对方电脑需要 Python 3（见 requirements.txt）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "motion_solver"
SOURCE = ROOT / "launcher.cs"


def find_csc() -> Path:
    """定位 .NET Framework 自带的 csc.exe。"""
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windir / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe",
        windir / "Microsoft.NET" / "Framework" / "v4.0.30319" / "csc.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("找不到 csc.exe（.NET Framework 4.x）")


def build() -> int:
    csc = find_csc()
    exe = ROOT / f"{NAME}.exe"
    if not SOURCE.is_file():
        print(f"缺少源文件：{SOURCE}", flush=True)
        return 1

    args = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/codepage:65001",
        "/out:" + str(exe),
        "/reference:System.Windows.Forms.dll",
        str(SOURCE),
    ]
    print(">", " ".join(args), flush=True)
    code = subprocess.call(args, cwd=str(ROOT))
    if code != 0:
        return code

    size = exe.stat().st_size / 1024.0
    print(f"\n完成：{exe}（{size:.1f} KB）", flush=True)
    print("双击即可打开界面；它使用本机已安装的 Python 3。", flush=True)
    print("发送给别人时请把整个“运动求解器”文件夹一起发送。", flush=True)
    return 0


def main() -> int:
    return build()


if __name__ == "__main__":
    raise SystemExit(main())

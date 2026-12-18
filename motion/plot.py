"""时历曲线：读 CSV → 画 ζ(t)/θ(t) → 存图或在 Tk 中显示。"""

from __future__ import annotations

import csv
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .launcher import app_dir, is_frozen

# matplotlib 字体缓存放程序目录
if is_frozen() or not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = str(app_dir() / "mplconfig")

# CSV 中参与解析的数值列
NUMERIC_COLUMNS: Tuple[str, ...] = (
    "t",
    "q_zeta",
    "q_theta",
    "qd_zeta",
    "qd_theta",
    "qdd_zeta",
    "qdd_theta",
    "Fz_dyn",
    "My_dyn",
    "Fz_buoy",
    "My_buoy",
    "Fz_buoy_calc",
    "My_buoy_calc",
    "Fz_diff",
    "My_diff",
    "Fz_grav",
    "My_grav",
    "Fz_total",
    "My_total",
    "wetted_volume",
    "wetted_area",
)

_CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]


def read_history(csv_path: str) -> Dict[str, np.ndarray]:
    """读取仿真 CSV，返回 {列名: 数组}。"""
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        names = [n for n in (reader.fieldnames or []) if n in NUMERIC_COLUMNS]
        if "t" not in names:
            raise ValueError(f"CSV 缺少 t 列：{csv_path}")
        cols: Dict[str, List[float]] = {name: [] for name in names}
        for row in reader:
            for name in names:
                raw = row.get(name, "")
                try:
                    cols[name].append(float(raw))
                except (TypeError, ValueError):
                    cols[name].append(float("nan"))
    return {name: np.asarray(vals, dtype=np.float64) for name, vals in cols.items()}


def matplotlib_available() -> bool:
    try:
        import matplotlib.figure  # noqa: F401
    except Exception:
        return False
    return True


def _use_cjk_font() -> None:
    from matplotlib import rcParams
    from matplotlib.font_manager import findfont, FontProperties

    for name in _CJK_FONTS:
        try:
            path = findfont(FontProperties(family=name), fallback_to_default=False)
        except Exception:
            continue
        if path:
            rcParams["font.sans-serif"] = [name] + [
                f for f in rcParams["font.sans-serif"] if f != name
            ]
            rcParams["axes.unicode_minus"] = False
            return
    rcParams["axes.unicode_minus"] = False


def make_time_history_figure(
    history: Dict[str, np.ndarray],
    title: str = "",
    figsize: Tuple[float, float] = (9.0, 6.2),
    dpi: float = 100.0,
):
    """构造 ζ(t)/θ(t) 两联图。"""
    from matplotlib.figure import Figure

    _use_cjk_font()

    t = history["t"]
    zeta = history.get("q_zeta", np.zeros_like(t))
    theta = history.get("q_theta", np.zeros_like(t))

    fig = Figure(figsize=figsize, dpi=dpi, layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    ax1.plot(t, zeta, color="#1f77b4", linewidth=1.2)
    ax1.set_ylabel("垂荡 ζ [m]")
    ax1.grid(True, color="#dddddd", linewidth=0.6)
    ax1.axhline(0.0, color="#888888", linewidth=0.6)

    ax2.plot(t, theta, color="#d62728", linewidth=1.2)
    ax2.set_ylabel("纵摇 θ [rad]")
    ax2.set_xlabel("时间 t [s]")
    ax2.grid(True, color="#dddddd", linewidth=0.6)
    ax2.axhline(0.0, color="#888888", linewidth=0.6)

    ax1.set_title(title or "运动响应时历曲线（垂荡 ζ、纵摇 θ）")
    ax1.margins(x=0.0)
    ax2.margins(x=0.0)
    return fig


def save_time_history(
    csv_path: str,
    out_path: Optional[str] = None,
    dpi: float = 150.0,
    title: str = "",
) -> str:
    """把 ζ(t)/θ(t) 存成图片，返回文件路径。"""
    history = read_history(csv_path)
    if out_path is None:
        stem, _ = os.path.splitext(os.path.abspath(csv_path))
        out_path = stem + "_time_history.png"

    folder = os.path.dirname(os.path.abspath(out_path))
    if folder:
        os.makedirs(folder, exist_ok=True)

    if matplotlib_available():
        fig = make_time_history_figure(history, title=title)
        fig.savefig(out_path, dpi=dpi)
        try:
            from matplotlib.pyplot import close

            close(fig)
        except Exception:
            pass
        return out_path

    # 无 matplotlib：写 SVG
    if not out_path.lower().endswith(".svg"):
        out_path = os.path.splitext(out_path)[0] + ".svg"
    write_svg(
        out_path,
        history["t"],
        [
            ("垂荡 ζ [m]", history.get("q_zeta")),
            ("纵摇 θ [rad]", history.get("q_theta")),
        ],
        title=title or "运动响应时历曲线（垂荡 ζ、纵摇 θ）",
    )
    return out_path


def _nice_ticks(lo: float, hi: float, n: int = 6) -> List[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if step >= raw:
            break
    first = math.floor(lo / step) * step
    ticks = []
    val = first
    while val <= hi + 1e-12 * max(1.0, abs(hi)):
        if val >= lo - 1e-12 * max(1.0, abs(lo)):
            ticks.append(val)
        val += step
    return ticks or [lo, hi]


def _fmt(value: float) -> str:
    if value == 0.0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        return f"{value:.2e}"
    return f"{value:.4g}"


def write_svg(
    path: str,
    t: np.ndarray,
    panels: Sequence[Tuple[str, Optional[np.ndarray]]],
    title: str = "运动响应时历曲线",
    width: int = 900,
    height_per_panel: int = 240,
) -> str:
    """无 matplotlib 时的极简 SVG 兜底。"""
    t = np.asarray(t, dtype=np.float64)
    n_panel = max(len(panels), 1)
    margin_l, margin_r, margin_t, gap, margin_b = 82, 24, 54, 40, 46
    panel_h = height_per_panel
    height = margin_t + n_panel * panel_h + (n_panel - 1) * gap + margin_b
    x0, x1 = margin_l, width - margin_r
    t_min, t_max = (float(np.nanmin(t)), float(np.nanmax(t))) if t.size else (0.0, 1.0)
    if not (t_max > t_min):
        t_max = t_min + 1.0

    def sx(val: float) -> float:
        return x0 + (val - t_min) / (t_max - t_min) * (x1 - x0)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Microsoft YaHei, SimHei, sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-size="18" '
        f'fill="#222222">{_escape(title)}</text>',
    ]

    for idx, (label, series) in enumerate(panels):
        top = margin_t + idx * (panel_h + gap)
        bottom = top + panel_h
        parts.append(
            f'<rect x="{x0}" y="{top}" width="{x1 - x0}" height="{panel_h}" '
            f'fill="#fcfcfc" stroke="#bbbbbb" stroke-width="1"/>'
        )
        if series is None or series.size == 0:
            parts.append(
                f'<text x="{(x0 + x1) / 2:.1f}" y="{(top + bottom) / 2:.1f}" '
                f'text-anchor="middle" font-size="14" fill="#999999">（无数据）</text>'
            )
            continue

        vals = np.asarray(series, dtype=np.float64)
        finite = np.isfinite(vals)
        lo = float(np.min(vals[finite])) if finite.any() else 0.0
        hi = float(np.max(vals[finite])) if finite.any() else 1.0
        span = hi - lo
        if span <= 0.0:
            span = max(abs(hi), 1.0) * 0.2
            lo, hi = lo - span / 2.0, hi + span / 2.0
        else:
            lo, hi = lo - 0.08 * span, hi + 0.08 * span

        def sy(val: float) -> float:
            return bottom - (val - lo) / (hi - lo) * panel_h

        for tick in _nice_ticks(lo, hi, 5):
            y = sy(tick)
            if top - 1 <= y <= bottom + 1:
                parts.append(
                    f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                    f'stroke="#e6e6e6" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-size="12" fill="#444444">{_escape(_fmt(tick))}</text>'
                )
        if lo < 0.0 < hi:
            y = sy(0.0)
            parts.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                f'stroke="#999999" stroke-width="1" stroke-dasharray="4,3"/>'
            )
        pts = " ".join(
            f"{sx(float(tv)):.1f},{sy(float(vv)):.1f}"
            for tv, vv in zip(t, vals)
            if math.isfinite(float(vv))
        )
        color = "#1f77b4" if idx % 2 == 0 else "#d62728"
        if pts:
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.4"/>'
            )
        cy = (top + bottom) / 2.0
        parts.append(
            f'<text x="20" y="{cy:.1f}" font-size="13" fill="#222222" '
            f'transform="rotate(-90 20 {cy:.1f})" text-anchor="middle">{_escape(label)}</text>'
        )
        if idx == len(panels) - 1:
            for tick in _nice_ticks(t_min, t_max, 8):
                x = sx(tick)
                parts.append(
                    f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 5}" '
                    f'stroke="#666666" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" '
                    f'font-size="12" fill="#444444">{_escape(_fmt(tick))}</text>'
                )
            parts.append(
                f'<text x="{(x0 + x1) / 2:.1f}" y="{bottom + 40}" text-anchor="middle" '
                f'font-size="13" fill="#222222">时间 t [s]</text>'
            )

    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts) + "\n")
    return path


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


__all__ = [
    "NUMERIC_COLUMNS",
    "read_history",
    "matplotlib_available",
    "make_time_history_figure",
    "save_time_history",
    "write_svg",
]

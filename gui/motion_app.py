"""运动求解器图形界面（Tkinter）：写配置 → 新控制台计算 → 读 CSV 画时历曲线。"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from fk.api import FKModel
from fk.types import FKError

from motion.case import load_case, measure_compute_time
from motion.config import MotionConfig, load_config, save_config
from motion.launcher import (
    child_error_log_path,
    default_csv_path,
    default_output_dir,
    spawn_console_run,
)
from motion.placement import AXIS_CHOICES, body_vertices, body_z_extent, rotation_to_z
from motion.plot import matplotlib_available, save_time_history
from motion.stability import describe_stability, estimate_stiffness
from motion.types import MotionError

_APP_TITLE = "运动求解器（垂荡 ζ / 纵摇 θ，可关闭纵摇只算垂荡）— 耦合 F-K 力求解器"


def result_is_fresh(csv_path: str, started_at: float, tolerance_s: float = 1.5) -> bool:
    """CSV 是否由本次计算写出（mtime 不早于开始时间，留一点文件系统时钟容差）。"""
    if not csv_path:
        return False
    try:
        mtime = os.path.getmtime(csv_path)
    except OSError:
        return False
    return mtime >= float(started_at) - float(tolerance_s)


class MotionApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(_APP_TITLE)
        self.geometry("900x760")
        self.minsize(860, 700)

        self._proc: Optional[Any] = None
        self._last_csv: str = ""          # 最近一次“成功”的结果（查看曲线用）
        self._run_csv: str = ""           # 当前这一次计算的 CSV
        self._run_started_at: float = 0.0
        self._error_log: str = ""
        self._poll_after_id: Optional[str] = None
        self._mesh_cache: Dict[str, Any] = {}
        self._figure_windows: list = []

        self._vars: Dict[str, tk.Variable] = {}
        self._build_vars()
        self._build_widgets()

        self.status = tk.StringVar(value="填写参数后点“开始计算”；F-K 力在每一步实时计算。")
        ttk.Label(self, textvariable=self.status, anchor="w", relief="sunken",
                  padding=(8, 4)).grid(row=2, column=0, sticky="we", padx=8, pady=(0, 8))

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_vars(self) -> None:
        text_defaults = {
            "obj_path": "",
            "mesh_scale": "1.0",
            "density": "",
            "draft": "",
            "axis": "z",
            "rho": "1000",
            "g": "9.81",
            "amplitude": "",
            "wavelength": "",
            "phase": "0",
            "A33": "0",
            "A55": "0",
            "A35": "0",
            "B33": "0",
            "B55": "0",
            "B35": "0",
            "dt": "0.01",
            "t_end": "10",
            "q0_zeta": "0",
            "q0_theta": "0",
            "qd0_zeta": "0",
            "qd0_theta": "0",
            "csv_path": "",
            "progress_every": "0.5",
            "rel_tol": "1e-4",
            "max_level": "8",
            "gauss_order": "7",
        }
        for key, value in text_defaults.items():
            self._vars[key] = tk.StringVar(value=value)
        self._vars["flip"] = tk.BooleanVar(value=False)
        self._vars["coupling"] = tk.BooleanVar(value=False)
        self._vars["enable_pitch"] = tk.BooleanVar(value=True)
        self._vars["make_plot"] = tk.BooleanVar(value=True)
        self._vars["wave_info"] = tk.StringVar(value="")
        self._vars["mesh_info"] = tk.StringVar(value="（尚未读取网格）")

    def _entry(self, parent: ttk.Frame, row: int, col: int, label: str,
               key: str, width: int = 16) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 6), pady=3)
        entry = ttk.Entry(parent, textvariable=self._vars[key], width=width)
        entry.grid(row=row, column=col + 1, sticky="we", pady=3)
        return entry

    def _build_widgets(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 4))

        self._build_tab_body(notebook)
        self._build_tab_coeff(notebook)
        self._build_tab_time(notebook)
        self._build_tab_fk(notebook)
        self._toggle_pitch()

        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="we", padx=8, pady=4)
        ttk.Button(bar, text="载入配置…", command=self._load_config_file).pack(side="left")
        ttk.Button(bar, text="保存配置…", command=self._save_config_file).pack(side="left", padx=6)
        ttk.Button(bar, text="读取网格信息", command=self._read_mesh_info).pack(side="left")
        self.btn_start = ttk.Button(bar, text="开始计算", command=self._start)
        self.btn_start.pack(side="right")
        ttk.Button(bar, text="查看时历曲线", command=self._show_last_figure).pack(side="right", padx=6)

    def _build_tab_body(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=10)
        notebook.add(frame, text="物体与波场")
        frame.columnconfigure(1, weight=1)

        box_obj = ttk.LabelFrame(frame, text="OBJ 网格与初始放置", padding=8)
        box_obj.grid(row=0, column=0, sticky="we")
        box_obj.columnconfigure(1, weight=1)

        ttk.Label(box_obj, text="OBJ 文件").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(box_obj, textvariable=self._vars["obj_path"]).grid(
            row=0, column=1, sticky="we", pady=3
        )
        ttk.Button(box_obj, text="浏览…", command=self._browse_obj).grid(
            row=0, column=2, padx=(6, 0), pady=3
        )

        self._entry(box_obj, 1, 0, "网格单位→m", "mesh_scale")
        self._entry(box_obj, 1, 2, "物体密度 ρs [kg/m³]", "density")

        self._entry(box_obj, 2, 0, "吃水 draft [m]", "draft")
        ttk.Label(box_obj, text="对称轴").grid(row=2, column=2, sticky="w", padx=(16, 6), pady=3)
        axis_box = ttk.Combobox(
            box_obj, textvariable=self._vars["axis"], values=list(AXIS_CHOICES), width=6,
            state="readonly",
        )
        axis_box.grid(row=2, column=3, sticky="w", pady=3)
        ttk.Checkbutton(box_obj, text="轴向翻转", variable=self._vars["flip"]).grid(
            row=2, column=4, sticky="w", padx=(8, 0), pady=3
        )

        info = ttk.Label(
            box_obj, textvariable=self._vars["mesh_info"], justify="left",
            wraplength=780, foreground="#333333",
        )
        info.grid(row=3, column=0, columnspan=5, sticky="we", pady=(8, 0))

        box_wave = ttk.LabelFrame(frame, text="流体与波浪（与 F-K 同一套参数，原样传入）", padding=8)
        box_wave.grid(row=1, column=0, sticky="we", pady=(10, 0))
        self._entry(box_wave, 0, 0, "流体密度 ρ [kg/m³]", "rho")
        self._entry(box_wave, 0, 2, "重力加速度 g [m/s²]", "g")
        self._entry(box_wave, 1, 0, "波幅 a [m]", "amplitude")
        self._entry(box_wave, 1, 2, "初相位 ε [rad]", "phase")
        self._entry(box_wave, 2, 0, "波长 λ [m]", "wavelength")
        ttk.Label(box_wave, textvariable=self._vars["wave_info"], foreground="#555555").grid(
            row=2, column=2, columnspan=2, sticky="w", padx=(16, 0)
        )
        for key in ("wavelength", "rho", "g"):
            self._vars[key].trace_add("write", lambda *_: self._update_wave_info())
        self._update_wave_info()

        note = ("约定：全局系 Z 向上、X 沿波向、Y=Z×X；η=a·cos(ωt−kX+ε)，"
                "p=ρga·e^{kZ}·cos(ωt−kX+ε)，ω=√(gk)（无限水深）。\n"
                "吃水指物体最低点到静水面的距离；形心水平位置固定在 (0, 0)。")
        ttk.Label(frame, text=note, justify="left", wraplength=820,
                  foreground="#666666").grid(row=2, column=0, sticky="we", pady=(10, 0))

    def _build_tab_coeff(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=10)
        notebook.add(frame, text="附加质量与阻尼")

        box = ttk.LabelFrame(
            frame, text="Capytaine 常系数（参考点 = 形心 G，按自由度号填写）", padding=8
        )
        box.grid(row=0, column=0, sticky="we")

        ttk.Label(box, text="附加质量 A", font=("", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 2)
        )
        self._entry(box, 1, 0, "A33 垂荡 [kg]", "A33")
        self.entry_A55 = self._entry(box, 1, 2, "A55 纵摇 [kg·m²]", "A55")

        ttk.Label(box, text="辐射阻尼 B", font=("", 10, "bold")).grid(
            row=3, column=0, sticky="w", pady=(10, 2)
        )
        self._entry(box, 4, 0, "B33 垂荡 [kg/s]", "B33")
        self.entry_B55 = self._entry(box, 4, 2, "B55 纵摇 [kg·m²/s]", "B55")

        ttk.Checkbutton(
            box, text="启用垂荡-纵摇耦合项（不对称/非圆柱物体才需要）",
            variable=self._vars["coupling"], command=self._toggle_coupling,
        ).grid(row=6, column=0, columnspan=4, sticky="w", pady=(12, 2))
        self.entry_A35 = self._entry(box, 7, 0, "A35 = A53 [kg·m]", "A35")
        self.entry_B35 = self._entry(box, 7, 2, "B35 = B53 [kg·m²/s]", "B35")
        self._toggle_coupling()

        note = (
            "圆柱（绕 Z 轴对称）只有 A33、A55、B33、B55 四个数，"
            "垂荡-纵摇耦合项 A35=A53、B35=B53 恒等于 0：\n"
            "垂荡辐射势是 m=0 的轴对称场，对 y 轴的压力力矩在整圈上奇函数积分为 0；"
            "纵摇辐射势是 m=1 的 cosθ 场，竖向合力在整圈上也为 0。\n"
            "注意：解耦只针对辐射（A/B）。F-K 的入射激励仍然同时给 Fz 与 My，"
            "Q_diff 里 A33·a_z 与 A55·α_y 各自负责垂荡/纵摇。\n"
            "系数应与 F-K 用同一参考点（这里固定为形心，ref_point_B=(0,0,0)）；"
            "若 Capytaine 用别的参考点，请先做平行轴换算。"
        )
        ttk.Label(frame, text=note, justify="left", wraplength=820,
                  foreground="#555555").grid(row=1, column=0, sticky="we", pady=(10, 0))

    def _build_tab_time(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=10)
        notebook.add(frame, text="时间推进与输出")
        frame.columnconfigure(1, weight=1)

        box = ttk.LabelFrame(frame, text="时间推进（固定步长 RK4，每步 4 次 F-K）", padding=8)
        box.grid(row=0, column=0, sticky="we")
        self._entry(box, 0, 0, "时间步 dt [s]", "dt")
        self._entry(box, 0, 2, "计算总时长 t_end [s]", "t_end")
        self._entry(box, 1, 0, "初始垂荡 ζ0 [m]", "q0_zeta")
        self.entry_q0_theta = self._entry(box, 1, 2, "初始纵摇 θ0 [rad]", "q0_theta")
        self._entry(box, 2, 0, "初始 ζ̇0 [m/s]", "qd0_zeta")
        self.entry_qd0_theta = self._entry(box, 2, 2, "初始 θ̇0 [rad/s]", "qd0_theta")
        self._entry(box, 3, 0, "进度刷新间隔 [s]", "progress_every")
        ttk.Checkbutton(
            box,
            text="启用纵摇自由度 θ（关闭后只算垂荡 ζ，A55/B55/A35/B35 与 θ0/θ̇0 不参与计算）",
            variable=self._vars["enable_pitch"],
            command=self._toggle_pitch,
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))

        box_out = ttk.LabelFrame(frame, text="输出", padding=8)
        box_out.grid(row=1, column=0, sticky="we", pady=(10, 0))
        box_out.columnconfigure(1, weight=1)
        ttk.Label(box_out, text="结果 CSV").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        ttk.Entry(box_out, textvariable=self._vars["csv_path"]).grid(
            row=0, column=1, sticky="we", pady=3
        )
        ttk.Button(box_out, text="另存为…", command=self._browse_csv).grid(
            row=0, column=2, padx=(6, 0), pady=3
        )
        ttk.Checkbutton(
            box_out, text="计算结束后自动显示 ζ(t)、θ(t) 时历曲线",
            variable=self._vars["make_plot"],
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        ttk.Label(
            frame,
            text=("配置会另存为与 CSV 同名的 .motion.json，方便复现；\n"
                  "计算在独立命令行窗口里跑，关掉该窗口即可中止；结束后窗口自动关闭。\n"
                  "失败时界面会弹窗并显示错误日志（与 .motion.json 同名的 .error.log）。"),
            justify="left", foreground="#666666",
        ).grid(row=2, column=0, sticky="we", pady=(10, 0))

    def _build_tab_fk(self, notebook: ttk.Notebook) -> None:
        frame = ttk.Frame(notebook, padding=10)
        notebook.add(frame, text="F-K 精度")
        box = ttk.LabelFrame(frame, text="F-K 求解器选项（每步 4 次调用）", padding=8)
        box.grid(row=0, column=0, sticky="we")
        self._entry(box, 0, 0, "窄带相对误差 rel_tol", "rel_tol")
        self._entry(box, 0, 2, "最大细分层 max_level", "max_level")
        ttk.Label(box, text="数值叶子 Gauss 点数").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(box, textvariable=self._vars["gauss_order"], values=["3", "7"],
                     width=6, state="readonly").grid(row=1, column=1, sticky="w", pady=3)

        ttk.Label(
            frame,
            text=("mesh 越细、max_level 越大，单步越慢；rel_tol=1e-4 是论文默认值。\n"
                  "窄带未收敛只会给出警告（status=E_NOT_CONVERGED），结果仍可用。"),
            justify="left", foreground="#666666",
        ).grid(row=1, column=0, sticky="we", pady=(10, 0))

    def _toggle_coupling(self) -> None:
        enabled = bool(self._vars["enable_pitch"].get()) and bool(
            self._vars["coupling"].get()
        )
        state = "normal" if enabled else "disabled"
        for entry in (self.entry_A35, self.entry_B35):
            entry.configure(state=state)
        if not enabled:
            self._vars["A35"].set("0")
            self._vars["B35"].set("0")

    def _toggle_pitch(self) -> None:
        enabled = bool(self._vars["enable_pitch"].get())
        state = "normal" if enabled else "disabled"
        for entry in (
            self.entry_A55,
            self.entry_B55,
            self.entry_q0_theta,
            self.entry_qd0_theta,
        ):
            entry.configure(state=state)
        if not enabled:
            self._vars["q0_theta"].set("0")
            self._vars["qd0_theta"].set("0")
            self._vars["coupling"].set(False)
        self._toggle_coupling()

    def _update_wave_info(self) -> None:
        try:
            rho = float(self._vars["rho"].get())
            g = float(self._vars["g"].get())
            lam = float(self._vars["wavelength"].get())
            if rho <= 0 or g <= 0 or lam <= 0:
                raise ValueError
            k = 2.0 * 3.141592653589793 / lam
            omega = (g * k) ** 0.5
            period = 2.0 * 3.141592653589793 / omega
            self._vars["wave_info"].set(f"k={k:.5g} 1/m，ω={omega:.5g} rad/s，T={period:.5g} s")
        except Exception:
            self._vars["wave_info"].set("k、ω、T 待定")

    def _browse_obj(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 OBJ 网格", filetypes=[("OBJ 网格", "*.obj"), ("所有文件", "*.*")]
        )
        if path:
            self._vars["obj_path"].set(path)
            if not self._vars["csv_path"].get():
                stem = os.path.splitext(os.path.basename(path))[0]
                self._vars["csv_path"].set(str(default_output_dir() / f"{stem}_motion.csv"))

    def _browse_csv(self) -> None:
        path = filedialog.asksaveasfilename(
            title="结果 CSV 保存为", defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")],
        )
        if path:
            self._vars["csv_path"].set(path)

    def _on_close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            if not messagebox.askyesno(
                "计算进行中",
                "计算还在运行。关闭界面不会停止计算（可在控制台窗口按 Ctrl+C 或关闭窗口中止）。\n"
                "确定要关闭界面吗？",
            ):
                return
        self.destroy()

    def _read_mesh_info(self) -> None:
        try:
            obj_path = str(self._vars["obj_path"].get()).strip()
            if not obj_path:
                raise ValueError("请先选择 OBJ 文件")
            if not os.path.isfile(obj_path):
                raise ValueError(f"OBJ 文件不存在：{obj_path}")
            mesh_scale = float(self._vars["mesh_scale"].get())
            density = float(self._vars["density"].get())
            if density <= 0:
                raise ValueError("物体密度必须 > 0")
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        self._vars["mesh_info"].set("正在读取网格…")
        key = f"{obj_path}|{mesh_scale}|{density}"
        cached = self._mesh_cache.get(key)
        if cached is not None:
            self._apply_mesh_info(cached)
            return

        def worker() -> None:
            try:
                model = FKModel.from_file(obj_path, density=density,
                                          mesh_scale=mesh_scale, validate=True)
            except FKError as exc:
                self.after(0, lambda: self._mesh_failed(f"{exc}"))
                return
            self.after(0, lambda: self._mesh_loaded(key, model))

        threading.Thread(target=worker, daemon=True).start()

    def _mesh_failed(self, message: str) -> None:
        self._vars["mesh_info"].set("读取失败：" + message)
        messagebox.showerror("网格读取失败", message)

    def _mesh_loaded(self, key: str, model: FKModel) -> None:
        self._mesh_cache[key] = model
        self._apply_mesh_info(model)

    def _apply_mesh_info(self, model: FKModel) -> None:
        verts = body_vertices(model)
        try:
            draft = float(self._vars["draft"].get())
        except Exception:
            draft = None
        try:
            R_BG0 = rotation_to_z(str(self._vars["axis"].get()), bool(self._vars["flip"].get()))
        except MotionError:
            R_BG0 = None

        lines = [
            f"体积 V={model.volume:.6g} m³，质量 m={model.mass:.6g} kg，"
            f"惯性 Ixx={model.inertia[0, 0]:.6g}、Iyy={model.inertia[1, 1]:.6g}、"
            f"Izz={model.inertia[2, 2]:.6g} kg·m²",
            f"物体系包围盒：x∈[{verts[:, 0].min():.6g}, {verts[:, 0].max():.6g}]，"
            f"y∈[{verts[:, 1].min():.6g}, {verts[:, 1].max():.6g}]，"
            f"z∈[{verts[:, 2].min():.6g}, {verts[:, 2].max():.6g}] m；"
            f"面元 {model.panels.count} 个",
        ]
        if draft is not None and R_BG0 is not None:
            z_min, z_max = body_z_extent(model, R_BG0)
            r_z = -draft - z_min
            lines.append(
                f"按 draft={draft:g} m 放置：r_G0=(0, 0, {r_z:.6g}) m，"
                f"全局 z∈[{z_min + r_z:.6g}, {z_max + r_z:.6g}] m"
            )
        self._vars["mesh_info"].set("\n".join(lines))

    def _collect(self) -> MotionConfig:
        def num(key: str, name: str) -> float:
            raw = str(self._vars[key].get()).strip()
            if not raw:
                raise ValueError(f"请填写{name}")
            try:
                return float(raw)
            except ValueError:
                raise ValueError(f"{name} 必须是数值，当前为 {raw!r}")

        def opt_num(key: str, name: str, default: float) -> float:
            raw = str(self._vars[key].get()).strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError:
                raise ValueError(f"{name} 必须是数值，当前为 {raw!r}")

        enable_pitch = bool(self._vars["enable_pitch"].get())
        coupling = bool(self._vars["coupling"].get()) and enable_pitch
        a35 = opt_num("A35", "A35", 0.0) if coupling else 0.0
        b35 = opt_num("B35", "B35", 0.0) if coupling else 0.0
        cfg = MotionConfig(
            obj_path=str(self._vars["obj_path"].get()).strip(),
            density=num("density", "物体密度"),
            draft=num("draft", "吃水"),
            amplitude=num("amplitude", "波幅"),
            wavelength=num("wavelength", "波长"),
            dt=num("dt", "时间步"),
            t_end=num("t_end", "计算总时长"),
            A=(
                (num("A33", "A33"), a35),
                (a35, num("A55", "A55") if enable_pitch else 0.0),
            ),
            B=(
                (num("B33", "B33"), b35),
                (b35, num("B55", "B55") if enable_pitch else 0.0),
            ),
            mesh_scale=num("mesh_scale", "网格单位→m"),
            axis=str(self._vars["axis"].get()),
            flip=bool(self._vars["flip"].get()),
            rho=num("rho", "流体密度"),
            g=num("g", "重力加速度"),
            phase=opt_num("phase", "初相位", 0.0),
            rel_tol=opt_num("rel_tol", "rel_tol", 1e-4),
            max_level=int(opt_num("max_level", "max_level", 8)),
            gauss_order=int(opt_num("gauss_order", "gauss_order", 7)),
            q0=(
                opt_num("q0_zeta", "初始垂荡", 0.0),
                opt_num("q0_theta", "初始纵摇", 0.0) if enable_pitch else 0.0,
            ),
            qd0=(
                opt_num("qd0_zeta", "初始垂荡速度", 0.0),
                opt_num("qd0_theta", "初始纵摇角速度", 0.0) if enable_pitch else 0.0,
            ),
            csv_path=str(self._vars["csv_path"].get()).strip(),
            progress_every_s=opt_num("progress_every", "进度刷新间隔", 0.5),
            enable_pitch=enable_pitch,
        )
        return cfg

    def _fill(self, cfg: MotionConfig) -> None:
        values = {
            "obj_path": cfg.obj_path,
            "mesh_scale": f"{cfg.mesh_scale:g}",
            "density": f"{cfg.density:g}",
            "draft": f"{cfg.draft:g}",
            "axis": cfg.axis,
            "rho": f"{cfg.rho:g}",
            "g": f"{cfg.g:g}",
            "amplitude": f"{cfg.amplitude:g}",
            "wavelength": f"{cfg.wavelength:g}",
            "phase": f"{cfg.phase:g}",
            "A33": f"{cfg.A33:g}",
            "A55": f"{cfg.A55:g}",
            "A35": f"{cfg.A35:g}",
            "B33": f"{cfg.B33:g}",
            "B55": f"{cfg.B55:g}",
            "B35": f"{cfg.B35:g}",
            "dt": f"{cfg.dt:g}",
            "t_end": f"{cfg.t_end:g}",
            "q0_zeta": f"{cfg.q0[0]:g}",
            "q0_theta": f"{cfg.q0[1]:g}",
            "qd0_zeta": f"{cfg.qd0[0]:g}",
            "qd0_theta": f"{cfg.qd0[1]:g}",
            "csv_path": cfg.csv_path,
            "progress_every": f"{cfg.progress_every_s:g}",
            "rel_tol": f"{cfg.rel_tol:g}",
            "max_level": f"{cfg.max_level:d}",
            "gauss_order": f"{cfg.gauss_order:d}",
        }
        for key, value in values.items():
            self._vars[key].set(value)
        self._vars["flip"].set(bool(cfg.flip))
        self._vars["enable_pitch"].set(bool(cfg.enable_pitch))
        coupled = bool(cfg.enable_pitch) and (
            abs(cfg.A35) > 0.0 or abs(cfg.B35) > 0.0
        )
        self._vars["coupling"].set(coupled)
        self._toggle_pitch()
        self._update_wave_info()

    def _load_config_file(self) -> None:
        path = filedialog.askopenfilename(
            title="载入配置", filetypes=[("JSON 配置", "*.json"), ("所有文件", "*.*")]
        )
        if not path:
            return
        try:
            cfg = load_config(path)
        except MotionError as exc:
            messagebox.showerror("载入失败", str(exc))
            return
        self._fill(cfg)
        self.status.set(f"已载入配置：{path}")

    def _save_config_file(self) -> None:
        try:
            cfg = self._collect()
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        path = filedialog.asksaveasfilename(
            title="保存配置", defaultextension=".json",
            filetypes=[("JSON 配置", "*.json")],
        )
        if not path:
            return
        try:
            save_config(cfg, path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.status.set(f"配置已保存：{path}")

    def _start(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                messagebox.showinfo(
                    "正在计算", "上一次计算还在运行，请等它结束或关闭那个控制台窗口。"
                )
                return
            self._poll_process()
        try:
            cfg = self._collect()
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        problem = cfg.check()
        if problem is not None:
            messagebox.showerror("参数错误", problem)
            return
        if not cfg.csv_path:
            stem = os.path.splitext(os.path.basename(cfg.obj_path))[0]
            cfg = cfg.with_changes(csv_path=str(default_csv_path(f"{stem}_motion.csv")))
            self._vars["csv_path"].set(cfg.csv_path)
        if not cfg.csv_path.lower().endswith(".csv"):
            cfg = cfg.with_changes(csv_path=cfg.csv_path + ".csv")
            self._vars["csv_path"].set(cfg.csv_path)

        self.btn_start.configure(state="disabled")
        self.status.set("正在加载网格并装配算例…")
        threading.Thread(target=self._start_worker, args=(cfg,), daemon=True).start()

    def _post(self, callback) -> None:
        try:
            self.after(0, callback)
        except RuntimeError:
            pass

    def _start_worker(self, cfg: MotionConfig) -> None:
        try:
            case = load_case(cfg)
        except MotionError as exc:
            message = str(exc)
            self._post(lambda: self._start_failed(message))
            return
        except Exception as exc:          # 意外错误也要恢复按钮并提示
            message = f"加载网格时发生未预期错误：{exc}"
            self._post(lambda: self._start_failed(message))
            return

        try:
            per_call = measure_compute_time(case)
        except Exception as exc:
            message = f"试算 F-K 失败：{exc}"
            self._post(lambda: self._start_failed(message))
            return

        try:
            est = estimate_stiffness(case)
            stability_text = describe_stability(est)
            stable = est.heave_stable and (est.pitch_stable or not cfg.enable_pitch)
            if not cfg.enable_pitch:
                stability_text += "（当前关闭纵摇，只校核垂荡）"
        except MotionError:
            stability_text = "静稳性：诊断失败"
            stable = True
        except Exception as exc:
            stability_text = f"静稳性：诊断失败（{exc}）"
            stable = True

        self._post(
            lambda: self._start_spawn(
                cfg, case.n_steps, per_call, stability_text, stable
            )
        )

    def _start_failed(self, message: str) -> None:
        self.btn_start.configure(state="normal")
        self.status.set("加载失败，未启动计算。")
        messagebox.showerror("加载失败", message)

    def _start_spawn(
        self,
        cfg: MotionConfig,
        n_steps: int,
        per_call: float,
        stability_text: str = "",
        stable: bool = True,
    ) -> None:
        json_path = os.path.splitext(cfg.csv_path)[0] + ".motion.json"
        try:
            save_config(cfg, json_path)
        except Exception as exc:
            fallback = str(default_output_dir() / f"motion_{os.getpid()}.json")
            try:
                save_config(cfg, fallback)
                json_path = fallback
            except Exception as exc2:
                self.btn_start.configure(state="normal")
                self.status.set("配置保存失败，未启动计算。")
                messagebox.showerror(
                    "保存配置失败",
                    f"无法写入配置：\n{json_path}\n{exc}\n\n备用路径：\n{fallback}\n{exc2}",
                )
                return

        self._run_csv = cfg.csv_path
        self._run_started_at = time.time()
        self._error_log = str(child_error_log_path(json_path))
        try:
            # 子进程自行退出，结果由退出码 + CSV 时间戳判定
            self._proc = spawn_console_run(json_path, pause=False)
        except Exception as exc:
            self.btn_start.configure(state="normal")
            self.status.set("启动计算进程失败。")
            messagebox.showerror("启动失败", f"无法打开命令行窗口：{exc}")
            return

        self.btn_start.configure(state="normal")
        total_s = per_call * (4 * n_steps + 1)
        if stable:
            warn = ""
        elif not cfg.enable_pitch:
            warn = " ⚠ 垂荡静不稳定，ζ 会持续增大！"
        else:
            warn = " ⚠ 静不稳定（GM<0），θ/ζ 会持续增大！"
        self.status.set(
            f"已在新命令行窗口开始计算：{n_steps} 步，单次 F-K ≈ {per_call * 1e3:.0f} ms，"
            f"预计总耗时 ≈ {total_s:.1f} s。{stability_text}{warn}"
        )
        self._schedule_poll(1000)

    def _schedule_poll(self, delay_ms: int) -> None:
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except Exception:
                pass
        self._poll_after_id = self.after(delay_ms, self._poll_process)

    def _error_log_tail(self, max_lines: int = 25) -> str:
        path = self._error_log
        if not path:
            return ""
        if not os.path.isfile(path):
            return f"\n错误日志：{path}\n（未生成：子进程可能没有真正启动）"
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()
        except OSError as exc:
            return f"\n错误日志：{path}\n（读取失败：{exc}）"
        tail = "".join(lines[-int(max_lines):]).strip()
        return f"\n错误日志：{path}\n{tail}" if tail else f"\n错误日志：{path}（空）"

    def _poll_process(self) -> None:
        proc = self._proc
        if proc is None:
            return
        code = proc.poll()
        if code is None:
            self._schedule_poll(1000)
            return

        self._proc = None
        self._poll_after_id = None
        csv_path = self._run_csv

        if code != 0:
            self.status.set(f"计算失败（退出码 {code}），未更新时历曲线。")
            messagebox.showerror(
                "计算失败",
                f"计算进程异常结束（退出码 {code}）。\n"
                f"CSV：{csv_path or '（未指定）'}\n"
                + self._error_log_tail(),
            )
            return

        if not csv_path or not os.path.isfile(csv_path):
            self.status.set("计算结束，但没有找到结果 CSV。")
            messagebox.showerror(
                "没有结果",
                f"计算进程已结束，但没有找到结果 CSV：\n{csv_path or '（未指定）'}\n"
                + self._error_log_tail(),
            )
            return

        if not result_is_fresh(csv_path, self._run_started_at):
            self.status.set("结果 CSV 没有更新（可能是旧文件），未显示曲线。")
            messagebox.showerror(
                "结果未更新",
                f"这次计算没有写出新的 CSV：\n{csv_path}\n\n"
                "为避免把上一次的曲线当成新结果，本次不显示曲线。\n"
                + self._error_log_tail(),
            )
            return

        self._last_csv = csv_path
        self.status.set(f"计算完成（退出码 0）。结果：{csv_path}")
        if bool(self._vars["make_plot"].get()):
            self._show_figure(csv_path)

    def _show_last_figure(self) -> None:
        csv_path = self._last_csv or str(self._vars["csv_path"].get()).strip()
        if not csv_path or not os.path.isfile(csv_path):
            messagebox.showinfo("没有结果", "还没有可用的结果 CSV，请先完成一次计算。")
            return
        self._show_figure(csv_path)

    def _show_figure(self, csv_path: str) -> None:
        if not matplotlib_available():
            try:
                path = save_time_history(csv_path)
                os.startfile(path)      # Windows 默认程序打开（PNG 或 SVG）
                self.status.set(f"时历曲线已保存并用默认程序打开：{path}")
            except Exception as exc:
                messagebox.showerror("出图失败", str(exc))
            return

        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

            from motion.plot import make_time_history_figure, read_history

            fig = make_time_history_figure(read_history(csv_path))
            win = tk.Toplevel(self)
            win.title(f"时历曲线 — {os.path.basename(csv_path)}")
            win.geometry("980x680")
            canvas = FigureCanvasTkAgg(fig, master=win)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            toolbar = NavigationToolbar2Tk(canvas, win)
            toolbar.update()

            bar = ttk.Frame(win)
            bar.pack(fill="x", padx=8, pady=6)

            def save_png() -> None:
                out = filedialog.asksaveasfilename(
                    title="保存时历曲线", defaultextension=".png",
                    filetypes=[("PNG 图片", "*.png"), ("SVG 矢量图", "*.svg"), ("PDF", "*.pdf")],
                    initialfile=os.path.splitext(os.path.basename(csv_path))[0] + "_time_history.png",
                )
                if not out:
                    return
                fig.savefig(out, dpi=200)
                self.status.set(f"时历曲线已保存：{out}")

            ttk.Button(bar, text="保存图片…", command=save_png).pack(side="right")

            def close_figure() -> None:
                try:
                    self._figure_windows.remove(win)
                except ValueError:
                    pass
                win.destroy()

            win.protocol("WM_DELETE_WINDOW", close_figure)
            self._figure_windows.append(win)
            self.status.set(f"已显示时历曲线：{csv_path}")
        except Exception as exc:
            messagebox.showerror("出图失败", str(exc))


def main() -> int:
    from motion.launcher import hide_own_console, is_frozen

    if is_frozen():
        hide_own_console()
    app = MotionApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

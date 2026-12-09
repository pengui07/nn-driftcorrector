import atexit
import ctypes
import json
import math
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

try:
    import winsound
except Exception:
    winsound = None

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import hidhide
from nn_finetune import (
    FINETUNE_PHASES,
    TOTAL_CAPTURE_SECS,
    finetune_from_capture,
    phase_at_time,
)
from nn_gate import NNGateCorrector
from xinput_reader import XboxReader

CONFIG_PATH = Path(__file__).with_name("config.json")
CIRCLE_LOG_PATH = Path(__file__).with_name("circle_log.json")
WEIGHTS_PATH = Path(__file__).with_name("nn_weights.json")
RIGHT_WEIGHTS_PATH = Path(__file__).with_name("nn_weights_right.json")
BASE_WEIGHTS_PATH = Path(__file__).with_name("nn_weights_base.json")
CIRCLE_CAPTURE_SECS = 12.0
POLL_MS = 16
CANVAS = 260
_ZERO_RAW = {"buttons": 0, "left_trigger": 0.0, "right_trigger": 0.0,
             "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
_ZERO_CORRECTED = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
_STICK_WEIGHTS = {"left": WEIGHTS_PATH, "right": RIGHT_WEIGHTS_PATH}
_STICK_AXES = {"left": ("lx", "ly"), "right": ("rx", "ry")}


def _default_stick(dz):
    return {"cx": 0.0, "cy": 0.0, "rx": 1.0, "ry": 1.0, "dz": dz, "nn": True}


def load_config():
    cfg = {
        "left": _default_stick(0.10),
        "right": _default_stick(0.08),
        "hidhide_auto": True,
    }
    try:
        d = json.loads(CONFIG_PATH.read_text())
        if isinstance(d.get("left"), dict):
            cfg["left"].update(d["left"])
        elif "circle_deadzone" in d:
            cfg["left"].update({
                "cx": float(d.get("circle_center_x", 0.0)),
                "cy": float(d.get("circle_center_y", 0.0)),
                "rx": float(d.get("circle_radius_x", 1.0)),
                "ry": float(d.get("circle_radius_y", 1.0)),
                "dz": float(d.get("circle_deadzone", 0.10)),
                "nn": bool(d.get("left_nn_enabled", True)),
            })
        if isinstance(d.get("right"), dict):
            cfg["right"].update(d["right"])
        elif "right_circle_deadzone" in d:
            cfg["right"].update({
                "cx": float(d.get("right_circle_center_x", 0.0)),
                "cy": float(d.get("right_circle_center_y", 0.0)),
                "rx": float(d.get("right_circle_radius_x", 1.0)),
                "ry": float(d.get("right_circle_radius_y", 1.0)),
                "dz": float(d.get("right_circle_deadzone", 0.08)),
                "nn": bool(d.get("right_nn_enabled", True)),
            })
        cfg["hidhide_auto"] = bool(d.get("hidhide_auto", True))
    except Exception:
        pass
    return cfg


def save_config(cfg):
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    except Exception:
        pass


def fit_circle(samples):
    xs = sorted(max(-1.0, min(1.0, float(x))) for x, _ in samples)
    ys = sorted(max(-1.0, min(1.0, float(y))) for _, y in samples)
    n = len(xs)
    if n < 10:
        return {"center_x": 0.0, "center_y": 0.0, "radius_x": 1.0, "radius_y": 1.0, "count": n}
    lo, hi = round(0.005 * (n - 1)), round(0.995 * (n - 1))
    return {
        "center_x": max(-0.7, min(0.7, (xs[lo] + xs[hi]) / 2.0)),
        "center_y": max(-0.7, min(0.7, (ys[lo] + ys[hi]) / 2.0)),
        "radius_x": max(0.30, min(1.05, (xs[hi] - xs[lo]) / 2.0)),
        "radius_y": max(0.30, min(1.05, (ys[hi] - ys[lo]) / 2.0)),
        "count": n,
    }


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Xbox Stick Drift Fix")
        self.geometry("850x375")
        self.minsize(810, 355)
        _k32 = ctypes.windll.kernel32
        _k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        _k32.CreateMutexW.restype = ctypes.c_void_p
        _k32.GetLastError.argtypes = []
        _k32.GetLastError.restype = ctypes.c_ulong
        self._mutex = _k32.CreateMutexW(None, False, "Local\\XboxStickDriftFixNN")
        if _k32.GetLastError() == 183:
            messagebox.showwarning(
                "Already running",
                "Xbox Stick Drift Fix is already running - use the "
                "existing window instead of opening another.")
            self.destroy()
            return
        self.cfg = load_config()
        try:
            self.reader = XboxReader()
        except Exception as e:
            self.reader = None
            self._reader_error = str(e)
        else:
            self._reader_error = None

        self.circle_capturing = False
        self.circle_stick = "left"
        self.circle_start = 0.0
        self.circle_samples = []
        self._finetuning = False
        self.gates = {"left": None, "right": None}
        self._weights_tuned = {"left": False, "right": False}
        self._gate_fit = {"left": None, "right": None}
        self._load_gate("left")
        self._load_gate("right")

        self.pad_index = None
        self.physical_index = None
        self.virtual_index = None
        self._virtual_seen = False
        self.virtual = None
        self.running = False
        self._hidhide_avail = hidhide.available()
        self._hidhide_active = False
        if self._hidhide_avail and self.cfg["hidhide_auto"] and hidhide.is_admin():
            hidhide.set_cloak(False)
        atexit.register(self._cleanup_hidhide)
        self.last_raw = None
        self.last_corrected = None
        self._t_raw = {"left": None, "right": None}
        self._t_corr = {"left": None, "right": None}
        self._t_vals = None
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(POLL_MS, self._poll)

    # ------------------------------------------------------------ stick cfg
    def _stick_fit(self, stick):
        s = self.cfg[stick]
        return (s["cx"], s["cy"], max(0.05, s["rx"]), max(0.05, s["ry"]), s["dz"])

    def _stick_nn_enabled(self, stick):
        return bool(self.cfg[stick]["nn"])

    def _set_stick_fit(self, stick, cx, cy, rx, ry, dz=None):
        s = self.cfg[stick]
        s["cx"], s["cy"], s["rx"], s["ry"] = cx, cy, rx, ry
        if dz is not None:
            s["dz"] = dz

    def _load_gate(self, stick):
        cx, cy, rx, ry, dz = self._stick_fit(stick)
        self._weights_tuned[stick] = False
        w_path = _STICK_WEIGHTS[stick]
        if not w_path.exists():
            w_path = BASE_WEIGHTS_PATH
        try:
            raw_w = json.loads(w_path.read_text())
            self._weights_tuned[stick] = bool(raw_w.get("finetuned", False))
            self.gates[stick] = NNGateCorrector(
                raw_w, center_x=cx, center_y=cy, radius_x=rx, radius_y=ry, deadzone=dz)
        except Exception:
            self.gates[stick] = None
        self._gate_fit[stick] = None if self.gates[stick] is None else (cx, cy, rx, ry, dz)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill="both", expand=True)

        self._canvases = {}
        self._dz_ovals = {}
        self._plot_dz = {}
        self._lbl_raw = {}
        self._lbl_corr = {}

        for stick, title, ax_x, ax_y in (
            ("left", "Left stick", "LX", "LY"),
            ("right", "Right stick", "RX", "RY"),
        ):
            col = ttk.Frame(top)
            col.pack(side="left", fill="y", padx=(0, 10))
            ttk.Label(col, text=title, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(0, 4))
            c = tk.Canvas(col, width=CANVAS, height=CANVAS, bg="#161616",
                          highlightthickness=1, highlightbackground="#444444")
            c.pack(pady=(0, 6))
            h = CANVAS // 2
            s = h - 18
            c.create_rectangle(18, 18, CANVAS - 18, CANVAS - 18, outline="#555555")
            c.create_line(h, 18, h, CANVAS - 18, fill="#333333")
            c.create_line(18, h, CANVAS - 18, h, fill="#333333")
            dz = self._stick_fit(stick)[4]
            self._plot_dz[stick] = dz
            self._dz_ovals[stick] = c.create_oval(
                h - dz * s, h - dz * s, h + dz * s, h + dz * s,
                outline="#777777", fill="#242424")
            self._canvases[stick] = c
            lr = ttk.Label(col, text=f"Raw:   {ax_x} +0.000  {ax_y} +0.000", font=("Consolas", 10))
            lr.pack(anchor="w")
            lc = ttk.Label(col, text=f"Fixed: {ax_x} +0.000  {ax_y} +0.000", font=("Consolas", 10))
            lc.pack(anchor="w")
            self._lbl_raw[stick] = lr
            self._lbl_corr[stick] = lc

        # --- right: controls ---
        right = ttk.Frame(top, width=280)
        right.pack(side="right", fill="y", padx=(4, 0))

        self.v_stick = tk.StringVar(value="left")
        sel = ttk.Frame(right)
        sel.pack(fill="x", pady=(0, 8))
        ttk.Radiobutton(sel, text="Left stick", variable=self.v_stick, value="left",
                        command=self._on_stick_selected).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(sel, text="Right stick", variable=self.v_stick, value="right",
                        command=self._on_stick_selected).pack(side="left")

        self.v_nn_on = tk.BooleanVar(value=self.cfg["left"]["nn"])
        ttk.Checkbutton(right, text="NN gate enabled", variable=self.v_nn_on,
                        command=self._on_nn_toggled).pack(anchor="w", pady=(0, 4))

        self.v_hidhide = tk.BooleanVar(value=self.cfg["hidhide_auto"])
        if self._hidhide_avail:
            ttk.Checkbutton(right, text="HidHide only while running",
                            variable=self.v_hidhide,
                            command=self._on_hidhide_toggled).pack(anchor="w", pady=(0, 8))

        self.v_circle_dz = tk.DoubleVar(value=self.cfg["left"]["dz"])
        ttk.Label(right, text="Circle radial deadzone").pack(anchor="w")
        ttk.Scale(right, from_=0.0, to=0.30, variable=self.v_circle_dz,
                  command=lambda _v: self._on_slider_changed()).pack(fill="x", pady=(4, 0))

        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 9))
        self.lbl_values.pack(anchor="w", pady=(10, 0))

        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(12, 0))
        self.btn_circle = ttk.Button(btns, text="Calibrate circle (12 s)",
                                     command=self._start_circle_capture)
        self.btn_circle.pack(fill="x", pady=(0, 6))
        self.btn_finetune = ttk.Button(
            btns, text=f"Fine-tune NN (~{int(TOTAL_CAPTURE_SECS)} s)",
            command=self._start_finetune)
        self.btn_finetune.pack(fill="x", pady=(0, 6))
        self.btn_start = ttk.Button(btns, text="Start correction (virtual pad)",
                                    command=self._toggle_running)
        self.btn_start.pack(fill="x", pady=(0, 6))
        ttk.Button(btns, text="Reset to defaults", command=self._reset_defaults).pack(fill="x")

    def _on_stick_selected(self):
        stick = self.v_stick.get()
        self.v_circle_dz.set(self._stick_fit(stick)[4])
        self.v_nn_on.set(self._stick_nn_enabled(stick))
        self._t_vals = None

    def _on_nn_toggled(self):
        self._config_from_vars(save=True)
        self._t_vals = None

    def _on_hidhide_toggled(self):
        self.cfg["hidhide_auto"] = bool(self.v_hidhide.get())
        save_config(self.cfg)
        if self.running and self._hidhide_avail:
            if self.cfg["hidhide_auto"] and not self._hidhide_active:
                ok, _ = hidhide.set_cloak(True, register_exe=sys.executable)
                self._hidhide_active = ok
            elif not self.cfg["hidhide_auto"] and self._hidhide_active:
                hidhide.set_cloak(False)
                self._hidhide_active = False

    def _cleanup_hidhide(self):
        if self._hidhide_active:
            self._hidhide_active = False
            hidhide.set_cloak(False)

    def _sync_gates(self):
        for stick in ("left", "right"):
            g = self.gates[stick]
            if g is not None:
                fit = self._stick_fit(stick)
                if fit != self._gate_fit[stick]:
                    self._gate_fit[stick] = fit
                    g.center_x, g.center_y, g.radius_x, g.radius_y, g.deadzone = fit

    def _config_from_vars(self, save=True):
        if hasattr(self, "v_circle_dz"):
            s = self.cfg[self.v_stick.get()]
            s["dz"] = round(self.v_circle_dz.get(), 3)
            s["nn"] = bool(self.v_nn_on.get())
            self._sync_gates()
        if save:
            save_config(self.cfg)

    def _on_slider_changed(self):
        self._config_from_vars(save=False)

    def _reset_defaults(self):
        stick = self.v_stick.get()
        default_dz = 0.10 if stick == "left" else 0.08
        self.v_circle_dz.set(default_dz)
        self.v_nn_on.set(True)
        self.cfg[stick] = _default_stick(default_dz)
        w_path = _STICK_WEIGHTS[stick]
        if self._weights_tuned[stick] and BASE_WEIGHTS_PATH.exists():
            try:
                if stick == "left":
                    w_path.write_text(BASE_WEIGHTS_PATH.read_text())
                elif w_path.exists():
                    w_path.unlink()
                self._load_gate(stick)
            except Exception:
                pass
        self._config_from_vars(save=True)

    # ------------------------------------------------------- calibration
    def _start_circle_capture(self):
        if self.circle_capturing or self._finetuning:
            return
        if self.pad_index is None:
            messagebox.showwarning(
                "No controller",
                "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        self.circle_stick = self.v_stick.get()
        self.circle_samples = []
        self.circle_start = time.monotonic()
        self.circle_capturing = True
        self.btn_circle.config(
            state="disabled",
            text=f"Rotate {self.circle_stick} stick ({CIRCLE_CAPTURE_SECS:.0f} s)...")
        self.btn_finetune.config(state="disabled")

    def _finish_circle_capture(self):
        stick = self.circle_stick
        self.circle_capturing = False
        self.btn_circle.config(state="normal", text="Calibrate circle (12 s)")
        self.btn_finetune.config(state="normal")
        if len(self.circle_samples) < 200:
            return
        fit = fit_circle(self.circle_samples)
        self._set_stick_fit(stick, fit["center_x"], fit["center_y"], fit["radius_x"], fit["radius_y"])
        self._sync_gates()
        save_config(self.cfg)
        xs, ys = zip(*self.circle_samples)
        try:
            CIRCLE_LOG_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stick": stick,
                "fit": fit,
                "x_range": [round(min(xs), 3), round(max(xs), 3)],
                "y_range": [round(min(ys), 3), round(max(ys), 3)],
            }, indent=2))
        except Exception:
            pass

    def _start_finetune(self):
        if self.circle_capturing or self._finetuning:
            return
        if self.pad_index is None or self.reader is None:
            messagebox.showwarning(
                "No controller",
                "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        src_path = BASE_WEIGHTS_PATH if BASE_WEIGHTS_PATH.exists() else WEIGHTS_PATH
        if not src_path.exists():
            messagebox.showerror(
                "Missing weights",
                "Base NN weights file (nn_weights_base.json) not found.")
            return
        stick = self.v_stick.get()
        self._finetuning = True
        self.btn_finetune.config(state="disabled")
        self.btn_circle.config(state="disabled")
        _FineTuneDialog(self, stick, src_path, _STICK_WEIGHTS[stick])

    def _end_finetune(self, stick, reload_gate=False):
        self._finetuning = False
        self.btn_finetune.config(state="normal")
        self.btn_circle.config(state="normal")
        if reload_gate:
            self._load_gate(stick)
        self._t_vals = None

    def _radial_map(self, stick, rx_val, ry_val):
        cx, cy, rad_x, rad_y, dz = self._stick_fit(stick)
        nx = (max(-1.0, min(1.0, float(rx_val))) - cx) / rad_x
        ny = (max(-1.0, min(1.0, float(ry_val))) - cy) / rad_y
        r = math.hypot(nx, ny)
        if r <= dz or r < 1e-9:
            return (0.0, 0.0)
        f = min(1.0, (r - dz) / max(1e-6, 1.0 - dz)) / r
        return (nx * f, ny * f)

    # ------------------------------------------------------------ running
    def _toggle_running(self):
        if self.running:
            self._stop()
            return
        try:
            from virtual_pad import VirtualPad, VirtualPadError
        except ImportError as e:
            messagebox.showerror("Missing package", str(e))
            return
        before = {i for i in range(4) if self.reader.get_state(i) is not None} \
            if self.reader is not None else set()
        if self._hidhide_avail and self.cfg["hidhide_auto"]:
            ok, _ = hidhide.set_cloak(True, register_exe=sys.executable)
            self._hidhide_active = ok
        try:
            self.virtual = VirtualPad()
        except VirtualPadError as e:
            self._cleanup_hidhide()
            messagebox.showerror("Virtual pad unavailable", str(e))
            return
        self.running = True
        self._virtual_seen = False
        self.virtual_index = self._detect_virtual_index(before)
        if self.virtual_index is None:
            self.virtual_index = self.virtual.index
        if self.physical_index is not None and self.physical_index == self.virtual_index:
            self.physical_index = None
        self.btn_start.config(text="Stop correction")

    def _detect_virtual_index(self, before):
        if self.reader is None:
            return None
        for _ in range(40):
            present = {i for i in range(4) if self.reader.get_state(i) is not None}
            new = present - before
            if new:
                self._virtual_seen = True
                return min(new)
            time.sleep(0.05)
        return None

    def _stop(self):
        if self.virtual is not None:
            self.virtual.close()
            self.virtual = None
        self._cleanup_hidhide()
        self.virtual_index = None
        self._virtual_seen = False
        self.running = False
        self.btn_start.config(text="Start correction (virtual pad)")

    def _get_physical_state(self):
        if self.reader is None:
            return None, None
        if not self.running and self.physical_index != self.virtual_index:
            locked = self.physical_index
            checked = -1
            if locked is not None:
                checked = locked
                s = self.reader.get_state(locked)
                if s is not None:
                    return locked, s
                self.physical_index = None
            for i in range(4):
                if i == checked or i == self.virtual_index:
                    continue
                s = self.reader.get_state(i)
                if s is not None:
                    self.physical_index = i
                    return i, s
            return None, None
        present = {}
        for i in range(4):
            s = self.reader.get_state(i)
            if s is not None:
                present[i] = s
        if not present:
            self.physical_index = None
            return None, None
        if self.running and self.virtual_index is not None:
            if self.virtual_index in present:
                self._virtual_seen = True
            elif self._virtual_seen and len(present) == 1:
                only = next(iter(present))
                self.virtual_index = only
                self._virtual_seen = True
                if self.physical_index == only:
                    self.physical_index = None
        if self.physical_index is not None \
                and self.physical_index != self.virtual_index \
                and self.physical_index in present:
            return self.physical_index, present[self.physical_index]
        if self.physical_index is not None and self.physical_index not in present:
            self.physical_index = None
        for i in sorted(present):
            if i == self.virtual_index:
                continue
            self.physical_index = i
            return i, present[i]
        return None, None

    def _set_stick_labels(self, stick, raw_t, corr_t):
        if raw_t != self._t_raw[stick]:
            self._t_raw[stick] = raw_t
            self._lbl_raw[stick].config(text=raw_t)
        if corr_t != self._t_corr[stick]:
            self._t_corr[stick] = corr_t
            self._lbl_corr[stick].config(text=corr_t)

    def _set_vals_label(self, vals_t):
        if vals_t != self._t_vals:
            self._t_vals = vals_t
            self.lbl_values.config(text=vals_t)

    def _correct_stick(self, stick, x, y, now):
        g = self.gates[stick]
        if self._stick_nn_enabled(stick) and g is not None:
            return g.correct(x, y, now=now)
        return self._radial_map(stick, x, y)

    # -------------------------------------------------------------- poll
    def _poll(self):
        self._config_from_vars(save=False)
        idx, raw = self._get_physical_state()
        self.pad_index = idx
        sel = self.v_stick.get()
        if raw is None:
            if self.running and self.virtual is not None:
                self.virtual.update(_ZERO_RAW, _ZERO_CORRECTED)
            self._set_stick_labels("left", "Raw:   LX   ---   LY   ---", "Fixed: LX   ---   LY   ---")
            self._set_stick_labels("right", "Raw:   RX   ---   RY   ---", "Fixed: RX   ---   RY   ---")
            cx, cy, rx, ry, dz = self._stick_fit(sel)
            self._set_vals_label(
                f"{sel} dz {dz:.3f}\n"
                f"fit ({cx:+.2f},{cy:+.2f}) r ({rx:.2f},{ry:.2f})\n"
                f"phys: {self.physical_index}  virt: "
                f"{self.virtual_index if self.running else 'off'}")
            self._draw_plot("left", None, None)
            self._draw_plot("right", None, None)
        else:
            now = time.monotonic()
            clx, cly = self._correct_stick("left", raw["lx"], raw["ly"], now)
            crx, cry = self._correct_stick("right", raw["rx"], raw["ry"], now)
            corrected = {"lx": clx, "ly": cly, "rx": crx, "ry": cry}
            self.last_raw, self.last_corrected = raw, corrected
            self._draw_plot("left", (raw["lx"], raw["ly"]), (clx, cly))
            self._draw_plot("right", (raw["rx"], raw["ry"]), (crx, cry))
            self._set_stick_labels(
                "left",
                f"Raw:   LX {raw['lx']:+.3f}  LY {raw['ly']:+.3f}",
                f"Fixed: LX {clx:+.3f}  LY {cly:+.3f}")
            self._set_stick_labels(
                "right",
                f"Raw:   RX {raw['rx']:+.3f}  RY {raw['ry']:+.3f}",
                f"Fixed: RX {crx:+.3f}  RY {cry:+.3f}")

            cx, cy, rx, ry, dz = self._stick_fit(sel)
            g = self.gates[sel]
            if not self._stick_nn_enabled(sel):
                nn_info = "NN off (radial)"
            elif g is not None:
                tag = "*" if self._weights_tuned[sel] else ""
                nn_info = f"NN v{g.version}{tag} p={g.last_p_rest:.2f}"
            else:
                nn_info = "NN missing"
            self._set_vals_label(
                f"{sel} dz {dz:.3f}  {nn_info}\n"
                f"fit ({cx:+.2f},{cy:+.2f}) r ({rx:.2f},{ry:.2f})\n"
                f"phys: {self.physical_index}  virt: "
                f"{self.virtual_index if self.running else 'off'}")

            if self.running and self.virtual is not None:
                if self._finetuning:
                    self.virtual.update(_ZERO_RAW, _ZERO_CORRECTED)
                else:
                    self.virtual.update(raw, corrected)
            if self.circle_capturing:
                remaining = CIRCLE_CAPTURE_SECS - (now - self.circle_start)
                if remaining > 0:
                    ax_x, ax_y = _STICK_AXES[self.circle_stick]
                    self.circle_samples.append((raw[ax_x], raw[ax_y]))
                    self.btn_circle.config(
                        text=f"Rotate {self.circle_stick} stick ({remaining:.1f} s)...")
                else:
                    self._finish_circle_capture()
        self.after(POLL_MS, self._poll)

    def _draw_plot(self, stick, raw_xy, corr_xy):
        c = self._canvases[stick]
        h = CANVAS // 2
        s = h - 18
        dz = self._stick_fit(stick)[4]
        if dz != self._plot_dz[stick]:
            self._plot_dz[stick] = dz
            c.coords(self._dz_ovals[stick], h - dz * s, h - dz * s, h + dz * s, h + dz * s)
        c.delete("dyn")
        if raw_xy is None:
            c.create_text(h, h - 30, fill="#999999", text="No controller",
                          font=("TkDefaultFont", 10), tags="dyn")
            return
        x, y = h + raw_xy[0] * s, h - raw_xy[1] * s
        c.create_oval(x - 6, y - 6, x + 6, y + 6, outline="#ff5252", width=2, tags="dyn")
        c.create_text(x + 10, y - 9, fill="#ff5252", text="raw", anchor="w", tags="dyn")
        if corr_xy is not None:
            x, y = h + corr_xy[0] * s, h - corr_xy[1] * s
            c.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#4caf50", fill="#4caf50",
                          tags="dyn")
            c.create_text(x + 10, y + 9, fill="#4caf50", text="fixed", anchor="w", tags="dyn")

    def _on_close(self):
        self._config_from_vars(save=True)
        if self.virtual is not None:
            self.virtual.close()
        self._cleanup_hidhide()
        self.destroy()


def _beep(is_release):
    if winsound is None:
        return
    freq, dur = (880, 80) if is_release else (520, 55)
    threading.Thread(target=lambda: winsound.Beep(freq, dur), daemon=True).start()


class _FineTuneDialog(tk.Toplevel):
    """Guided stick capture followed by automatic pure-Python fine-tuning."""

    _MINI = 150

    def __init__(self, app, stick, base_path, out_path):
        super().__init__(app)
        self.app = app
        self.stick = stick
        self.ax_x, self.ax_y = _STICK_AXES[stick]
        self.base_path = base_path
        self.out_path = out_path
        self.pad_index = app.pad_index
        self.title(f"Fine-tune NN ({stick.title()} stick)")
        self.geometry("460x340")
        self.resizable(False, False)
        self.transient(app)
        self.grab_set()

        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._samples = []
        self._latest_xy = (0.0, 0.0)
        self._t0 = time.perf_counter()
        self._last_phase = -1
        self._stage = "capture"
        self._train_frac = 0.0
        self._train_msg = ""
        self._train_res = None
        self._prev_weights_txt = out_path.read_text() if out_path.exists() else None

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        self.lbl_prompt = ttk.Label(
            body, text=f"[{stick.upper()} STICK] {FINETUNE_PHASES[0][1]}",
            font=("TkDefaultFont", 11, "bold"), anchor="center", wraplength=420)
        self.lbl_prompt.pack(fill="x", pady=(0, 8))

        self.canvas = tk.Canvas(
            body, width=self._MINI, height=self._MINI, bg="#161616",
            highlightthickness=1, highlightbackground="#444444")
        self.canvas.pack(pady=(0, 10))
        h = self._MINI // 2
        self.canvas.create_rectangle(12, 12, self._MINI - 12, self._MINI - 12, outline="#444444")
        self.canvas.create_line(h, 12, h, self._MINI - 12, fill="#2e2e2e")
        self.canvas.create_line(12, h, self._MINI - 12, h, fill="#2e2e2e")

        self.progress = ttk.Progressbar(body, mode="determinate", maximum=100.0)
        self.progress.pack(fill="x", pady=(0, 6))

        self.lbl_info = ttk.Label(body, text="", font=("Consolas", 10), anchor="center")
        self.lbl_info.pack(fill="x", pady=(0, 10))

        self.btn_row = ttk.Frame(body)
        self.btn_row.pack(fill="x")
        self.btn_cancel = ttk.Button(self.btn_row, text="Cancel", command=self._on_cancel)
        self.btn_cancel.pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()
        self.after(30, self._tick)

    def _sample_loop(self):
        winmm = None
        try:
            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None
        try:
            reader = self.app.reader
            pad = self.pad_index
            ax_x, ax_y = self.ax_x, self.ax_y
            t0 = self._t0
            next_t = t0
            while not self._cancel.is_set():
                now = time.perf_counter()
                t_rel = now - t0
                if t_rel >= TOTAL_CAPTURE_SECS:
                    break
                st = reader.get_state(pad) if reader is not None else None
                if st is not None:
                    sx, sy = float(st[ax_x]), float(st[ax_y])
                    pidx, rlab, _ = phase_at_time(t_rel)
                    with self._lock:
                        self._samples.append((round(t_rel, 4), sx, sy, pidx, rlab))
                        self._latest_xy = (sx, sy)
                next_t += 0.008
                rem = next_t - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                else:
                    next_t = time.perf_counter()
        finally:
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def _start_training(self):
        self._stage = "train"
        self.lbl_prompt.config(
            text=f"Fine-tuning NN ({self.stick} stick)...", foreground="")
        self.progress.config(value=0.0)
        self.lbl_info.config(text="Preparing captured trace...")
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            base_w = json.loads(self.base_path.read_text())
            fit = self.app._stick_fit(self.stick)
            with self._lock:
                samples = list(self._samples)

            def _prog(frac, msg):
                with self._lock:
                    self._train_frac = frac
                    self._train_msg = msg

            res = finetune_from_capture(
                samples, base_w, fit, phases_meta=FINETUNE_PHASES,
                progress_cb=_prog, cancel_check=self._cancel.is_set)
        except Exception as e:
            res = {"ok": False, "reason": str(e)}
        with self._lock:
            self._train_res = res

    def _tick(self):
        if self._cancel.is_set():
            return
        if self._stage == "capture":
            t_rel = time.perf_counter() - self._t0
            if t_rel >= TOTAL_CAPTURE_SECS or not self._sampler.is_alive():
                self._start_training()
                self.after(40, self._tick)
                return
            pidx, _rlab, _ = phase_at_time(t_rel)
            _key, prompt, _dur, rest_after, target, _tr = FINETUNE_PHASES[pidx]
            if pidx != self._last_phase:
                self._last_phase = pidx
                is_rel = rest_after is not None
                self.lbl_prompt.config(
                    text=f"[{self.stick.upper()} STICK] {prompt}",
                    foreground=("#2e7d32" if is_rel else "#1565c0"))
                _beep(is_rel)
            self.progress.config(value=min(100.0, 100.0 * t_rel / TOTAL_CAPTURE_SECS))
            rem = max(0.0, TOTAL_CAPTURE_SECS - t_rel)
            self.lbl_info.config(
                text=f"Step {pidx + 1}/{len(FINETUNE_PHASES)}   {rem:4.1f} s left")
            with self._lock:
                sx, sy = self._latest_xy
            self._draw_mini(sx, sy, target)
            self.after(30, self._tick)
        elif self._stage == "train":
            with self._lock:
                frac = self._train_frac
                msg = self._train_msg
                res = self._train_res
            self.progress.config(value=min(100.0, 100.0 * frac))
            if msg:
                self.lbl_info.config(text=msg)
            if res is not None:
                self._finish(res)
                return
            self.after(50, self._tick)

    def _draw_mini(self, sx, sy, target):
        c = self.canvas
        c.delete("d")
        h = self._MINI // 2
        s = h - 14
        if target is not None:
            tx, ty = h + target[0] * s, h - target[1] * s
            c.create_oval(tx - 8, ty - 8, tx + 8, ty + 8,
                          outline="#4caf50", width=2, tags="d")
        x, y = h + sx * s, h - sy * s
        c.create_oval(x - 5, y - 5, x + 5, y + 5,
                      outline="#ff5252", fill="#ff5252", tags="d")

    def _finish(self, res):
        self._stage = "done"
        self.progress.config(value=100.0)
        self.btn_cancel.pack_forget()
        if res.get("ok"):
            self.out_path.write_text(json.dumps(res["weights"], indent=2))
            self.app._load_gate(self.stick)
            bm = res["base_metrics"]
            tm = res["tuned_metrics"]
            rst = f"{tm['med_reset_ms']:.0f} ms" if tm["med_reset_ms"] is not None else "n/a"
            self.lbl_prompt.config(
                text=f"Fine-tuning complete ({self.stick} stick)!", foreground="#2e7d32")
            self.lbl_info.config(
                text=f"Error: {bm['out_dz_err_pct']:.1f}% -> {tm['out_dz_err_pct']:.1f}%   "
                     f"Reset: {rst}   ({res['elapsed_s']:.1f} s)")
            ttk.Button(self.btn_row, text="Revert", command=self._on_revert).pack(side="left")
            ttk.Button(self.btn_row, text="Done", command=self._on_done).pack(side="right")
        else:
            self.lbl_prompt.config(text="Fine-tuning skipped", foreground="#c62828")
            self.lbl_info.config(text=res.get("reason", "Unknown error"))
            ttk.Button(self.btn_row, text="Close", command=self._on_done).pack(side="right")

    def _on_revert(self):
        try:
            if self._prev_weights_txt is not None:
                self.out_path.write_text(self._prev_weights_txt)
            elif self.out_path.exists():
                self.out_path.unlink()
        except Exception:
            pass
        self.app._end_finetune(self.stick, reload_gate=True)
        self.destroy()

    def _on_done(self):
        self.app._end_finetune(self.stick, reload_gate=False)
        self.destroy()

    def _on_cancel(self):
        self._cancel.set()
        self.app._end_finetune(self.stick, reload_gate=False)
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

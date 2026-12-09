import ctypes
import json
import math
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from correction import StickConfig, fit_circle
from nn_gate import NNGateCorrector
from xinput_reader import XboxReader

CONFIG_PATH = Path(__file__).with_name("config.json")
CIRCLE_LOG_PATH = Path(__file__).with_name("circle_log.json")
WEIGHTS_PATH = Path(__file__).with_name("nn_weights.json")
CIRCLE_CAPTURE_SECS = 12.0
POLL_MS = 16
CANVAS = 340
_ZERO_RAW = {"buttons": 0, "left_trigger": 0.0, "right_trigger": 0.0,
             "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
_ZERO_CORRECTED = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}


def load_config():
    try:
        cfg = StickConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    except Exception:
        cfg = StickConfig()
    cfg.mode = "circle_nn"
    return cfg


def save_config(cfg):
    try:
        cfg.mode = "circle_nn"
        CONFIG_PATH.write_text(json.dumps(cfg.to_dict(), indent=2))
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Xbox Stick Drift Fix")
        self.geometry("720x420")
        self.minsize(680, 400)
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
        self.circle_start = 0.0
        self.circle_samples = []
        self.nn_gate = NNGateCorrector.from_weights_file(
            WEIGHTS_PATH, center_x=self.cfg.circle_center_x,
            center_y=self.cfg.circle_center_y, radius_x=self.cfg.circle_radius_x,
            radius_y=self.cfg.circle_radius_y, deadzone=self.cfg.circle_deadzone)
        self._gate_fit = None if self.nn_gate is None else (
            self.cfg.circle_center_x, self.cfg.circle_center_y,
            max(0.05, self.cfg.circle_radius_x), max(0.05, self.cfg.circle_radius_y),
            self.cfg.circle_deadzone)
        self.pad_index = None
        self.physical_index = None
        self.virtual_index = None
        self._virtual_seen = False
        self.virtual = None
        self.running = False
        self.last_raw = None
        self.last_corrected = None
        self._t_raw = self._t_corr = self._t_vals = None
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(POLL_MS, self._poll)

    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill="both", expand=True)
        left = ttk.Frame(top)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, width=CANVAS, height=CANVAS, bg="#161616",
                                highlightthickness=1, highlightbackground="#444444")
        self.canvas.pack(pady=(0, 6))
        c = self.canvas
        h = CANVAS // 2
        s = h - 22
        c.create_rectangle(22, 22, CANVAS - 22, CANVAS - 22, outline="#555555")
        c.create_line(h, 22, h, CANVAS - 22, fill="#333333")
        c.create_line(22, h, CANVAS - 22, h, fill="#333333")
        self._plot_dz = self.cfg.circle_deadzone
        self._dz_oval = c.create_oval(h - self._plot_dz * s, h - self._plot_dz * s,
                                      h + self._plot_dz * s, h + self._plot_dz * s,
                                      outline="#777777", fill="#242424")
        self.lbl_raw = ttk.Label(left, text="Raw:     LX +0.000   LY +0.000", font=("Consolas", 11))
        self.lbl_raw.pack(anchor="w")
        self.lbl_corr = ttk.Label(left, text="Fixed:   LX +0.000   LY +0.000", font=("Consolas", 11))
        self.lbl_corr.pack(anchor="w")
        right = ttk.Frame(top, width=340)
        right.pack(side="right", fill="y", padx=(12, 0))
        self.v_circle_dz = tk.DoubleVar(value=self.cfg.circle_deadzone)
        ttk.Label(right, text="Circle radial deadzone").pack(anchor="w")
        ttk.Scale(right, from_=0.0, to=0.30, variable=self.v_circle_dz,
                  command=lambda _v: self._on_slider_changed()).pack(fill="x", pady=(4, 0))
        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 10))
        self.lbl_values.pack(anchor="w", pady=(10, 0))
        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(14, 0))
        self.btn_circle = ttk.Button(btns, text="Calibrate circle (rotate stick 12 s)",
                                     command=self._start_circle_capture)
        self.btn_circle.pack(fill="x", pady=(0, 6))
        self.btn_start = ttk.Button(btns, text="Start correction (virtual pad)",
                                    command=self._toggle_running)
        self.btn_start.pack(fill="x", pady=(0, 6))
        ttk.Button(btns, text="Reset to defaults", command=self._reset_defaults).pack(fill="x")

    def _config_from_vars(self, save=True):
        if hasattr(self, "v_circle_dz"):
            cfg = self.cfg
            cfg.circle_deadzone = round(self.v_circle_dz.get(), 3)
            if self.nn_gate is not None:
                fit = (cfg.circle_center_x, cfg.circle_center_y,
                       max(0.05, cfg.circle_radius_x), max(0.05, cfg.circle_radius_y),
                       cfg.circle_deadzone)
                if fit != self._gate_fit:
                    self._gate_fit = fit
                    g = self.nn_gate
                    g.center_x, g.center_y, g.radius_x, g.radius_y, g.deadzone = fit
        if save:
            save_config(self.cfg)

    def _on_slider_changed(self):
        self._config_from_vars(save=False)

    def _reset_defaults(self):
        self.v_circle_dz.set(0.10)
        self.cfg.circle_center_x = 0.0
        self.cfg.circle_center_y = 0.0
        self.cfg.circle_radius_x = 1.0
        self.cfg.circle_radius_y = 1.0
        self._config_from_vars(save=True)

    def _start_circle_capture(self):
        if self.pad_index is None:
            messagebox.showwarning(
                "No controller",
                "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        self.circle_samples = []
        self.circle_start = time.monotonic()
        self.circle_capturing = True
        self.btn_circle.config(state="disabled",
                               text=f"Calibrating circle ({CIRCLE_CAPTURE_SECS:.0f} s)...")

    def _finish_circle_capture(self):
        self.circle_capturing = False
        self.btn_circle.config(state="normal", text="Calibrate circle (rotate stick 12 s)")
        if len(self.circle_samples) < 200:
            return
        fit = fit_circle(self.circle_samples)
        cfg = self.cfg
        cfg.circle_center_x, cfg.circle_center_y = fit.center_x, fit.center_y
        cfg.circle_radius_x, cfg.circle_radius_y = fit.radius_x, fit.radius_y
        self._config_from_vars(save=True)
        xs, ys = zip(*self.circle_samples)
        try:
            CIRCLE_LOG_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fit": fit.to_dict(),
                "x_range": [round(min(xs), 3), round(max(xs), 3)],
                "y_range": [round(min(ys), 3), round(max(ys), 3)],
            }, indent=2))
        except Exception:
            pass

    def _radial_fallback(self, lx, ly):
        cfg = self.cfg
        nx = (max(-1.0, min(1.0, float(lx))) - cfg.circle_center_x) / max(0.05, cfg.circle_radius_x)
        ny = (max(-1.0, min(1.0, float(ly))) - cfg.circle_center_y) / max(0.05, cfg.circle_radius_y)
        r = math.hypot(nx, ny)
        dz = cfg.circle_deadzone
        if r <= dz or r < 1e-9:
            return (0.0, 0.0)
        f = min(1.0, (r - dz) / max(1e-6, 1.0 - dz)) / r
        return (nx * f, ny * f)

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
        try:
            self.virtual = VirtualPad()
        except VirtualPadError as e:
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

    def _labels(self, raw_t, corr_t, vals_t):
        if raw_t != self._t_raw:
            self._t_raw = raw_t
            self.lbl_raw.config(text=raw_t)
        if corr_t != self._t_corr:
            self._t_corr = corr_t
            self.lbl_corr.config(text=corr_t)
        if vals_t != self._t_vals:
            self._t_vals = vals_t
            self.lbl_values.config(text=vals_t)

    def _poll(self):
        self._config_from_vars(save=False)
        idx, raw = self._get_physical_state()
        self.pad_index = idx
        if raw is None:
            if self.running and self.virtual is not None:
                self.virtual.update(_ZERO_RAW, _ZERO_CORRECTED)
            self._labels(
                "Raw:     LX   ---    LY   ---",
                "Fixed:   LX   ---    LY   ---",
                f"circle dz {self.cfg.circle_deadzone:.3f}\n"
                f"physical pad: XInput {self.physical_index}   "
                f"virtual pad: "
                f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}")
            self._draw_plot(None, None)
        else:
            now = time.monotonic()
            gate = self.nn_gate
            if gate is not None:
                clx, cly = gate.correct(raw["lx"], raw["ly"], now=now)
            else:
                clx, cly = self._radial_fallback(raw["lx"], raw["ly"])
            corrected = {"lx": clx, "ly": cly,
                         "rx": self.cfg.right_x.correct(raw["rx"]),
                         "ry": self.cfg.right_y.correct(raw["ry"])}
            self.last_raw, self.last_corrected = raw, corrected
            self._draw_plot(raw, corrected)
            nn_info = f"NN v{gate.version}  p_rest={gate.last_p_rest:.2f}" if gate is not None \
                else "NN weights missing - radial fallback"
            cfg = self.cfg
            self._labels(
                f"Raw:     LX {raw['lx']:+.3f}   LY {raw['ly']:+.3f}",
                f"Fixed:   LX {corrected['lx']:+.3f}   LY {corrected['ly']:+.3f}",
                f"circle dz {cfg.circle_deadzone:.3f}   {nn_info}\n"
                f"fit centre ({cfg.circle_center_x:+.3f},{cfg.circle_center_y:+.3f})  "
                f"radii ({cfg.circle_radius_x:.3f},{cfg.circle_radius_y:.3f})\n"
                f"physical pad: XInput {self.physical_index}   "
                f"virtual pad: "
                f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}")
            if self.running and self.virtual is not None:
                self.virtual.update(raw, corrected)
            if self.circle_capturing:
                remaining = CIRCLE_CAPTURE_SECS - (now - self.circle_start)
                if remaining > 0:
                    self.circle_samples.append((raw["lx"], raw["ly"]))
                    self.btn_circle.config(text=f"Calibrating circle ({remaining:.1f} s)...")
                else:
                    self._finish_circle_capture()
        self.after(POLL_MS, self._poll)

    def _draw_plot(self, raw, corrected):
        c = self.canvas
        h = CANVAS // 2
        s = h - 22
        dz = self.cfg.circle_deadzone
        if dz != self._plot_dz:
            self._plot_dz = dz
            c.coords(self._dz_oval, h - dz * s, h - dz * s, h + dz * s, h + dz * s)
        c.delete("dyn")
        if raw is None:
            c.create_text(h, h - 40, fill="#999999", text="No controller detected",
                          font=("TkDefaultFont", 11), tags="dyn")
            return
        x, y = h + raw["lx"] * s, h - raw["ly"] * s
        c.create_oval(x - 7, y - 7, x + 7, y + 7, outline="#ff5252", width=2, tags="dyn")
        c.create_text(x + 12, y - 10, fill="#ff5252", text="raw", anchor="w", tags="dyn")
        if corrected is not None:
            x, y = h + corrected["lx"] * s, h - corrected["ly"] * s
            c.create_oval(x - 6, y - 6, x + 6, y + 6, outline="#4caf50", fill="#4caf50",
                          tags="dyn")
            c.create_text(x + 12, y + 10, fill="#4caf50", text="fixed", anchor="w", tags="dyn")

    def _on_close(self):
        self._config_from_vars(save=True)
        if self.virtual is not None:
            self.virtual.close()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

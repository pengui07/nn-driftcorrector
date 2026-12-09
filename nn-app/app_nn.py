"""Xbox Stick Drift Fix -- Circle + NN Gate GUI.

Reads the physical Xbox pad (XInput), corrects the damaged left stick using
an ellipse fit + pure-Python temporal NN rest gate (`nn_gate.py` +
`nn_weights.json`), and forwards everything to a virtual Xbox 360 pad
(ViGEmBus via vgamepad) so PC games see the corrected values.

Run:  ..\\.venv\\Scripts\\python.exe app_nn.py   (or double-click run_nn.bat)
"""

import ctypes
import json
import math
import sys as _sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in _sys.path:
    _sys.path.insert(0, _APP_DIR)

from correction import StickConfig, clamp, fit_circle  # noqa: E402
from nn_gate import NNGateCorrector  # noqa: E402
from xinput_reader import XboxReader  # noqa: E402

CONFIG_PATH = Path(__file__).with_name("config.json")
CIRCLE_LOG_PATH = Path(__file__).with_name("circle_log.json")
WEIGHTS_PATH = Path(__file__).with_name("nn_weights.json")
CIRCLE_CAPTURE_SECS = 12.0
POLL_MS = 16           # ~60 Hz
CANVAS = 340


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
        self.geometry("760x480")
        self.minsize(720, 450)

        # Single-instance guard: a second GUI would create a second
        # virtual pad, and each instance could mistake the other's
        # virtual pad for the physical controller.
        _k32 = ctypes.windll.kernel32
        _k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool,
                                      ctypes.c_wchar_p]
        _k32.CreateMutexW.restype = ctypes.c_void_p
        _k32.GetLastError.argtypes = []
        _k32.GetLastError.restype = ctypes.c_ulong
        self._mutex = _k32.CreateMutexW(None, False,
                                        "Local\\XboxStickDriftFixNN")
        if _k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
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
            WEIGHTS_PATH,
            center_x=self.cfg.circle_center_x,
            center_y=self.cfg.circle_center_y,
            radius_x=self.cfg.circle_radius_x,
            radius_y=self.cfg.circle_radius_y,
            deadzone=self.cfg.circle_deadzone)

        self.pad_index = None
        self.physical_index = None  # locked XInput slot of the real pad
        self.virtual_index = None   # XInput slot of our virtual pad
        self._virtual_seen = False  # virtual slot observed present at least once
        self.virtual = None
        self.running = False
        self.last_raw = None
        self.last_corrected = None

        self._build_ui()
        if self.nn_gate is None:
            self._set_status(
                "nn_weights.json is missing/unreadable - using radial "
                "deadzone only (no NN rest gate).")
        else:
            self._set_status(
                f"NN gate v{self.nn_gate.version} loaded. Connect controller "
                "and click Start correction.")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(POLL_MS, self._poll)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill="both", expand=True)

        # --- left: stick plot + numeric readouts ---
        left = ttk.Frame(top)
        left.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(left, width=CANVAS, height=CANVAS,
                                bg="#161616", highlightthickness=1,
                                highlightbackground="#444444")
        self.canvas.pack(pady=(0, 6))

        self.lbl_raw = ttk.Label(left, text="Raw:     LX +0.000   LY +0.000",
                                 font=("Consolas", 11))
        self.lbl_raw.pack(anchor="w")
        self.lbl_corr = ttk.Label(left, text="Fixed:   LX +0.000   LY +0.000",
                                  font=("Consolas", 11))
        self.lbl_corr.pack(anchor="w")

        self.lbl_legend = ttk.Label(
            left, text="Red hollow = raw physical stick   Green = corrected output\n"
                       "Grey circle = radial deadzone (output forced to 0 inside it)")
        self.lbl_legend.pack(anchor="w", pady=(6, 0))

        # --- right: controls ---
        right = ttk.Frame(top, width=360)
        right.pack(side="right", fill="y", padx=(12, 0))

        self.lbl_status = ttk.Label(right, text="Status: starting...", wraplength=340)
        self.lbl_status.pack(anchor="w", pady=(0, 10))

        self.v_circle_dz = tk.DoubleVar(value=self.cfg.circle_deadzone)

        ttk.Label(right, text="CIRCLE + NN GATE",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Label(right, text="Circle radial deadzone").pack(anchor="w", pady=(6, 0))
        ttk.Scale(
            right, from_=0.0, to=0.30, variable=self.v_circle_dz,
            command=lambda _v: self._on_slider_changed(),
        ).pack(fill="x")

        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 10))
        self.lbl_values.pack(anchor="w", pady=(10, 0))

        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(14, 0))
        self.btn_circle = ttk.Button(
            btns, text="Calibrate circle (rotate stick 12 s)",
            command=self._start_circle_capture)
        self.btn_circle.pack(fill="x", pady=(0, 6))
        self.btn_start = ttk.Button(btns, text="Start correction (virtual pad)",
                                    command=self._toggle_running)
        self.btn_start.pack(fill="x", pady=(0, 6))
        ttk.Button(btns, text="Reset to defaults",
                   command=self._reset_defaults).pack(fill="x")

        help_text = (
            "Circle calibration: click Calibrate circle, then rotate the left "
            "stick in smooth full circles against the edge for 12 seconds "
            "(clockwise twice, counter-clockwise twice). The NN gate zeroes "
            "resting drift automatically while keeping holds and aims active.\n\n"
            "Pad order: games usually read only the FIRST pad they enumerate "
            "at launch (player 1). If a game still drifts: quit the game, "
            "Stop correction, unplug the controller, click Start (virtual pad "
            "becomes first), plug the controller back in, then relaunch. "
            "In Steam, also set 'Disable Steam Input' for the game. Right "
            "stick, triggers, and all buttons are forwarded unchanged."
        )
        ttk.Label(right, text=help_text, wraplength=340,
                  foreground="#555555").pack(anchor="w", pady=(12, 0))

    # ------------------------------------------------------------ config
    def _config_from_vars(self, save=True):
        if hasattr(self, "v_circle_dz"):
            self.cfg.circle_deadzone = round(self.v_circle_dz.get(), 3)
            if self.nn_gate is not None:
                self.nn_gate.center_x = self.cfg.circle_center_x
                self.nn_gate.center_y = self.cfg.circle_center_y
                self.nn_gate.radius_x = max(0.05, self.cfg.circle_radius_x)
                self.nn_gate.radius_y = max(0.05, self.cfg.circle_radius_y)
                self.nn_gate.deadzone = self.cfg.circle_deadzone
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
        self._set_status(
            "Reset circle fit and deadzone to defaults. "
            "Run Calibrate circle if your stick ellipse is offset.")

    def _set_status(self, text):
        self.lbl_status.config(text=f"Status: {text}")

    # ------------------------------------------------------- circle cal.
    def _start_circle_capture(self):
        if self.pad_index is None:
            messagebox.showwarning(
                "No controller",
                "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        self.circle_samples = []
        self.circle_start = time.monotonic()
        self.circle_capturing = True
        self.btn_circle.config(state="disabled")
        self._set_status(
            f"Circle calibration: rotate the LEFT stick in smooth full "
            f"circles against the edge (clockwise x2, counter-clockwise "
            f"x2), keep it moving ({CIRCLE_CAPTURE_SECS:.0f} s)...")

    def _finish_circle_capture(self):
        self.circle_capturing = False
        self.btn_circle.config(state="normal")
        if len(self.circle_samples) < 200:
            self._set_status("Circle capture got too few samples - try "
                             "again, keeping the stick moving the whole time.")
            return
        fit = fit_circle(self.circle_samples)
        self.cfg.circle_center_x = fit.center_x
        self.cfg.circle_center_y = fit.center_y
        self.cfg.circle_radius_x = fit.radius_x
        self.cfg.circle_radius_y = fit.radius_y
        self._config_from_vars(save=True)
        xs = [p[0] for p in self.circle_samples]
        ys = [p[1] for p in self.circle_samples]
        try:
            CIRCLE_LOG_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fit": fit.to_dict(),
                "x_range": [round(min(xs), 3), round(max(xs), 3)],
                "y_range": [round(min(ys), 3), round(max(ys), 3)],
            }, indent=2))
        except Exception:
            pass
        self._set_status(
            f"Circle fitted from {fit.count} samples: centre "
            f"({fit.center_x:+.3f}, {fit.center_y:+.3f}), radii "
            f"({fit.radius_x:.3f}, {fit.radius_y:.3f}). "
            f"Rotate the stick to verify, then press Start.")

    def _radial_fallback(self, lx, ly):
        """Plain radial deadzone mapping if nn_weights.json is unavailable."""
        nx = (clamp(float(lx)) - self.cfg.circle_center_x) / max(0.05, self.cfg.circle_radius_x)
        ny = (clamp(float(ly)) - self.cfg.circle_center_y) / max(0.05, self.cfg.circle_radius_y)
        r = math.hypot(nx, ny)
        dz = self.cfg.circle_deadzone
        if r <= dz or r < 1e-9:
            return (0.0, 0.0)
        scaled = min(1.0, (r - dz) / max(1e-6, 1.0 - dz))
        f = scaled / r
        return (nx * f, ny * f)

    # ------------------------------------------------------------ running
    def _toggle_running(self):
        if self.running:
            self._stop()
            return
        try:
            from virtual_pad import VirtualPad, VirtualPadError
        except ImportError as e:  # pragma: no cover
            messagebox.showerror("Missing package", str(e))
            return
        before = set()
        if self.reader is not None:
            before = {i for i in range(4)
                      if self.reader.get_state(i) is not None}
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
        if self.physical_index is not None and \
                self.physical_index == self.virtual_index:
            self.physical_index = None
        self.btn_start.config(text="Stop correction")
        self._set_status(
            f"Correction ON - virtual pad is XInput {self.virtual_index}, "
            f"physical pad is XInput {self.physical_index}. "
            "If a game still reads the physical pad, restart the game now "
            "(games enumerate pads at launch, first pad = player 1).")

    def _detect_virtual_index(self, before):
        """Find the XInput slot our virtual pad appeared in."""
        if self.reader is None:
            return None
        for _ in range(40):
            present = {i for i in range(4)
                       if self.reader.get_state(i) is not None}
            new = present - before
            if new:
                self._virtual_seen = True
                return sorted(new)[0]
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
        self._set_status("Correction OFF.")

    def _get_physical_state(self):
        """Return (index, state) for the *physical* pad, never our virtual."""
        if self.reader is None:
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
        if self.physical_index is not None \
                and self.physical_index not in present:
            self.physical_index = None

        for i in sorted(present):
            if i == self.virtual_index:
                continue
            self.physical_index = i
            return i, present[i]
        return None, None

    # -------------------------------------------------------------- poll
    def _poll(self):
        self._config_from_vars(save=False)

        idx, raw = self._get_physical_state()
        self.pad_index = idx

        if raw is None:
            if self.running and self.virtual is not None:
                self.virtual.update(
                    {"buttons": 0, "left_trigger": 0.0,
                     "right_trigger": 0.0, "lx": 0.0, "ly": 0.0,
                     "rx": 0.0, "ry": 0.0},
                    {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0})
            if self._reader_error:
                self._set_status(f"XInput unavailable: {self._reader_error}")
            elif self.running:
                self._set_status(
                    f"Virtual pad (XInput {self.virtual_index}) is active and "
                    "waiting - plug the physical controller in now (it will "
                    "be locked as the physical pad, virtual stays first).")
            else:
                self._set_status("No Xbox controller found - connect it via USB "
                                 "or wireless receiver, then it appears here automatically.")
            self.lbl_raw.config(text="Raw:     LX   ---    LY   ---")
            self.lbl_corr.config(text="Fixed:   LX   ---    LY   ---")
            self.lbl_values.config(
                text=f"circle dz {self.cfg.circle_deadzone:.3f}\n"
                     f"physical pad: XInput {self.physical_index}   "
                     f"virtual pad: "
                     f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}")
            self.canvas.delete("all")
            self._draw_plot(None, None)
        else:
            if self.nn_gate is not None:
                clx, cly = self.nn_gate.correct(
                    raw["lx"], raw["ly"], now=time.monotonic())
            else:
                clx, cly = self._radial_fallback(raw["lx"], raw["ly"])
            corrected = {
                "lx": clx,
                "ly": cly,
                "rx": self.cfg.right_x.correct(raw["rx"]),
                "ry": self.cfg.right_y.correct(raw["ry"]),
            }
            self.last_raw, self.last_corrected = raw, corrected
            self._draw_plot(raw, corrected)
            self.lbl_raw.config(text=f"Raw:     LX {raw['lx']:+.3f}   LY {raw['ly']:+.3f}")
            self.lbl_corr.config(text=f"Fixed:   LX {corrected['lx']:+.3f}   LY {corrected['ly']:+.3f}")
            nn_info = (
                f"NN v{self.nn_gate.version}  p_rest={self.nn_gate.last_p_rest:.2f}"
                if self.nn_gate is not None
                else "NN weights missing - radial fallback"
            )
            values_text = (
                f"circle dz {self.cfg.circle_deadzone:.3f}   {nn_info}\n"
                f"fit centre ({self.cfg.circle_center_x:+.3f},{self.cfg.circle_center_y:+.3f})  "
                f"radii ({self.cfg.circle_radius_x:.3f},{self.cfg.circle_radius_y:.3f})\n"
                f"physical pad: XInput {self.physical_index}   "
                f"virtual pad: "
                f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}"
            )
            self.lbl_values.config(text=values_text)
            if self.running and self.virtual is not None:
                self.virtual.update(raw, corrected)
            if self.circle_capturing:
                remaining = CIRCLE_CAPTURE_SECS - (
                    time.monotonic() - self.circle_start)
                if remaining > 0:
                    self.circle_samples.append((raw["lx"], raw["ly"]))
                    self._set_status(
                        f"Circle calibration: keep rotating in smooth "
                        f"full circles, both directions ({remaining:.1f} s)...")
                else:
                    self._finish_circle_capture()

        self.after(POLL_MS, self._poll)

    def _draw_plot(self, raw, corrected):
        c = self.canvas
        c.delete("all")
        half = CANVAS // 2
        pad = 22
        scale = half - pad

        def px(x, y):
            return half + x * scale, half - y * scale  # screen Y is flipped

        c.create_rectangle(pad, pad, CANVAS - pad, CANVAS - pad, outline="#555555")
        c.create_line(half, pad, half, CANVAS - pad, fill="#333333")
        c.create_line(pad, half, CANVAS - pad, half, fill="#333333")

        dz = self.cfg.circle_deadzone
        c.create_oval(half - dz * scale, half - dz * scale,
                      half + dz * scale, half + dz * scale,
                      outline="#777777", fill="#242424")

        if raw is None:
            c.create_text(half, half - 40, fill="#999999",
                          text="No controller detected", font=("TkDefaultFont", 11))
            return

        x, y = px(raw["lx"], raw["ly"])
        r = 7
        c.create_oval(x - r, y - r, x + r, y + r, outline="#ff5252", width=2)
        c.create_text(x + 12, y - 10, fill="#ff5252", text="raw", anchor="w")

        if corrected is not None:
            x, y = px(corrected["lx"], corrected["ly"])
            r = 6
            c.create_oval(x - r, y - r, x + r, y + r, fill="#4caf50", outline="#2e7d32")
            c.create_text(x + 12, y + 10, fill="#4caf50", text="fixed", anchor="w")

    def _on_close(self):
        self._config_from_vars(save=True)
        if self.virtual is not None:
            self.virtual.close()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

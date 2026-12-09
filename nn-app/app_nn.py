"""Xbox Stick Drift Fix -- GUI.

Reads the physical Xbox pad (XInput), re-centres / deadzones the damaged
left-stick Y pot per-axis, and forwards everything to a virtual Xbox pad
(ViGEmBus via vgamepad) so all PC games see the corrected values.

Run:  py -3.12 app.py        (after: pip install -r requirements.txt
                               and installing the ViGEmBus driver)
"""

import ctypes
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

# This copy lives in nn-app/ but imports the shared modules
# (correction, xinput_reader, virtual_pad) from the parent project.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from correction import (
    AdaptiveAxisCorrection,
    CircleCorrector,
    StickConfig,
    deadzone_from_jitter,
    fit_circle,
    jitter_stats,
    suggest_from_returns,
)
from nn_gate import NNGateCorrector
from xinput_reader import XboxReader

CONFIG_PATH = Path(__file__).with_name("config.json")
CAL_LOG_PATH = Path(__file__).with_name("calibration_log.json")
CIRCLE_LOG_PATH = Path(__file__).with_name("circle_log.json")
CIRCLE_CAPTURE_SECS = 12.0
POLL_MS = 16           # ~60 Hz
CANVAS = 340

# Calibration wizard: one step per direction. For the first
# CAL_IGNORE_SECS the user performs the push-and-release; the rest of
# the step samples the hands-off return point.
CAL_STEP_SECS = 5.0
CAL_IGNORE_SECS = 2.0
CAL_STEPS = [
    ("ly", "Push the left stick FULLY UP, then RELEASE it"),
    ("ly", "Push the left stick FULLY DOWN, then RELEASE it"),
    ("lx", "Push the left stick FULLY LEFT, then RELEASE it"),
    ("lx", "Push the left stick FULLY RIGHT, then RELEASE it"),
]


def load_config():
    try:
        return StickConfig.from_dict(json.loads(CONFIG_PATH.read_text()))
    except Exception:
        return StickConfig()


def save_config(cfg):
    try:
        CONFIG_PATH.write_text(json.dumps(cfg.to_dict(), indent=2))
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Xbox Stick Drift Fix - NN gate copy (experimental)")
        self.geometry("800x600")
        self.minsize(760, 560)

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
        self.adaptive = {
            "lx": AdaptiveAxisCorrection(
                center=self.cfg.left_x.center,
                deadzone=self.cfg.left_x.deadzone,
                settle_secs=self.cfg.adaptive_settle_secs,
                exponent=self.cfg.left_x.exponent),
            "ly": AdaptiveAxisCorrection(
                center=self.cfg.left_y.center,
                deadzone=self.cfg.left_y.deadzone,
                settle_secs=self.cfg.adaptive_settle_secs,
                exponent=self.cfg.left_y.exponent),
        }

        try:
            self.reader = XboxReader()
        except Exception as e:
            self.reader = None
            self._reader_error = str(e)
        else:
            self._reader_error = None

        self.circle_corrector = CircleCorrector(
            center_x=self.cfg.circle_center_x,
            center_y=self.cfg.circle_center_y,
            radius_x=self.cfg.circle_radius_x,
            radius_y=self.cfg.circle_radius_y,
            deadzone=self.cfg.circle_deadzone,
            settle_secs=self.cfg.adaptive_settle_secs)
        self.circle_capturing = False
        self.circle_start = 0.0
        self.circle_samples = []
        # NN temporal gate (optional copy-only feature). None -> the
        # circle_nn mode falls back to the analytic CircleCorrector.
        self.nn_gate = NNGateCorrector.from_weights_file(
            Path(__file__).with_name("nn_weights.json"),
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
        self.calibrating = False
        self.cal_step = 0
        self.cal_step_start = 0.0
        self.cal_samples = []
        self.cal_returns = {"lx": [], "ly": []}
        self.cal_return_details = []
        self.last_raw = None
        self.last_corrected = None

        self._build_ui()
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
                       "Grey shape = corrected deadzone (output forced to 0 inside it)")
        self.lbl_legend.pack(anchor="w", pady=(6, 0))

        # --- right: controls ---
        right = ttk.Frame(top, width=380)
        right.pack(side="right", fill="y", padx=(12, 0))

        self.lbl_status = ttk.Label(right, text="Status: starting...", wraplength=360)
        self.lbl_status.pack(anchor="w", pady=(0, 10))

        # Slider variables, initialised from saved config.
        self.v_ly_center = tk.DoubleVar(value=self.cfg.left_y.center)
        self.v_ly_dz = tk.DoubleVar(value=self.cfg.left_y.deadzone)
        self.v_lx_center = tk.DoubleVar(value=self.cfg.left_x.center)
        self.v_lx_dz = tk.DoubleVar(value=self.cfg.left_x.deadzone)
        self.v_curve = tk.DoubleVar(value=self.cfg.left_y.exponent)
        self.v_adaptive = tk.BooleanVar(value=self.cfg.adaptive_enabled)
        self.v_adaptive_settle = tk.DoubleVar(
            value=self.cfg.adaptive_settle_secs)
        self.v_mode = tk.StringVar(
            value=self.cfg.mode
            if self.cfg.mode in ("adaptive", "circle", "circle_nn")
            else "adaptive")
        self.v_circle_dz = tk.DoubleVar(value=self.cfg.circle_deadzone)

        def slider(parent, label, var, lo, hi, fmt):
            ttk.Label(parent, text=label).pack(anchor="w", pady=(8, 0))
            s = ttk.Scale(parent, from_=lo, to=hi, variable=var,
                          command=lambda _v: self._on_slider_changed())
            s.pack(fill="x")
            # Finer control: mouse-wheel / keyboard on the slider works via
            # the Scale widget; values are read live every poll anyway.
            return s

        ttk.Label(right, text="LEFT STICK MODE",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Radiobutton(
            right, text="Per-axis adaptive (current model)",
            variable=self.v_mode, value="adaptive",
            command=self._on_mode_changed).pack(anchor="w")
        ttk.Radiobutton(
            right, text="Circle calibration (radial, smooth circles)",
            variable=self.v_mode, value="circle",
            command=self._on_mode_changed).pack(anchor="w")
        ttk.Radiobutton(
            right, text="Circle + NN gate (experimental copy)",
            variable=self.v_mode, value="circle_nn",
            command=self._on_mode_changed).pack(anchor="w", pady=(0, 4))
        slider(right, "Circle radial deadzone (circle mode)",
               self.v_circle_dz, 0.0, 0.30, "%.2f")

        ttk.Label(right, text="LEFT STICK - Y AXIS (damaged pot)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 0))
        slider(right, "Y centre offset  (measured rest point, + = drifts up)",
               self.v_ly_center, -0.80, 0.80, "%.2f")
        slider(right, "Y deadzone  (output = 0 within this much of centre)",
               self.v_ly_dz, 0.0, 0.50, "%.2f")

        ttk.Label(right, text="LEFT STICK - X AXIS (usually healthy)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(12, 0))
        slider(right, "X centre offset", self.v_lx_center, -0.60, 0.60, "%.2f")
        slider(right, "X deadzone", self.v_lx_dz, 0.0, 0.40, "%.2f")

        ttk.Label(right, text="RESPONSE",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(12, 0))
        slider(right, "Curve exponent (1.0 = linear, >1 softer near centre)",
               self.v_curve, 0.7, 1.5, "%.2f")

        ttk.Label(right, text="ADAPTIVE CENTRE (jitter-based)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(12, 0))
        ttk.Checkbutton(
            right,
            text="Learn rest point on release (snap-back, then still)",
            variable=self.v_adaptive,
            command=self._on_adaptive_toggled).pack(anchor="w", pady=(4, 0))
        slider(right, "Settle time (seconds still before re-centring)",
               self.v_adaptive_settle, 0.3, 2.0, "%.2f")
        ttk.Label(right, text="With this ON, calibration sizes the deadzone "
                  "from measured jitter (tiny if the pot is stable, even "
                  "if stuck far from centre) instead of from the spread "
                  "of return points. Letting go snaps the stick back "
                  "fast, then it sits dead still - that release signature "
                  "re-centres it within ~0.15 s. The settle time is only "
                  "a fallback (e.g. values simply stop changing); a "
                  "deliberately held, perfectly still partial deflection "
                  "longer than the settle time is learned as centre.",
                  wraplength=360, foreground="#555555").pack(anchor="w", pady=(4, 0))

        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 10))
        self.lbl_values.pack(anchor="w", pady=(4, 0))

        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(14, 0))
        self.btn_calibrate = ttk.Button(btns, text="Calibrate (4-direction wizard, ~20 s)",
                                        command=self._start_calibration)
        self.btn_calibrate.pack(fill="x", pady=(0, 6))
        self.btn_circle = ttk.Button(
            btns, text="Calibrate circle (rotate stick 12 s)",
            command=self._start_circle_capture)
        self.btn_circle.pack(fill="x", pady=(0, 6))
        self.btn_start = ttk.Button(btns, text="Start correction (virtual pad)",
                                    command=self._toggle_running)
        self.btn_start.pack(fill="x", pady=(0, 6))
        ttk.Button(btns, text="Reset to defaults", command=self._reset_defaults).pack(fill="x")

        help_text = (
            "How to calibrate: click Calibrate, then follow the 4 prompts. "
            "Each step: push the stick fully in the named direction, let it "
            "snap back, then keep hands off while it samples. A damaged pot "
            "often returns to a different point after up vs down (hysteresis) "
            "- the wizard measures every return point and sets the centre "
            "between them, with a deadzone covering the spread.\n\n"
            "Adaptive centre ON (recommended for a pot that stays where "
            "pushed): the wizard instead sizes the deadzone from measured "
            "jitter while stationary, and the centre is re-learned when "
            "you let go - the snap-back movement followed by dead "
            "stillness is the release signature - so a return point "
            "that changes with direction no longer needs a huge deadzone.\n\n"
            "Circle mode: click Calibrate circle, then rotate the left "
            "stick in smooth full circles against the edge for 12 seconds "
            "(clockwise twice, counter-clockwise twice). The trace is "
            "fitted with an ellipse and correction becomes radial, so "
            "circular motion stays circular instead of being squared or "
            "egg-warped by per-axis centres. Releasing the stick snaps "
            "the output to zero only when it snaps back toward centre "
            "and settles - holding a direction steady (run/sprint/aim) "
            "never resets. To reset, flick toward centre and let go.\n\n"
            "Then click Start and leave this window open while gaming. "
            "IMPORTANT - pad order: games usually read only the FIRST pad "
            "they enumerate at launch (player 1). If a game still drifts, "
            "it launched before the virtual pad existed or the physical pad "
            "is still player 1. Fix: quit the game, Stop correction, unplug "
            "the controller, click Start (virtual pad becomes first), plug "
            "the controller back in (this app locks onto it as the physical "
            "pad and ignores its own virtual pad), then relaunch the game. "
            "If launched via Steam, also set the game to 'Disable Steam Input' "
            "(Steam library > game > Properties > Controller).\n\n"
            "Right stick, triggers and all buttons are forwarded unchanged "
            "(small standard deadzone only).\n\n"
            "If a game still drifts, it is reading the physical pad instead "
            "of the virtual one -- hide the physical pad with ViGEm's "
            "HidHide, or set the virtual pad as player 1 in that game."
        )
        ttk.Label(right, text=help_text, wraplength=360,
                  foreground="#555555").pack(anchor="w", pady=(12, 0))

    # ------------------------------------------------------------ config
    def _config_from_vars(self, save=True):
        self.cfg.left_y.center = round(self.v_ly_center.get(), 3)
        self.cfg.left_y.deadzone = round(self.v_ly_dz.get(), 3)
        self.cfg.left_x.center = round(self.v_lx_center.get(), 3)
        self.cfg.left_x.deadzone = round(self.v_lx_dz.get(), 3)
        self.cfg.left_y.exponent = round(self.v_curve.get(), 2)
        self.cfg.left_x.exponent = round(self.v_curve.get(), 2)
        if hasattr(self, "v_adaptive"):
            self.cfg.adaptive_enabled = bool(self.v_adaptive.get())
            self.cfg.adaptive_settle_secs = round(
                self.v_adaptive_settle.get(), 2)
            for key, ax in (("lx", self.cfg.left_x), ("ly", self.cfg.left_y)):
                w = self.adaptive[key]
                w.base.deadzone = ax.deadzone
                w.base.exponent = ax.exponent
                w.settle_secs = self.cfg.adaptive_settle_secs
        if hasattr(self, "v_mode"):
            self.cfg.mode = self.v_mode.get()
            self.cfg.circle_deadzone = round(self.v_circle_dz.get(), 3)
            cc = self.circle_corrector
            cc.center_x = self.cfg.circle_center_x
            cc.center_y = self.cfg.circle_center_y
            cc.radius_x = max(0.05, self.cfg.circle_radius_x)
            cc.radius_y = max(0.05, self.cfg.circle_radius_y)
            cc.deadzone = self.cfg.circle_deadzone
            cc.settle_secs = self.cfg.adaptive_settle_secs
            if self.nn_gate is not None:
                self.nn_gate.center_x = self.cfg.circle_center_x
                self.nn_gate.center_y = self.cfg.circle_center_y
                self.nn_gate.radius_x = max(0.05, self.cfg.circle_radius_x)
                self.nn_gate.radius_y = max(0.05, self.cfg.circle_radius_y)
                self.nn_gate.deadzone = self.cfg.circle_deadzone
        if save:
            save_config(self.cfg)

    def _on_mode_changed(self):
        self._config_from_vars(save=False)
        save_config(self.cfg)
        if self.cfg.mode == "circle_nn":
            if self.nn_gate is not None:
                self._set_status(
                    "Circle + NN gate: radial mapping with the NN "
                    "deciding resting vs held. Watch p_rest in the "
                    "readout - it should stay low while you hold/move "
                    "the stick and rise after you let go.")
            else:
                self._set_status(
                    "Circle + NN gate selected but nn_weights.json is "
                    "missing/unreadable - falling back to analytic "
                    "circle correction.")
        elif self.cfg.mode == "circle":
            self._set_status(
                "Circle mode: correction is radial around the fitted "
                "ellipse. Run Calibrate circle if you have not yet "
                "traced the stick in full circles.")
        else:
            self._set_status("Per-axis adaptive mode restored.")

    def _reset_adaptive_centres(self):
        if hasattr(self, "adaptive"):
            self.adaptive["lx"].reset_center(self.cfg.left_x.center)
            self.adaptive["ly"].reset_center(self.cfg.left_y.center)

    def _on_slider_changed(self):
        # Manual slider input: fixed centre becomes the adaptive start point.
        self._config_from_vars(save=False)
        self._reset_adaptive_centres()

    def _on_adaptive_toggled(self):
        self._config_from_vars(save=False)
        self._reset_adaptive_centres()
        save_config(self.cfg)
        if self.cfg.adaptive_enabled:
            self._set_status("Adaptive centre ON: letting go (snap-back, "
                             "then still) re-centres on the settled value; "
                             "settle time is the fallback. Re-run Calibrate "
                             "to size the deadzone from jitter.")
        else:
            self._set_status("Adaptive centre OFF: fixed centre + deadzone "
                             "only (re-run Calibrate for return-spread sizing).")

    def _reset_defaults(self):
        self.v_ly_center.set(0.0)
        self.v_ly_dz.set(0.18)
        self.v_lx_center.set(0.0)
        self.v_lx_dz.set(0.06)
        self.v_curve.set(1.0)
        self.v_adaptive.set(True)
        self.v_adaptive_settle.set(0.8)
        self.v_mode.set("adaptive")
        self.v_circle_dz.set(0.10)
        self._config_from_vars(save=True)
        self.cfg.circle_center_x = 0.0
        self.cfg.circle_center_y = 0.0
        self.cfg.circle_radius_x = 1.0
        self.cfg.circle_radius_y = 1.0
        save_config(self.cfg)
        self._config_from_vars(save=False)  # re-sync circle corrector
        self._reset_adaptive_centres()
        self._set_status("Reset to defaults. Run Calibrate to measure your stick.")

    def _set_status(self, text):
        self.lbl_status.config(text=f"Status: {text}")

    # --------------------------------------------------------- calibrate
    def _start_calibration(self):
        if self.pad_index is None:
            messagebox.showwarning("No controller",
                                   "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        self.cal_returns = {"lx": [], "ly": []}
        self.cal_return_details = []
        self.calibrating = True
        self.btn_calibrate.config(state="disabled")
        self.btn_circle.config(state="disabled")
        self._begin_cal_step(0)

    def _begin_cal_step(self, step):
        self.cal_step = step
        self.cal_step_start = time.monotonic()
        self.cal_samples = []
        axis, instruction = CAL_STEPS[step]
        self._set_status(
            f"Calibration step {step + 1}/{len(CAL_STEPS)}: {instruction}, "
            f"then hands OFF (sampling starts in {CAL_IGNORE_SECS:.0f} s)...")

    def _finish_cal_step(self):
        axis, instruction = CAL_STEPS[self.cal_step]
        if len(self.cal_samples) >= 20:
            stats = jitter_stats(self.cal_samples)
            median = stats["median"]
            self.cal_returns[axis].append(median)
            self.cal_return_details.append({
                "step": instruction,
                "axis": axis,
                "return_point": round(median, 3),
                "samples": len(self.cal_samples),
                "jitter_range": round(stats["range"], 4),
                "jitter_stdev": round(stats["stdev"], 5),
                "jitter_deadzone": deadzone_from_jitter(self.cal_samples),
            })
        nxt = self.cal_step + 1
        if nxt < len(CAL_STEPS):
            self._begin_cal_step(nxt)
        else:
            self._finish_calibration()

    def _finish_calibration(self):
        self.calibrating = False
        self.btn_calibrate.config(state="normal")
        self.btn_circle.config(state="normal")
        if not self.cal_returns["ly"] or not self.cal_returns["lx"]:
            self._set_status("Calibration got too few samples - try again, "
                             "following each prompt.")
            return
        self._config_from_vars(save=False)  # sync adaptive toggle state
        ly_center, ly_fixed_dz = suggest_from_returns(
            self.cal_returns["ly"], margin=0.04, min_dz=0.10, max_dz=0.50)
        lx_center, lx_fixed_dz = suggest_from_returns(
            self.cal_returns["lx"], margin=0.04, min_dz=0.06, max_dz=0.35)
        ly_jitter_dz = max(
            (d["jitter_deadzone"] for d in self.cal_return_details
             if d["axis"] == "ly"), default=0.04)
        lx_jitter_dz = max(
            (d["jitter_deadzone"] for d in self.cal_return_details
             if d["axis"] == "lx"), default=0.06)
        # Adaptive mode: deadzone only needs to cover jitter around the
        # moving centre. Fixed mode: deadzone must also cover the whole
        # spread of return points (needs the big value).
        if self.cfg.adaptive_enabled:
            ly_dz, lx_dz = ly_jitter_dz, lx_jitter_dz
        else:
            ly_dz, lx_dz = ly_fixed_dz, lx_fixed_dz
        self.v_ly_center.set(max(-0.80, min(0.80, ly_center)))
        self.v_ly_dz.set(ly_dz)
        self.v_lx_center.set(max(-0.60, min(0.60, lx_center)))
        self.v_lx_dz.set(lx_dz)
        self._config_from_vars(save=True)
        self._reset_adaptive_centres()
        # Keep the raw return points so they can be inspected/reported.
        try:
            CAL_LOG_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "steps": self.cal_return_details,
                "applied": {
                    "mode": "adaptive" if self.cfg.adaptive_enabled else "fixed",
                    "left_y": {"center": round(ly_center, 3), "deadzone": ly_dz},
                    "left_x": {"center": round(lx_center, 3), "deadzone": lx_dz},
                    "fixed_mode_deadzone_would_be": {
                        "left_y": ly_fixed_dz, "left_x": lx_fixed_dz},
                    "jitter_deadzone": {
                        "left_y": ly_jitter_dz, "left_x": lx_jitter_dz},
                },
            }, indent=2))
        except Exception:
            pass
        ly_str = ", ".join(f"{v:+.3f}" for v in self.cal_returns["ly"])
        ly_jitter = max(
            (d["jitter_range"] for d in self.cal_return_details
             if d["axis"] == "ly"), default=0.0)
        self._set_status(
            f"Calibrated. Left Y returned to [{ly_str}], jitter range "
            f"{ly_jitter:.4f} -> deadzone {ly_dz:.2f} "
            f"({'jitter-sized, adaptive centre' if self.cfg.adaptive_enabled else 'fixed-mode return-spread'}; "
            f"fixed mode would need {ly_fixed_dz:.2f}). "
            f"Release the stick, wait a moment, green dot should sit at 0. "
            f"Then press Start.")

    # ------------------------------------------------------- circle cal.
    def _start_circle_capture(self):
        if self.pad_index is None:
            messagebox.showwarning("No controller",
                                   "No Xbox controller found. Connect it (USB or wireless) and try again.")
            return
        self.circle_samples = []
        self.circle_start = time.monotonic()
        self.circle_capturing = True
        self.btn_circle.config(state="disabled")
        self.btn_calibrate.config(state="disabled")
        self._set_status(
            f"Circle calibration: rotate the LEFT stick in smooth full "
            f"circles against the edge (clockwise x2, counter-clockwise "
            f"x2), keep it moving ({CIRCLE_CAPTURE_SECS:.0f} s)...")

    def _finish_circle_capture(self):
        self.circle_capturing = False
        self.btn_circle.config(state="normal")
        self.btn_calibrate.config(state="normal")
        if len(self.circle_samples) < 200:
            self._set_status("Circle capture got too few samples - try "
                             "again, keeping the stick moving the whole time.")
            return
        fit = fit_circle(self.circle_samples)
        self.cfg.circle_center_x = fit.center_x
        self.cfg.circle_center_y = fit.center_y
        self.cfg.circle_radius_x = fit.radius_x
        self.cfg.circle_radius_y = fit.radius_y
        self.v_mode.set("circle")
        self._config_from_vars(save=True)  # syncs corrector + persists fit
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
            f"({fit.radius_x:.3f}, {fit.radius_y:.3f}). Circle mode is "
            f"now active - rotate the stick: the green dot should trace "
            f"a smooth circle. Then press Start.")

    # ------------------------------------------------------------ running
    def _toggle_running(self):
        if self.running:
            self._stop()
            return
        # Import here so the GUI still works as a tester without the driver.
        try:
            from virtual_pad import VirtualPad, VirtualPadError
        except ImportError as e:  # pragma: no cover
            messagebox.showerror("Missing package", str(e))
            return
        # Snapshot occupied slots BEFORE creating the virtual pad, so
        # its true XInput slot can be found as the newly appeared one.
        # (vgamepad's get_index() is a ViGEmBus target index and does
        # not reliably match the XInput user slot.)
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
            self.virtual_index = self.virtual.index  # last-resort fallback
        if self.physical_index is not None and \
                self.physical_index == self.virtual_index:
            self.physical_index = None  # slots swapped; re-lock next poll
        self.btn_start.config(text="Stop correction")
        self._set_status(
            f"Correction ON - virtual pad is XInput {self.virtual_index}, "
            f"physical pad is XInput {self.physical_index}. "
            "If a game still reads the physical pad, restart the game now "
            "(games enumerate pads at launch, first pad = player 1).")

    def _detect_virtual_index(self, before):
        """Find the XInput slot our virtual pad appeared in.

        `before` is the set of occupied slots captured just before the
        virtual pad was created. Polls briefly (device plug-in is fast,
        but allow up to ~2 s) for a newly occupied slot.
        """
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
        """Return (index, state) for the *physical* pad, never our virtual.

        Locks onto the physical slot once found and ignores the virtual
        pad's slot, so the pad order can safely be swapped (create the
        virtual pad first, then plug the controller in) to make the
        virtual pad Player 1 for games that only read the first pad.
        """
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

        # Track our virtual pad's slot. If it was seen before, is now
        # gone, and exactly one pad remains, that pad is our virtual
        # pad renumbered into a different slot (e.g. the physical pad
        # unplugged and slots reshuffled) - never mistake it for the
        # physical controller.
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
            self.physical_index = None  # disconnected: allow re-locking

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
            # No physical pad: keep the virtual pad at neutral. Never
            # leave it holding a stale/extreme last report, and never
            # invent input when nothing is plugged in.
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
                text=f"physical pad: XInput {self.physical_index}   "
                     f"virtual pad: "
                     f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}")
            self.canvas.delete("all")
            self._draw_plot(None, None)
        else:
            if self.cfg.mode == "circle_nn" and self.nn_gate is not None:
                clx, cly = self.nn_gate.correct(
                    raw["lx"], raw["ly"], now=time.monotonic())
                corrected = {
                    "lx": clx,
                    "ly": cly,
                    "rx": self.cfg.right_x.correct(raw["rx"]),
                    "ry": self.cfg.right_y.correct(raw["ry"]),
                }
            elif self.cfg.mode in ("circle", "circle_nn"):
                clx, cly = self.circle_corrector.correct(
                    raw["lx"], raw["ly"])
                corrected = {
                    "lx": clx,
                    "ly": cly,
                    "rx": self.cfg.right_x.correct(raw["rx"]),
                    "ry": self.cfg.right_y.correct(raw["ry"]),
                }
            elif self.cfg.adaptive_enabled:
                corrected = {
                    "lx": self.adaptive["lx"].correct(raw["lx"]),
                    "ly": self.adaptive["ly"].correct(raw["ly"]),
                    "rx": self.cfg.right_x.correct(raw["rx"]),
                    "ry": self.cfg.right_y.correct(raw["ry"]),
                }
            else:
                corrected = {
                    "lx": self.cfg.left_x.correct(raw["lx"]),
                    "ly": self.cfg.left_y.correct(raw["ly"]),
                    "rx": self.cfg.right_x.correct(raw["rx"]),
                    "ry": self.cfg.right_y.correct(raw["ry"]),
                }
            self.last_raw, self.last_corrected = raw, corrected
            self._draw_plot(raw, corrected)
            self.lbl_raw.config(text=f"Raw:     LX {raw['lx']:+.3f}   LY {raw['ly']:+.3f}")
            self.lbl_corr.config(text=f"Fixed:   LX {corrected['lx']:+.3f}   LY {corrected['ly']:+.3f}")
            values_text = (
                f"Y centre {self.cfg.left_y.center:+.2f}   Y dz {self.cfg.left_y.deadzone:.2f}   "
                f"X centre {self.cfg.left_x.center:+.2f}   X dz {self.cfg.left_x.deadzone:.2f}")
            if self.cfg.mode in ("circle", "circle_nn"):
                values_text += (
                    f"\ncircle fit centre ({self.cfg.circle_center_x:+.3f},"
                    f"{self.cfg.circle_center_y:+.3f}) radii "
                    f"({self.cfg.circle_radius_x:.3f},{self.cfg.circle_radius_y:.3f})")
                if self.cfg.mode == "circle_nn":
                    if self.nn_gate is not None:
                        values_text += f"  NN p_rest={self.nn_gate.last_p_rest:.2f}"
                    else:
                        values_text += "  NN weights missing - analytic fallback"
            elif self.cfg.adaptive_enabled:
                values_text += (
                    f"\nadaptive centre: LY {self.adaptive['ly'].center:+.3f}   "
                    f"L X {self.adaptive['lx'].center:+.3f}")
            values_text += (
                f"\nphysical pad: XInput {self.physical_index}   "
                f"virtual pad: "
                f"{('XInput ' + str(self.virtual_index)) if self.running else 'off'}")
            self.lbl_values.config(text=values_text)
            if self.running and self.virtual is not None:
                self.virtual.update(raw, corrected)
            if self.calibrating:
                axis, instruction = CAL_STEPS[self.cal_step]
                elapsed = time.monotonic() - self.cal_step_start
                if elapsed < CAL_IGNORE_SECS:
                    self._set_status(
                        f"Calibration step {self.cal_step + 1}/{len(CAL_STEPS)}: "
                        f"{instruction}, then hands OFF "
                        f"(sampling in {CAL_IGNORE_SECS - elapsed:.1f} s)...")
                elif elapsed < CAL_STEP_SECS:
                    self.cal_samples.append(raw[axis])
                    self._set_status(
                        f"Calibration step {self.cal_step + 1}/{len(CAL_STEPS)}: "
                        f"hands OFF, sampling return point "
                        f"({CAL_STEP_SECS - elapsed:.1f} s)...")
                else:
                    self._finish_cal_step()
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

        # Border, crosshairs, centre marker
        c.create_rectangle(pad, pad, CANVAS - pad, CANVAS - pad, outline="#555555")
        c.create_line(half, pad, half, CANVAS - pad, fill="#333333")
        c.create_line(pad, half, CANVAS - pad, half, fill="#333333")

        # Corrected deadzone (what maps to exactly 0,0): a circle in
        # circle mode, the per-axis rectangle otherwise.
        if self.cfg.mode in ("circle", "circle_nn"):
            dz = self.cfg.circle_deadzone
            c.create_oval(half - dz * scale, half - dz * scale,
                          half + dz * scale, half + dz * scale,
                          outline="#777777", fill="#242424")
        else:
            dzx, dzy = self.cfg.left_x.deadzone, self.cfg.left_y.deadzone
            x0, y0 = px(-dzx, dzy)
            x1, y1 = px(dzx, -dzy)
            c.create_rectangle(x0, y0, x1, y1, outline="#777777", fill="#242424")

        if raw is None:
            c.create_text(half, half - 40, fill="#999999",
                          text="No controller detected", font=("TkDefaultFont", 11))
            return

        # Raw point: red hollow circle. Uncorrected drift shows up as a
        # red dot sitting away from the centre while hands are off.
        if raw is not None:
            x, y = px(raw["lx"], raw["ly"])
            r = 7
            c.create_oval(x - r, y - r, x + r, y + r, outline="#ff5252", width=2)
            c.create_text(x + 12, y - 10, fill="#ff5252", text="raw", anchor="w")

        # Corrected point: green filled circle.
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

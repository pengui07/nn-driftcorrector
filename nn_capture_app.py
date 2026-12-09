"""Standalone NN training-data capture GUI (v2).

Separate from the main correction app on purpose: this only *records*
labelled raw stick traces for the temporal rest/hold gate network.
It creates no virtual pad and installs no correction - run it with
the main app stopped.

Improvements over v1 (data quality):
* Sampling runs on its own thread at ~125 Hz with timestamped
  samples, independent of the GUI redraw rate (~30 Hz before).
* The first 0.75 s of every phase are labelled -1 (excluded from
  training): prompt reaction/transition time, no ambiguous labels.
* Live overlay of the FROZEN gate network (nn_weights.json):
  purple dot = its gated output, p_rest shown numerically, cyan
  ellipse = fitted circle boundary from config.json.
* End-of-capture quality report (deflection reached per phase,
  effective sample rate) stored in the dataset and shown on screen.

Phases (~43 s): holds, flick-releases, slow ease-and-hold, circles
both ways, hands-off. Saved to nn_dataset.json as
[t, lx, ly, phase_index, rest_label, p_rest, nn_lx, nn_ly]
rest_label: 1 = should output zero (released/resting),
            0 = should output corrected value (held/active),
           -1 = transition (exclude from training).

Run:  .\\.venv\\Scripts\\python.exe nn_capture_app.py
"""

import json
import math
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent / "nn-app"))
from xinput_reader import XboxReader  # noqa: E402

try:
    from nn_gate import NNGateCorrector
except Exception:
    NNGateCorrector = None

DATASET_PATH = Path(__file__).with_name("nn_dataset.json")
POLL_MS = 33            # GUI redraw poll (sampling is on its own thread)
SAMPLE_DT = 0.008       # 125 Hz sampling thread
TRANSITION_EXCLUDE = 0.75
CANVAS = 300

# (key, instruction, duration_s, rest_after_s or None, target marker)
PHASES = [
    ("hold_up", "Hold the left stick FULLY UP and keep holding",
     3.0, None, (0.0, 1.0)),
    ("hold_down", "Hold FULLY DOWN and keep holding",
     3.0, None, (0.0, -1.0)),
    ("hold_diag", "Hold FULLY UP-RIGHT (diagonal) and keep holding",
     3.0, None, (0.7, 0.7)),
    ("hold_partial", "Hold the stick about HALF WAY up and keep holding",
     3.0, None, (0.0, 0.5)),
    ("release_up", "Flick FULLY UP and LET GO, then hands off",
     4.0, 0.75, (0.0, 1.0)),
    ("release_down", "Flick FULLY DOWN and LET GO, then hands off",
     4.0, 0.75, (0.0, -1.0)),
    ("release_diag", "Flick FULLY UP-RIGHT and LET GO, then hands off",
     4.0, 0.75, (0.7, 0.7)),
    ("slow_ease_hold",
     "Slowly ease the stick back to about HALF WAY up and HOLD there",
     5.0, None, (0.0, 0.5)),
    ("circles_cw", "Rotate the stick in smooth circles CLOCKWISE",
     5.0, None, None),
    ("circles_ccw", "Rotate the stick in smooth circles COUNTER-CLOCKWISE",
     5.0, None, None),
    ("hands_off", "Hands OFF - do not touch the stick",
     4.0, 0.75, (0.0, 0.0)),
]
TOTAL_SECS = sum(p[2] for p in PHASES)
PHASE_STARTS = []
_acc = 0.0
for _p in PHASES:
    PHASE_STARTS.append(_acc)
    _acc += _p[2]


def phase_and_label(t_rel):
    """(phase_index, rest_label) for capture-relative time t_rel."""
    for idx, (_key, _instr, dur, rest_after, _tgt) in enumerate(PHASES):
        start = PHASE_STARTS[idx]
        if t_rel < start + dur:
            elapsed = t_rel - start
            if elapsed < TRANSITION_EXCLUDE:
                return idx, -1
            if rest_after is None or elapsed < rest_after:
                return idx, 0
            return idx, 1
    return len(PHASES) - 1, 1


def load_fit():
    try:
        cfg = json.loads((Path(__file__).with_name("config.json")).read_text())
        return (float(cfg.get("circle_center_x", 0.0)),
                float(cfg.get("circle_center_y", 0.0)),
                float(cfg.get("circle_radius_x", 1.0)),
                float(cfg.get("circle_radius_y", 1.0)),
                float(cfg.get("circle_deadzone", 0.10)))
    except Exception:
        return 0.0, 0.0, 1.0, 1.0, 0.10


def make_gate(fit):
    if NNGateCorrector is None:
        return None
    cx, cy, rx, ry, dz = fit
    for cand in (Path(__file__).with_name("nn_weights.json"),
                 Path(__file__).with_name("nn-app") / "nn_weights.json"):
        gate = NNGateCorrector.from_weights_file(
            cand, center_x=cx, center_y=cy, radius_x=rx, radius_y=ry,
            deadzone=dz)
        if gate is not None:
            return gate
    return None


class Sampler(threading.Thread):
    """125 Hz sampling thread: owns sampling + NN overlay inference."""

    def __init__(self, app, pad_index, start_mono, gate, out_samples):
        super().__init__(daemon=True)
        self.app = app
        self.pad_index = pad_index
        self.start_mono = start_mono
        self.gate = gate
        self.out = out_samples
        self.stop_event = threading.Event()

    def run(self):
        reader = XboxReader()
        next_t = self.start_mono
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_t:
                self.stop_event.wait(min(next_t - now, 0.02))
                continue
            t_rel = now - self.start_mono
            if t_rel >= TOTAL_SECS:
                break
            state = reader.get_state(self.pad_index)
            if state is not None:
                phase_idx, label = phase_and_label(t_rel)
                if self.gate is not None:
                    nnx, nny = self.gate.correct(state["lx"], state["ly"],
                                                  now=t_rel)
                    p_rest = self.gate.last_p_rest
                else:
                    nnx = nny = 0.0
                    p_rest = 0.0
                self.out.append([round(t_rel, 3),
                                 round(state["lx"], 4), round(state["ly"], 4),
                                 phase_idx, label, round(p_rest, 3),
                                 round(nnx, 4), round(nny, 4)])
                self.app._latest_nn = (p_rest, nnx, nny)
            next_t += SAMPLE_DT
            if next_t < now - SAMPLE_DT:  # fell behind: resync, no burst
                next_t = now + SAMPLE_DT


class NNCaptureApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NN training capture - stick traces (v2)")
        self.geometry("700x580")
        self.minsize(660, 540)
        try:
            self.reader = XboxReader()
        except Exception as e:
            self.reader = None
            self._reader_error = str(e)
        else:
            self._reader_error = None
        self.fit = load_fit()
        self.preview_gate = make_gate(self.fit)
        self._preview_out = (0.0, 0.0)
        self._latest_nn = (0.0, 0.0, 0.0)
        self.capturing = False
        self.sampler = None
        self.samples = []
        self.pad_index = None
        self._shown_phase = -1
        self._build_ui()
        self.after(POLL_MS, self._poll)

    def _build_ui(self):
        pad = ttk.Frame(self, padding=12)
        pad.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(pad, width=CANVAS, height=CANVAS, bg="#161616",
                                highlightthickness=1, highlightbackground="#444444")
        self.canvas.pack(side="left", anchor="n")
        right = ttk.Frame(pad)
        right.pack(side="right", fill="both", expand=True, padx=(14, 0))
        self.lbl_status = ttk.Label(right, text="Status: starting...", wraplength=340)
        self.lbl_status.pack(anchor="w")
        self.lbl_phase = ttk.Label(right, text="", wraplength=340,
                                   font=("TkDefaultFont", 12, "bold"))
        self.lbl_phase.pack(anchor="w", pady=(10, 4))
        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 10))
        self.lbl_values.pack(anchor="w")
        self.progress = ttk.Progressbar(right, maximum=TOTAL_SECS, value=0)
        self.progress.pack(fill="x", pady=(10, 12))
        self.btn_start = ttk.Button(right, text="Start NN capture (~43 s)",
                                    command=self._start_capture)
        self.btn_start.pack(fill="x", pady=(0, 6))
        self.btn_abort = ttk.Button(right, text="Abort (discard)",
                                    command=self._abort_capture, state="disabled")
        self.btn_abort.pack(fill="x", pady=(0, 12))
        ttk.Label(
            right,
            text=("Follow each prompt. Keep the controller plugged in "
                  "the whole time. The main correction app is not used "
                  "by this tool - leave it stopped during capture.\n\n"
                  "Orange ring = where to aim.  Cyan ellipse = fitted "
                  "circle boundary.  Red hollow = raw stick.  Purple "
                  "filled = frozen NN gate output (overlay only).\n\n"
                  "First 0.75 s of each phase is marked label -1 "
                  "(excluded from training).\n"
                  "Saved to nn_dataset.json: "
                  "[t, lx, ly, phase, label, p_rest, nn_lx, nn_ly]."),
            wraplength=340, foreground="#555555").pack(anchor="w")

    def _set_status(self, text):
        self.lbl_status.config(text=f"Status: {text}")

    def _start_capture(self):
        if self.reader is None:
            messagebox.showwarning("No XInput", self._reader_error or " unavailable")
            return
        if self.pad_index is None:
            messagebox.showwarning("No controller",
                                   "No Xbox controller found - plug it in via USB first.")
            return
        self.samples = []
        self._shown_phase = -1
        gate = make_gate(self.fit)
        start = time.monotonic()
        self.sampler = Sampler(self, self.pad_index, start, gate, self.samples)
        self.capturing = True
        self.btn_start.config(state="disabled")
        self.btn_abort.config(state="normal")
        self.sampler.start()

    def _abort_capture(self):
        if self.sampler is not None:
            self.sampler.stop_event.set()
            self.sampler.join(timeout=2)
            self.sampler = None
        self.capturing = False
        self.samples = []
        self.btn_start.config(state="normal")
        self.btn_abort.config(state="disabled")
        self.progress.config(value=0)
        self.lbl_phase.config(text="")
        self._set_status("Capture aborted - nothing saved.")

    def _quality_report(self, samples):
        cx, cy, rx, ry, _dz = self.fit
        warnings = []
        labelled = [s for s in samples if s[4] >= 0]
        rate = len(labelled) / TOTAL_SECS if TOTAL_SECS else 0.0
        if rate < 80:
            warnings.append(f"low sample rate {rate:.0f} Hz (target ~125 Hz)")
        for pi, (key, _i, _d, _r, _t) in enumerate(PHASES):
            pts = [(s[1], s[2]) for s in samples if s[3] == pi]
            if len(pts) < 20:
                warnings.append(f"{key}: too few samples ({len(pts)})")
                continue
            norm = [((x - cx) / rx, (y - cy) / ry) for x, y in pts]
            r = [math.hypot(a, b) for a, b in norm]
            settled = norm[-max(1, len(norm) // 3):]
            sr = sorted(math.hypot(a, b) for a, b in settled)[len(settled) // 2]
            if key.startswith("hold_") and key != "hold_partial" and sr < 0.75:
                warnings.append(f"{key}: settled radius {sr:.2f} < 0.75 - full deflection not reached?")
            if key == "hold_partial" and not (0.25 <= sr <= 0.75):
                warnings.append(f"hold_partial: settled radius {sr:.2f} outside 0.25-0.75")
            if key.startswith("release_") and sr > 0.95:
                warnings.append(f"{key}: settled radius {sr:.2f} - stick may never have been released?")
            if key.startswith("circles") and float(np_median(r)) < 0.7:
                warnings.append(f"{key}: median radius {float(np_median(r)):.2f} < 0.7 - circles too small?")
            if key == "hands_off" and sr > 0.35:
                warnings.append(f"hands_off: settled radius {sr:.2f} - stick not at rest?")
        return {"warnings": warnings, "labelled_hz": round(rate, 1),
                "label_counts": {str(k): sum(1 for s in samples if s[4] == k)
                                 for k in (-1, 0, 1)}}

    def _finish_capture(self):
        self.capturing = False
        if self.sampler is not None:
            self.sampler.join(timeout=2)
            self.sampler = None
        self.btn_start.config(state="normal")
        self.btn_abort.config(state="disabled")
        self.progress.config(value=TOTAL_SECS)
        quality = self._quality_report(self.samples)
        n_rest = sum(1 for s in self.samples if s[4] == 1)
        n_act = sum(1 for s in self.samples if s[4] == 0)
        n_exc = sum(1 for s in self.samples if s[4] == -1)
        try:
            DATASET_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "dt_nominal": SAMPLE_DT,
                "format": "v2: [t,lx,ly,phase,label(-1 excluded),p_rest,nn_lx,nn_ly]",
                "phases": [{"key": p[0], "instruction": p[1],
                            "duration": p[2], "rest_after": p[3]}
                           for p in PHASES],
                "quality": quality,
                "samples": self.samples,
            }))
            saved_msg = f"saved {len(self.samples)} samples to nn_dataset.json"
        except Exception as e:
            saved_msg = f"FAILED to save dataset: {e}"
        warn_txt = ""
        if quality["warnings"]:
            warn_txt = " Quality warnings: " + "; ".join(quality["warnings"][:3])
        self.lbl_phase.config(text="Capture complete")
        self._set_status(
            f"Done: {saved_msg} ({n_act} active, {n_rest} rest, "
            f"{n_exc} excluded-transition).{warn_txt} "
            "Tell the assistant done so it can train/evaluate the gate.")

    def _poll(self):
        raw = None
        slots = []
        if self.reader is not None:
            for i in range(4):
                s = self.reader.get_state(i)
                if s is not None:
                    slots.append(i)
                    if raw is None:
                        raw = s
                        self.pad_index = i
        if raw is None:
            self.pad_index = None
        # Preview NN (not capturing): feed preview gate at GUI rate.
        if not self.capturing and raw is not None and self.preview_gate is not None:
            self._preview_out = self.preview_gate.correct(
                raw["lx"], raw["ly"], now=time.monotonic())
            self._latest_nn = (self.preview_gate.last_p_rest,
                               self._preview_out[0], self._preview_out[1])
        self._draw(raw)
        if raw is not None:
            p_rest, nnx, nny = self._latest_nn
            self.lbl_values.config(
                text=f"pad slot {self.pad_index}   LX {raw['lx']:+.3f}   "
                     f"LY {raw['ly']:+.3f}   samples {len(self.samples)}\n"
                     f"NN overlay: p_rest={p_rest:.2f}  out=({nnx:+.2f},{nny:+.2f})"
                     + ("" if self.preview_gate is not None or self.capturing
                        else "  (weights missing)"))
        if self.capturing:
            if self.sampler is None or not self.sampler.is_alive():
                self._finish_capture()
            else:
                elapsed_total = time.monotonic() - self.sampler.start_mono
                idx, _lab = phase_and_label(elapsed_total)
                if idx != self._shown_phase:
                    self._shown_phase = idx
                    _k, instr, _d, _r, _t = PHASES[idx]
                    self.lbl_phase.config(
                        text=f"Phase {idx + 1}/{len(PHASES)}: {instr}")
                in_transition = (elapsed_total - PHASE_STARTS[idx]
                                 < TRANSITION_EXCLUDE)
                self._set_status(
                    f"Capturing phase {idx + 1}/{len(PHASES)}"
                    + (" (getting ready - not recorded)" if in_transition
                       else f" ({TOTAL_SECS - elapsed_total:.0f} s left)"))
                self.progress.config(value=elapsed_total)
        elif not self.capturing:
            if raw is None:
                self._set_status("No Xbox controller found - plug it in via USB.")
            elif len(slots) > 1:
                self._set_status(
                    f"{len(slots)} pads present (slots {slots}) - capturing "
                    "from the first. Stop the main app/correction if a "
                    "virtual pad is among them, for a clean physical trace.")
            else:
                self._set_status("Ready. Click Start NN capture, then follow the prompts.")
        self.after(POLL_MS, self._poll)

    def _draw(self, raw):
        c = self.canvas
        c.delete("all")
        half = CANVAS // 2
        pad = 22
        scale = half - pad

        def px(x, y):
            return half + x * scale, half - y * scale

        c.create_rectangle(pad, pad, CANVAS - pad, CANVAS - pad, outline="#555555")
        c.create_line(half, pad, half, CANVAS - pad, fill="#333333")
        c.create_line(pad, half, CANVAS - pad, half, fill="#333333")
        # Fitted ellipse boundary (cyan)
        cx, cy, rx, ry, _dz = self.fit
        ex, ey = px(cx, cy)
        c.create_oval(ex - rx * scale, ey - ry * scale,
                      ex + rx * scale, ey + ry * scale, outline="#26c6da")
        if self.capturing:
            elapsed = time.monotonic() - self.sampler.start_mono if self.sampler else 0
            idx, _lab = phase_and_label(elapsed)
            target = PHASES[idx][4]
            if target is not None:
                tx, ty = px(*target)
                r = 16
                c.create_oval(tx - r, ty - r, tx + r, ty + r, outline="#ff9800", width=2)
        if raw is None:
            c.create_text(half, half - 40, fill="#999999",
                          text="No controller detected", font=("TkDefaultFont", 11))
            return
        # NN overlay output (purple filled)
        _p, nnx, nny = self._latest_nn
        if self.preview_gate is not None or self.capturing:
            nx_, ny_ = px(nnx, nny)
            r = 6
            c.create_oval(nx_ - r, ny_ - r, nx_ + r, ny_ + r,
                          fill="#ba68c8", outline="#7b1fa2")
            c.create_text(nx_ + 10, ny_ + 2, fill="#ba68c8", text="NN", anchor="w")
        x, y = px(raw["lx"], raw["ly"])
        r = 7
        c.create_oval(x - r, y - r, x + r, y + r, outline="#ff5252", width=2)
        c.create_text(x + 12, y - 10, fill="#ff5252", text="raw", anchor="w")


def np_median(vals):
    s = sorted(vals)
    return s[len(s) // 2] if s else 0.0


def main():
    NNCaptureApp().mainloop()


if __name__ == "__main__":
    main()

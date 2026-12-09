"""Standalone NN training-data capture GUI.

Separate from the main correction app (app.py) on purpose: this only
*records* labelled raw stick traces for training the temporal
rest/hold gate network. It creates no virtual pad and installs no
correction - run it with the main app stopped.

Guided phases (~43 s): holds, flick-releases, slow ease-and-hold,
circles both ways, hands-off. Every sample is saved to
nn_dataset.json as [t_seconds, lx, ly, phase_index, rest_label]
where rest_label=1 means "should output zero (released/resting)"
and 0 means "should output the corrected stick value (held/active)".
Labels come from the phase instructions themselves.

Run:  .\\.venv\\Scripts\\python.exe nn_capture_app.py
"""

import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from xinput_reader import XboxReader

DATASET_PATH = Path(__file__).with_name("nn_dataset.json")
POLL_MS = 16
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


class NNCaptureApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NN training capture - stick traces")
        self.geometry("680x560")
        self.minsize(640, 520)
        try:
            self.reader = XboxReader()
        except Exception as e:
            self.reader = None
            self._reader_error = str(e)
        else:
            self._reader_error = None
        self.capturing = False
        self.phase_idx = 0
        self.phase_start = 0.0
        self.capture_start = 0.0
        self.samples = []
        self.pad_index = None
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
        self.lbl_status = ttk.Label(right, text="Status: starting...", wraplength=320)
        self.lbl_status.pack(anchor="w")
        self.lbl_phase = ttk.Label(right, text="", wraplength=320,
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
                  "Orange ring = where to put / aim the stick.\n"
                  "Saved to nn_dataset.json next to this script: "
                  "samples of [time, lx, ly, phase, rest_label]."),
            wraplength=320, foreground="#555555").pack(anchor="w")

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
        self.capture_start = time.monotonic()
        self.capturing = True
        self.btn_start.config(state="disabled")
        self.btn_abort.config(state="normal")
        self._begin_phase(0)

    def _begin_phase(self, idx):
        self.phase_idx = idx
        self.phase_start = time.monotonic()
        _key, instruction, dur, _rest_after, _target = PHASES[idx]
        self.lbl_phase.config(text=f"Phase {idx + 1}/{len(PHASES)}: {instruction}")

    def _abort_capture(self):
        self.capturing = False
        self.samples = []
        self.btn_start.config(state="normal")
        self.btn_abort.config(state="disabled")
        self.progress.config(value=0)
        self.lbl_phase.config(text="")
        self._set_status("Capture aborted - nothing saved.")

    def _finish_capture(self):
        self.capturing = False
        self.btn_start.config(state="normal")
        self.btn_abort.config(state="disabled")
        self.progress.config(value=TOTAL_SECS)
        n_rest = sum(s[4] for s in self.samples)
        n_act = len(self.samples) - n_rest
        try:
            DATASET_PATH.write_text(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                "dt_nominal": POLL_MS / 1000.0,
                "phases": [{"key": p[0], "instruction": p[1],
                            "duration": p[2], "rest_after": p[3]}
                           for p in PHASES],
                "samples": self.samples,
            }))
            saved_msg = f"saved {len(self.samples)} samples to nn_dataset.json"
        except Exception as e:
            saved_msg = f"FAILED to save dataset: {e}"
        self.lbl_phase.config(text="Capture complete")
        self._set_status(
            f"Done: {saved_msg} ({n_act} active-labeled, {n_rest} rest-labeled). "
            "Tell the assistant done so it can train the gate network.")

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
        self._draw(raw)
        if raw is not None:
            self.lbl_values.config(
                text=f"pad slot {self.pad_index}   LX {raw['lx']:+.3f}   "
                     f"LY {raw['ly']:+.3f}   samples {len(self.samples)}")
        if self.capturing and raw is not None:
            _key, _instr, dur, rest_after, _t = PHASES[self.phase_idx]
            elapsed = time.monotonic() - self.phase_start
            if elapsed < dur:
                label = 0 if (rest_after is None or elapsed < rest_after) else 1
                self.samples.append([
                    round(time.monotonic() - self.capture_start, 3),
                    round(raw["lx"], 4), round(raw["ly"], 4),
                    self.phase_idx, label])
                self.progress.config(
                    value=time.monotonic() - self.capture_start)
                self._set_status(
                    f"Capturing phase {self.phase_idx + 1}/{len(PHASES)} "
                    f"({dur - elapsed:.1f} s left in phase)")
            else:
                nxt = self.phase_idx + 1
                if nxt < len(PHASES):
                    self._begin_phase(nxt)
                else:
                    self._finish_capture()
        elif self.capturing and raw is None:
            self._set_status("Controller disconnected - capture paused in "
                             "place, reconnect it (timers keep running).")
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
        if self.capturing:
            target = PHASES[self.phase_idx][4]
            if target is not None:
                tx, ty = px(*target)
                r = 16
                c.create_oval(tx - r, ty - r, tx + r, ty + r, outline="#ff9800", width=2)
        if raw is None:
            c.create_text(half, half - 40, fill="#999999",
                          text="No controller detected", font=("TkDefaultFont", 11))
            return
        x, y = px(raw["lx"], raw["ly"])
        r = 7
        c.create_oval(x - r, y - r, x + r, y + r, outline="#ff5252", width=2)


def main():
    NNCaptureApp().mainloop()


if __name__ == "__main__":
    main()

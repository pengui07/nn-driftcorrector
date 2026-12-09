"""Standalone NN training-data capture GUI (v3 - 5-run composite edition).

Separate from the main correction app on purpose: this only *records*
labelled raw stick traces for the temporal rest/hold gate network.
It creates no virtual pad and installs no correction - run it with
the main app stopped.

Improvements in v3 (coverage + data quality + composite workflow):
* True 125 Hz sampling via 1 ms Windows timer resolution (timeBeginPeriod(1)),
  0.1 ms timestamps, zero duplicate timestamps, and 5-decimal 16-bit precision.
* 19 paired phases (~67 s per run) covering all 4 cardinal directions,
  diagonal, long >4.5-5.5 s hands-off dwells (catching >3 s latch & pot creep),
  sticky flick-up releases paired directly after hold_up, slow re-grab from
  rest, monotonic slow ease-back & hold, gentle micro-aim, rapid strafe taps,
  and CW/CCW circles.
* Built-in 5-run composite manager (nn_dataset_composite.json) with per-run
  Keep / Discard-and-redo review, quality diagnostics, and optional audio cues.
* Backwards-compatible 12-column samples:
  [t, lx, ly, phase_index, rest_label, p_rest, nn_lx, nn_ly, rx, ry, buttons, packet]
  rest_label: 1 = should output zero (released/resting),
              0 = should output corrected value (held/active),
             -1 = transition (exclude from training).

Run:  .\\.venv\\Scripts\\python.exe nn-weights\\tools\\nn_capture_app.py
"""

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

ROOT = Path(__file__).resolve().parent.parent.parent
NN_APP_DIR = ROOT / "nn-app"
sys.path.insert(0, str(NN_APP_DIR))
from xinput_reader import XboxReader  # noqa: E402

try:
    from nn_gate import NNGateCorrector
except Exception:
    NNGateCorrector = None

DATA_DIR = ROOT / "docs" / "data-sets"
DATASET_PATH = DATA_DIR / "nn_dataset.json"
COMPOSITE_PATH = DATA_DIR / "nn_dataset_composite.json"
WEIGHTS_PATH = NN_APP_DIR / "nn_weights.json"
CONFIG_PATH = NN_APP_DIR / "config.json"
TARGET_RUNS = 5
POLL_MS = 33            # GUI redraw poll (~30 Hz; sampling is on its own thread)
SAMPLE_DT = 0.008       # 125 Hz sampling thread
TRANSITION_EXCLUDE = 0.75
CANVAS = 320

# (key, instruction, duration_s, rest_after_s or None, target marker, transition_s)
# Pairing each hold_* directly into release_from_* gives sharp, unambiguous
# release timing; long 4.5-5.5 s dwells capture >3 s latch and slow pot creep.
PHASES = [
    ("boot_hands_off", "Hands OFF - do not touch the stick",
     3.5, 0.50, (0.0, 0.0), 0.50),
    ("hold_up", "Hold FULLY UP and keep holding",
     2.5, None, (0.0, 1.0), 0.75),
    ("release_from_up", "LET GO NOW! Hands completely off",
     5.5, 0.75, (0.0, 0.0), 0.75),
    ("regrab_slow_up", "Slowly push UP slightly from rest and HOLD",
     3.0, None, (0.0, 0.85), 0.75),
    ("hold_down", "Hold FULLY DOWN and keep holding",
     2.5, None, (0.0, -1.0), 0.75),
    ("release_from_down", "LET GO NOW! Hands completely off",
     4.5, 0.75, (0.0, 0.0), 0.75),
    ("hold_left", "Hold FULLY LEFT and keep holding",
     2.0, None, (-1.0, 0.0), 0.75),
    ("release_from_left", "LET GO NOW! Hands completely off",
     3.0, 0.75, (0.0, 0.0), 0.75),
    ("hold_right", "Hold FULLY RIGHT and keep holding",
     2.0, None, (1.0, 0.0), 0.75),
    ("release_from_right", "LET GO NOW! Hands completely off",
     3.0, 0.75, (0.0, 0.0), 0.75),
    ("hold_diag", "Hold FULLY UP-RIGHT (diagonal) and keep holding",
     2.5, None, (0.7, 0.7), 0.75),
    ("release_from_diag", "LET GO NOW! Hands completely off",
     4.5, 0.75, (0.0, 0.0), 0.75),
    ("hold_partial", "Hold HALF WAY UP and keep holding",
     3.5, None, (0.0, 0.5), 0.75),
    ("slow_ease_hold", "Push FULL UP, then SLOWLY EASE to half & HOLD",
     5.0, None, (0.0, 0.5), 0.75),
    ("micro_aim", "Gentle MICRO-AIM (tiny slow adjustments mid-stick)",
     4.0, None, (0.0, 0.5), 0.75),
    ("strafe_taps", "Quick LEFT-RIGHT strafe taps (keep thumb on stick)",
     3.5, None, None, 0.75),
    ("circles_cw", "Rotate in smooth CLOCKWISE circles",
     3.5, None, None, 0.75),
    ("circles_ccw", "Rotate in smooth COUNTER-CLOCKWISE circles",
     3.5, None, None, 0.75),
    ("final_hands_off", "LET GO NOW! Hands completely off",
     5.5, 0.75, (0.0, 0.0), 0.75),
]
TOTAL_SECS = sum(p[2] for p in PHASES)
PHASE_STARTS = []
_acc = 0.0
for _p in PHASES:
    PHASE_STARTS.append(_acc)
    _acc += _p[2]


def phase_and_label(t_rel):
    """Return (phase_index, rest_label) for capture-relative time t_rel."""
    for idx, (_key, _instr, dur, rest_after, _tgt, trans_s) in enumerate(PHASES):
        start = PHASE_STARTS[idx]
        if t_rel < start + dur:
            elapsed = t_rel - start
            if elapsed < trans_s:
                return idx, -1
            if rest_after is None or elapsed < rest_after:
                return idx, 0
            return idx, 1
    return len(PHASES) - 1, 1


def load_fit():
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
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
    return NNGateCorrector.from_weights_file(
        WEIGHTS_PATH, center_x=cx, center_y=cy, radius_x=rx, radius_y=ry,
        deadzone=dz)


def _play_cue(is_release):
    if winsound is None:
        return
    freq = 880 if is_release else 520
    dur = 90 if is_release else 60
    threading.Thread(
        target=lambda: winsound.Beep(freq, dur),
        daemon=True,
    ).start()


def _percentile(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def compute_quality_report(samples, fit):
    """Audit a single capture run for timing, coverage, and obvious mistakes."""
    cx, cy, rx, ry, _dz = fit
    warnings = []
    if len(samples) < 100:
        return {
            "warnings": ["capture too short (< 100 samples)"],
            "effective_hz": 0.0,
            "labelled_hz": 0.0,
            "dt_median_ms": 0.0,
            "dt_p95_ms": 0.0,
            "duplicate_ts": 0,
            "label_counts": {"-1": 0, "0": 0, "1": 0},
            "nn_agree_active_pct": 0.0,
            "nn_agree_rest_pct": 0.0,
        }

    ts = [s[0] for s in samples]
    dts = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
    dup_ts = sum(1 for d in dts if d <= 0.0)
    pos_dts = [d for d in dts if d > 0.0]
    span = max(1e-3, ts[-1] - ts[0])
    eff_hz = len(samples) / span
    labelled = [s for s in samples if s[4] >= 0]
    lab_hz = len(labelled) / span
    dt_med_ms = _percentile(pos_dts, 0.5) * 1000.0
    dt_p95_ms = _percentile(pos_dts, 0.95) * 1000.0

    if eff_hz < 95.0:
        warnings.append(f"low sample rate {eff_hz:.0f} Hz (target ~125 Hz)")
    if dt_p95_ms > 18.0:
        warnings.append(f"jittery sampling (dt p95 = {dt_p95_ms:.1f} ms)")
    if dup_ts > 0:
        warnings.append(f"{dup_ts} duplicate timestamps")

    for pi, (key, _instr, _dur, rest_after, _tgt, _tr) in enumerate(PHASES):
        ph_s = [s for s in samples if s[3] == pi]
        if len(ph_s) < 30:
            warnings.append(f"{key}: too few samples ({len(ph_s)})")
            continue
        norm = [((s[1] - cx) / rx, (s[2] - cy) / ry) for s in ph_s]
        rs = [math.hypot(a, b) for a, b in norm]
        tail = norm[-max(1, len(norm) // 3):]
        tail_rs = [math.hypot(a, b) for a, b in tail]
        sr = _percentile(tail_rs, 0.5)

        if key in ("hold_up", "hold_down", "hold_left", "hold_right", "hold_diag") and sr < 0.75:
            warnings.append(f"{key}: settled r={sr:.2f} < 0.75 (full deflection not reached?)")
        if key == "hold_partial" and not (0.20 <= sr <= 0.80):
            warnings.append(f"hold_partial: settled r={sr:.2f} outside 0.20-0.80")
        if key == "slow_ease_hold" and max(rs) < 0.75:
            warnings.append(f"slow_ease_hold: peak r={max(rs):.2f} < 0.75 (push full up first)")
        if key.startswith("circles") and _percentile(rs, 0.5) < 0.65:
            warnings.append(f"{key}: median r={_percentile(rs, 0.5):.2f} < 0.65 (circles too small?)")
        if key == "strafe_taps":
            xs = [a for a, _b in norm]
            if (max(xs) - min(xs)) < 0.80:
                warnings.append(f"strafe_taps: X span {max(xs)-min(xs):.2f} < 0.80")
        if rest_after is not None:
            # Check tail stability rather than radius (damaged pots may rest at r=0.6-0.85!)
            t_tail = [s[0] for s in ph_s[-len(tail):]]
            spds = []
            for k in range(1, len(tail)):
                dt_k = t_tail[k] - t_tail[k - 1]
                if dt_k > 1e-4:
                    spds.append(math.hypot(tail[k][0] - tail[k - 1][0],
                                           tail[k][1] - tail[k - 1][1]) / dt_k)
            med_spd = _percentile(spds, 0.5)
            if med_spd > 0.35:
                warnings.append(f"{key}: still moving in tail (med speed {med_spd:.2f}/s)")
            if key.startswith("release_") and sr > 0.96 and (max(rs) - sr) < 0.03:
                warnings.append(f"{key}: stuck at rim r={sr:.2f} (not released?)")

    act = [s for s in samples if s[4] == 0]
    rst = [s for s in samples if s[4] == 1]
    nn_act_ok = (100.0 * sum(1 for s in act if s[5] <= 0.5) / len(act)) if act else 0.0
    nn_rst_ok = (100.0 * sum(1 for s in rst if s[5] > 0.5) / len(rst)) if rst else 0.0

    return {
        "warnings": warnings,
        "effective_hz": round(eff_hz, 1),
        "labelled_hz": round(lab_hz, 1),
        "dt_median_ms": round(dt_med_ms, 2),
        "dt_p95_ms": round(dt_p95_ms, 2),
        "duplicate_ts": dup_ts,
        "label_counts": {str(k): sum(1 for s in samples if s[4] == k)
                         for k in (-1, 0, 1)},
        "nn_agree_active_pct": round(nn_act_ok, 1),
        "nn_agree_rest_pct": round(nn_rst_ok, 1),
    }


def load_composite(path=COMPOSITE_PATH):
    """Load existing v3 composite dataset or return a fresh empty structure."""
    if path.exists():
        try:
            d = json.loads(path.read_text())
            if isinstance(d, dict) and isinstance(d.get("runs"), list):
                return d
        except Exception:
            pass
    return {
        "format": "v3_composite",
        "target_runs": TARGET_RUNS,
        "sample_columns": [
            "t", "lx", "ly", "phase", "label",
            "p_rest", "nn_lx", "nn_ly",
            "rx", "ry", "buttons", "packet",
        ],
        "runs": [],
    }


def save_composite(comp, path=COMPOSITE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    comp["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    comp["num_runs"] = len(comp["runs"])
    comp["total_samples"] = sum(len(r.get("samples", [])) for r in comp["runs"])
    path.write_text(json.dumps(comp))


def build_run_record(run_id, samples, fit, gate_version, quality):
    cx, cy, rx, ry, dz = fit
    return {
        "run_id": run_id,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dt_nominal": SAMPLE_DT,
        "format": "v3: [t,lx,ly,phase,label(-1 excluded),p_rest,nn_lx,nn_ly,rx,ry,buttons,packet]",
        "circle_fit": {
            "center_x": cx, "center_y": cy,
            "radius_x": rx, "radius_y": ry,
            "deadzone": dz,
        },
        "nn_weights_version": gate_version,
        "phases": [
            {"key": p[0], "instruction": p[1], "duration": p[2],
             "rest_after": p[3], "transition": p[5]}
            for p in PHASES
        ],
        "quality": quality,
        "samples": samples,
    }


class Sampler(threading.Thread):
    """True 125 Hz sampling thread using 1 ms Windows multimedia timer."""

    def __init__(self, app, pad_index, start_mono, gate, out_samples):
        super().__init__(daemon=True)
        self.app = app
        self.pad_index = pad_index
        self.start_mono = start_mono
        self.gate = gate
        self.out = out_samples
        self.stop_event = threading.Event()

    def run(self):
        # Request 1 ms sleep granularity on Windows so 8 ms (125 Hz) polling
        # doesn't alias to the 15.6 ms system tick.
        winmm = None
        try:
            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None

        try:
            reader = XboxReader()
            next_t = self.start_mono
            prev_t_rel = -1.0
            while not self.stop_event.is_set():
                now = time.monotonic()
                rem = next_t - now
                if rem > 0.0015:
                    self.stop_event.wait(rem - 0.001)
                    continue
                if rem > 0.0:
                    # Brief sub-ms spin to hit exact 8 ms cadence without burst.
                    while time.monotonic() < next_t:
                        if self.stop_event.is_set():
                            return
                    now = time.monotonic()
                t_rel = round(now - self.start_mono, 4)
                if t_rel >= TOTAL_SECS:
                    break
                if t_rel <= prev_t_rel:
                    next_t += SAMPLE_DT
                    continue
                state = reader.get_state(self.pad_index)
                if state is not None:
                    prev_t_rel = t_rel
                    phase_idx, label = phase_and_label(t_rel)
                    if self.gate is not None:
                        nnx, nny = self.gate.correct(state["lx"], state["ly"],
                                                      now=t_rel)
                        p_rest = self.gate.last_p_rest
                    else:
                        nnx = nny = 0.0
                        p_rest = 0.0
                    self.out.append([
                        t_rel,
                        round(state["lx"], 5),
                        round(state["ly"], 5),
                        phase_idx,
                        label,
                        round(p_rest, 3),
                        round(nnx, 4),
                        round(nny, 4),
                        round(state["rx"], 5),
                        round(state["ry"], 5),
                        int(state["buttons"]),
                        int(state["packet"]),
                    ])
                    self.app._latest_nn = (p_rest, nnx, nny)
                next_t += SAMPLE_DT
                if next_t < now - SAMPLE_DT:
                    next_t = now + SAMPLE_DT
        finally:
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass


class NNCaptureApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NN training capture - v3 (5-run composite)")
        self.geometry("780x650")
        self.minsize(740, 600)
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
        self.composite = load_composite()
        self.pending_run = None
        self.capturing = False
        self.sampler = None
        self.samples = []
        self.pad_index = None
        self._shown_phase = -1
        self.v_audio = tk.BooleanVar(value=True)
        self._build_ui()
        self._refresh_composite_label()
        self.after(POLL_MS, self._poll)

    def _build_ui(self):
        pad = ttk.Frame(self, padding=12)
        pad.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(pad, width=CANVAS, height=CANVAS, bg="#161616",
                                highlightthickness=1, highlightbackground="#444444")
        self.canvas.pack(side="left", anchor="n")
        right = ttk.Frame(pad)
        right.pack(side="right", fill="both", expand=True, padx=(14, 0))

        # Composite progress header
        top_row = ttk.Frame(right)
        top_row.pack(fill="x", pady=(0, 6))
        self.lbl_comp = ttk.Label(top_row, text="", font=("TkDefaultFont", 10, "bold"))
        self.lbl_comp.pack(side="left")
        ttk.Checkbutton(top_row, text="Audio cues", variable=self.v_audio).pack(side="right")

        self.lbl_status = ttk.Label(right, text="Status: starting...", wraplength=400)
        self.lbl_status.pack(anchor="w")

        # High-visibility color-coded phase banner
        self.lbl_phase = tk.Label(
            right, text="Ready for Run 1", wraplength=390, justify="left",
            font=("TkDefaultFont", 12, "bold"),
            bg="#263238", fg="#ffffff", padx=10, pady=8, anchor="w",
        )
        self.lbl_phase.pack(fill="x", pady=(8, 6))

        self.lbl_values = ttk.Label(right, text="", font=("Consolas", 10))
        self.lbl_values.pack(anchor="w")

        self.progress = ttk.Progressbar(right, maximum=TOTAL_SECS, value=0)
        self.progress.pack(fill="x", pady=(8, 10))

        self.btn_start = ttk.Button(
            right, text=f"Start Run ({TOTAL_SECS:.0f} s)", command=self._start_capture
        )
        self.btn_start.pack(fill="x", pady=(0, 5))

        review_row = ttk.Frame(right)
        review_row.pack(fill="x", pady=(0, 5))
        self.btn_keep = ttk.Button(
            review_row, text="Keep run (add to composite)",
            command=self._keep_pending_run, state="disabled",
        )
        self.btn_keep.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_discard = ttk.Button(
            review_row, text="Discard & redo",
            command=self._discard_pending_run, state="disabled",
        )
        self.btn_discard.pack(side="right", fill="x", expand=True, padx=(4, 0))

        util_row = ttk.Frame(right)
        util_row.pack(fill="x", pady=(0, 10))
        self.btn_abort = ttk.Button(
            util_row, text="Abort active run",
            command=self._abort_capture, state="disabled",
        )
        self.btn_abort.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_reset_comp = ttk.Button(
            util_row, text="Reset composite (0/5)",
            command=self._reset_composite,
        )
        self.btn_reset_comp.pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.lbl_report = ttk.Label(
            right, text="", wraplength=400, font=("Consolas", 9), foreground="#222222"
        )
        self.lbl_report.pack(anchor="w", pady=(0, 8))

        ttk.Label(
            right,
            text=(
                "Protocol (~67 s x 5 runs): boot hands-off, paired hold->release "
                "(up/down/left/right/diag with 4.5-5.5 s dwells), slow re-grab, "
                "partial hold, monotonic slow ease-back, micro-aim, strafe taps, "
                "CW/CCW circles, and final hands-off.\n\n"
                "Orange ring = target. Cyan = circle fit. Red = raw. Purple = NN.\n"
                "Saved to docs/data-sets/nn_dataset_composite.json (+ nn_dataset.json)."
            ),
            wraplength=400, foreground="#555555",
        ).pack(anchor="w")

    def _refresh_composite_label(self):
        n = len(self.composite.get("runs", []))
        tot = sum(len(r.get("samples", [])) for r in self.composite.get("runs", []))
        self.lbl_comp.config(
            text=f"Composite runs: {n} / {TARGET_RUNS}  ({tot:,} samples)"
        )
        if not self.capturing and self.pending_run is None:
            next_num = n + 1
            self.btn_start.config(
                text=f"Start Run #{next_num} ({TOTAL_SECS:.0f} s)"
                + (" [extra run]" if next_num > TARGET_RUNS else "")
            )

    def _set_status(self, text):
        self.lbl_status.config(text=f"Status: {text}")

    def _start_capture(self):
        if self.reader is None:
            messagebox.showwarning("No XInput", self._reader_error or "unavailable")
            return
        if self.pad_index is None:
            messagebox.showwarning("No controller",
                                   "No Xbox controller found - plug it in via USB first.")
            return
        if self.pending_run is not None:
            messagebox.showinfo("Review pending run",
                                "Click Keep or Discard on the finished run first.")
            return
        self.samples = []
        self._shown_phase = -1
        self.lbl_report.config(text="")
        gate = make_gate(self.fit)
        self._run_gate_version = gate.version if gate is not None else 0
        start = time.monotonic()
        self.sampler = Sampler(self, self.pad_index, start, gate, self.samples)
        self.capturing = True
        self.btn_start.config(state="disabled")
        self.btn_abort.config(state="normal")
        self.btn_reset_comp.config(state="disabled")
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
        self.btn_reset_comp.config(state="normal")
        self.progress.config(value=0)
        self.lbl_phase.config(text="Capture aborted", bg="#455a64")
        self._set_status("Capture aborted - nothing saved.")

    def _finish_capture(self):
        self.capturing = False
        if self.sampler is not None:
            self.sampler.join(timeout=2)
            self.sampler = None
        self.btn_abort.config(state="disabled")
        self.progress.config(value=TOTAL_SECS)

        quality = compute_quality_report(self.samples, self.fit)
        run_id = len(self.composite.get("runs", [])) + 1
        self.pending_run = build_run_record(
            run_id=run_id,
            samples=self.samples,
            fit=self.fit,
            gate_version=getattr(self, "_run_gate_version", 0),
            quality=quality,
        )
        self.btn_keep.config(state="normal")
        self.btn_discard.config(state="normal")

        lc = quality["label_counts"]
        warns = quality["warnings"]
        report_lines = [
            f"Run #{run_id}: {len(self.samples):,} samples | "
            f"{quality['effective_hz']:.1f} Hz (dt med {quality['dt_median_ms']:.1f} ms, "
            f"p95 {quality['dt_p95_ms']:.1f} ms, dup {quality['duplicate_ts']})",
            f"Labels: active={lc['0']:,}  rest={lc['1']:,}  excluded={lc['-1']:,} | "
            f"live NN agree: act {quality['nn_agree_active_pct']:.1f}%, rest {quality['nn_agree_rest_pct']:.1f}%",
        ]
        if warns:
            report_lines.append("Warnings: " + "; ".join(warns[:4]))
            self.lbl_phase.config(
                text=f"Run #{run_id} finished with {len(warns)} warning(s) - Keep or Redo?",
                bg="#e65100",
            )
        else:
            report_lines.append("Quality: CLEAN (0 warnings)")
            self.lbl_phase.config(
                text=f"Run #{run_id} CLEAN! Click 'Keep run' to add to composite.",
                bg="#2e7d32",
            )
        self.lbl_report.config(text="\n".join(report_lines))
        self._set_status("Review run quality above, then click Keep or Discard & redo.")
        if self.v_audio.get():
            _play_cue(is_release=True)

    def _keep_pending_run(self):
        if self.pending_run is None:
            return
        run = self.pending_run
        self.pending_run = None
        self.composite["runs"].append(run)
        try:
            save_composite(self.composite, COMPOSITE_PATH)
            DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            DATASET_PATH.write_text(json.dumps(run))
            n = len(self.composite["runs"])
            msg = f"Saved Run #{n} to docs/data-sets/nn_dataset_composite.json (+ nn_dataset.json)."
            if n >= TARGET_RUNS:
                msg += f" All {TARGET_RUNS} runs complete!"
        except Exception as e:
            msg = f"FAILED to save: {e}"
        self.btn_keep.config(state="disabled")
        self.btn_discard.config(state="disabled")
        self.btn_start.config(state="normal")
        self.btn_reset_comp.config(state="normal")
        self.progress.config(value=0)
        self._refresh_composite_label()
        self.lbl_phase.config(text=f"Run #{run['run_id']} saved!", bg="#1b5e20")
        self._set_status(msg)

    def _discard_pending_run(self):
        self.pending_run = None
        self.samples = []
        self.btn_keep.config(state="disabled")
        self.btn_discard.config(state="disabled")
        self.btn_start.config(state="normal")
        self.btn_reset_comp.config(state="normal")
        self.progress.config(value=0)
        self.lbl_report.config(text="")
        self._refresh_composite_label()
        self.lbl_phase.config(text="Run discarded - ready to redo", bg="#455a64")
        self._set_status("Discarded run. Click Start when ready to redo.")

    def _reset_composite(self):
        n = len(self.composite.get("runs", []))
        if n > 0 and not messagebox.askyesno(
            "Reset composite dataset?",
            f"Clear all {n} saved run(s) in nn_dataset_composite.json?",
        ):
            return
        self.composite = {
            "format": "v3_composite",
            "target_runs": TARGET_RUNS,
            "sample_columns": [
                "t", "lx", "ly", "phase", "label",
                "p_rest", "nn_lx", "nn_ly",
                "rx", "ry", "buttons", "packet",
            ],
            "runs": [],
        }
        try:
            save_composite(self.composite, COMPOSITE_PATH)
        except Exception:
            pass
        self.lbl_report.config(text="")
        self._refresh_composite_label()
        self.lbl_phase.config(text="Composite cleared - ready for Run 1", bg="#263238")
        self._set_status("Composite reset to 0 runs.")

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

        if not self.capturing and raw is not None and self.preview_gate is not None:
            self._preview_out = self.preview_gate.correct(
                raw["lx"], raw["ly"], now=time.monotonic())
            self._latest_nn = (self.preview_gate.last_p_rest,
                               self._preview_out[0], self._preview_out[1])
        self._draw(raw)

        if raw is not None:
            p_rest, nnx, nny = self._latest_nn
            self.lbl_values.config(
                text=f"pad {self.pad_index}  LX {raw['lx']:+.4f}  LY {raw['ly']:+.4f}  "
                     f"pkt {raw['packet']}  n={len(self.samples)}\n"
                     f"NN v{self.preview_gate.version if self.preview_gate else '?'}: "
                     f"p_rest={p_rest:.2f}  out=({nnx:+.2f},{nny:+.2f})"
            )

        if self.capturing:
            if self.sampler is None or not self.sampler.is_alive():
                self._finish_capture()
            else:
                elapsed_total = time.monotonic() - self.sampler.start_mono
                idx, _lab = phase_and_label(elapsed_total)
                key, instr, _d, rest_after, _t, trans_s = PHASES[idx]
                in_transition = (elapsed_total - PHASE_STARTS[idx]) < trans_s
                if idx != self._shown_phase:
                    self._shown_phase = idx
                    if self.v_audio.get():
                        _play_cue(is_release=(rest_after is not None))
                bg = ("#546e7a" if in_transition
                      else ("#c62828" if rest_after is not None else "#1565c0"))
                self.lbl_phase.config(
                    text=f"Phase {idx + 1}/{len(PHASES)}: {instr}", bg=bg
                )
                self._set_status(
                    f"Phase {idx + 1}/{len(PHASES)} ({key})"
                    + (" [transition -1]" if in_transition
                       else f" — {max(0.0, TOTAL_SECS - elapsed_total):.0f} s left")
                )
                self.progress.config(value=min(TOTAL_SECS, elapsed_total))
        elif self.pending_run is None:
            if raw is None:
                self._set_status("No Xbox controller found - plug it in via USB.")
            elif len(slots) > 1:
                self._set_status(
                    f"{len(slots)} pads present (slots {slots}) - stop main app for clean capture."
                )
            else:
                self._set_status("Ready. Click Start Run, then follow the color-coded prompts.")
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


def main():
    NNCaptureApp().mainloop()


if __name__ == "__main__":
    main()

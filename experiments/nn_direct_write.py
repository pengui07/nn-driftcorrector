"""Direct weight writing for the temporal rest/hold gate, from real capture.

Loads nn_dataset.json + circle fit from config.json, analyses per-phase
behaviour, then hand-tests candidate weight sets (no gradient training)
on steady-state segments (last part of each phase, where intent labels
are unambiguous). Exports nn_weights.json for the chosen weights.

Features (ellipse-normalised point sequence, must match runtime):
  f0 r                  normalised radius now
  f1 peak_r             peak radius (3 s window, or since-centre variant)
  f2 inward_recent     max inward-speed EWMA over the recent window
  f3 still_time         seconds sitting within 0.01 of a still reference
  f4 inward_ewma        EWMA (50 ms) of inward radial speed
  f5 outward_ewma       EWMA of outward radial speed
Network: 6 tanh template units -> 2 tanh AND units -> sigmoid rest prob.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from correction import CircleCorrector  # noqa: E402

data = json.loads((ROOT / "nn_dataset.json").read_text())
cfg = json.loads((ROOT / "config.json").read_text())
cx, cy = cfg["circle_center_x"], cfg["circle_center_y"]
rx, ry = cfg["circle_radius_x"], cfg["circle_radius_y"]
print(f"circle fit: centre ({cx:+.3f},{cy:+.3f}) radii ({rx:.3f},{ry:.3f}) mode={cfg.get('mode')}")

S = np.array(data["samples"], dtype=float)
t = S[:, 0]; raw = S[:, 1:3]
P = np.column_stack([(raw[:, 0] - cx) / rx, (raw[:, 1] - cy) / ry])
phase = S[:, 3].astype(int); label = S[:, 4].astype(int)
phases = data["phases"]
print(f"samples={len(S)} span={t[-1]:.1f}s median_dt={np.median(np.diff(t))*1000:.0f}ms")

# ---------- per-phase analysis ----------
print("\n=== per-phase behaviour (normalised) ===")
for pi, ph in enumerate(phases):
    m = phase == pi
    if not m.any():
        continue
    idx = np.where(m)[0]
    r = np.hypot(P[m, 0], P[m, 1])
    rv = np.diff(r) / np.diff(t[idx])
    inw = np.maximum(0, -rv) if len(rv) else np.array([0.0])
    last = P[idx][t[idx] >= t[idx][-1] - 1.0]
    settled_r = float(np.hypot(*np.median(last, axis=0)))
    print(f"{ph['key']:16s} r_med={np.median(r):.2f} r_peak={r.max():.2f} "
          f"inw_spike_max={inw.max():.1f}/s settled_r={settled_r:.2f} "
          f"peak-settled={r.max()-settled_r:+.2f}")

# ---------- features ----------
# Event-aligned labels for release/hands-off phases: prompt appears
# before the user acts, so phase-elapsed labels are misaligned by
# reaction+flick time. Relabel rest to start 0.25 s after the point
# actually settles (within 0.03 of its final median, sustained 0.25 s).
label_ev = label.copy()
print("\n=== release stop alignment ===")
for pi in (4, 5, 6, 10):
    idx = np.where(phase == pi)[0]
    if not len(idx):
        continue
    settled = np.median(P[idx][t[idx] >= t[idx][-1] - 1.0], axis=0)
    stop_i = None
    for j in idx:
        if t[j] > t[idx][-1] - 0.3:
            break
        window = P[(t >= t[j]) & (t < t[j] + 0.25)]
        if len(window) and np.max(np.hypot(window[:, 0] - settled[0],
                                           window[:, 1] - settled[1])) < 0.03:
            stop_i = j
            break
    key = phases[pi]["key"]
    if stop_i is None:
        print(f"{key}: no sustained settle detected in phase")
        continue
    rest_from = t[stop_i] + 0.25
    label_ev[idx] = (t[idx] >= rest_from).astype(int)
    print(f"{key}: settled ({settled[0]:+.2f},{settled[1]:+.2f}) stop at "
          f"phase t={t[stop_i]-t[idx[0]]:.2f}s, rest label from "
          f"{rest_from - t[idx[0]]:.2f}s (was {phases[pi]['rest_after']}s)")

def build_feature_parts(P, t):
    n = len(P)
    r = np.hypot(P[:, 0], P[:, 1])
    still = np.zeros(n); inw_ewma = np.zeros(n); out_ewma = np.zeros(n)
    still_speed = np.zeros(n)
    ref = P[0].copy(); since = t[0]; ie = oe = 0.0
    peak_center = np.zeros(n); pk = r[0]
    spd_ewma = 0.0; slow_since = t[0]
    for i in range(n):
        if i > 0:
            dt = max(1e-3, t[i] - t[i - 1])
            alpha = 1.0 - math.exp(-dt / 0.05)
            rv = (r[i] - r[i - 1]) / dt
            ie += alpha * (max(0.0, -rv) - ie)
            oe += alpha * (max(0.0, rv) - oe)
            spd = np.hypot(*(P[i] - P[i - 1])) / dt
            spd_ewma += (1.0 - math.exp(-dt / 0.10)) * (spd - spd_ewma)
            if spd_ewma > 0.08:
                slow_since = t[i]
            if np.hypot(*(P[i] - ref)) > 0.01:
                ref = P[i].copy(); since = t[i]
        inw_ewma[i] = ie; out_ewma[i] = oe
        still[i] = t[i] - since
        still_speed[i] = t[i] - slow_since
        pk = r[i] if r[i] < 0.10 else max(pk, r[i])
        peak_center[i] = pk
    def window_max(vals, secs):
        out = np.zeros(n)
        for i in range(n):
            out[i] = vals[(t >= t[i] - secs) & (t <= t[i])].max()
        return out
    peak3 = window_max(r, 3.0)
    inw_075 = window_max(inw_ewma, 0.75)
    inw_3s = window_max(inw_ewma, 3.0)
    return (r, peak3, peak_center, still, still_speed, inw_ewma,
            out_ewma, inw_075, inw_3s)

(r, peak3, peak_center, still, still_speed, inw_ewma, out_ewma,
 inw_075, inw_3s) = build_feature_parts(P, t)

def make_F(peak, inw_recent, still_col=None):
    return np.column_stack([r, peak, inw_recent,
                            still if still_col is None else still_col,
                            inw_ewma, out_ewma])

# ---------- steady-state mask ----------
steady = np.ones(len(S), dtype=bool)
chg = np.where(np.diff(label_ev) != 0)[0] + 1
for c in chg:
    steady &= ~((t >= t[c]) & (t < t[c] + 0.3))
for pi in range(len(phases)):
    idx = np.where(phase == pi)[0]
    if len(idx):
        steady &= ~((phase == pi) & (t < t[idx[0]] + 1.0))
steady &= label_ev >= 0  # exclude v2 transition samples (label -1)

def metrics(pred_rest):
    m = steady
    err = float(np.mean(pred_rest[m] != label_ev[m].astype(bool)))
    fr = int(np.sum(pred_rest[m] & (label_ev[m] == 0)))
    mr = int(np.sum(~pred_rest[m] & (label_ev[m] == 1)))
    return err, fr, mr

# ---------- hand-written weight candidates ----------
def base_weights():
    W1 = np.zeros((6, 6)); b1 = np.array([-0.24, -2.4, -1.2, 5.4, 3.5, -6.25])
    W1[0, 0] = -4.0; W1[0, 1] = 4.0
    W1[1, 2] = 3.0
    W1[2, 3] = 8.0
    W1[3, 0] = -6.0
    W1[4, 0] = -10.0
    W1[5, 3] = 2.5
    W2 = np.array([[3.0, 0.0], [3.0, 0.0], [3.0, 0.0], [1.5, 0.0],
                   [0.0, 3.0], [0.0, 3.0]])
    b2 = np.array([-7.0, -4.5])
    W3 = np.array([5.0, 4.0]); b3 = 4.0
    return W1, b1, W2, b2, W3, b3

def nn_prob(F, weights):
    W1, b1, W2, b2, W3, b3 = weights
    h = np.tanh(F @ W1.T + b1)
    g = np.tanh(h @ W2 + b2)
    return 1.0 / (1.0 + np.exp(-(g @ W3 + b3)))

def variant(**kw):
    W1, b1, W2, b2, W3, b3 = [x.copy() if hasattr(x, "copy") else x
                              for x in base_weights()]
    if "h1_bias" in kw: b1[0] = kw["h1_bias"]
    if "h2_bias" in kw: b1[1] = kw["h2_bias"]
    if "h3_bias" in kw: b1[2] = kw["h3_bias"]
    if "g1_bias" in kw: b2[0] = kw["g1_bias"]
    return W1, b1, W2, b2, W3, b3

F_3s = make_F(peak3, inw_3s)
F_075 = make_F(peak3, inw_075)
F_pc075 = make_F(peak_center, inw_075)
F_pc3 = make_F(peak_center, inw_3s)

candidates = [
    ("v1 peak3/inw3s orig", F_3s, variant()),
    ("v2 peak3/inw0.75 orig", F_075, variant()),
    ("v3 v2 + h2 bias -3.5", F_075, variant(h2_bias=-3.5)),
    ("v4 v2 + h1 bias -0.5", F_075, variant(h1_bias=-0.5)),
    ("v5 peakcentre/inw0.75 orig", F_pc075, variant()),
    ("v6 v5 + h2 -3.5 + h1 -0.5", F_pc075, variant(h2_bias=-3.5, h1_bias=-0.5)),
    ("v7 v3 + h3 bias -2.0", F_075, variant(h2_bias=-3.5, h3_bias=-2.0)),
    ("v8 peakcentre/inw3s orig", F_pc3, variant()),
    ("v9 v5 + speed-still", make_F(peak_center, inw_075, still_speed), variant()),
    ("v10 v9 + h3 bias -2.0", make_F(peak_center, inw_075, still_speed),
     variant(h3_bias=-2.0)),
    ("v11 v9 + h2 -3.5", make_F(peak_center, inw_075, still_speed),
     variant(h2_bias=-3.5)),
    ("v12 pc/inw3s + speed-still", make_F(peak_center, inw_3s, still_speed),
     variant()),
    ("v13 v12 + h3 bias -2.0", make_F(peak_center, inw_3s, still_speed),
     variant(h3_bias=-2.0)),
]

print("\n=== candidate hand-written weight sets (steady segments) ===")
results = []
for name, F, w in candidates:
    err, fr, mr = metrics(nn_prob(F, w) > 0.5)
    results.append((fr, err, name, mr))
    print(f"{name:28s} err={err*100:5.2f}%  false-rest={fr:4d}  missed-rest={mr:4d}")

# analytic baseline on steady segments
cc = CircleCorrector(center_x=cx, center_y=cy, radius_x=rx, radius_y=ry,
                     deadzone=cfg.get("circle_deadzone", 0.10),
                     settle_secs=cfg.get("adaptive_settle_secs", 0.8))
an = np.empty(len(S), dtype=bool)
for i in range(len(S)):
    cc.correct(float(raw[i, 0]), float(raw[i, 1]), now=float(t[i]))
    an[i] = cc._rest
err, fr, mr = metrics(an)
print(f"{'analytic (current app)':28s} err={err*100:5.2f}%  false-rest={fr:4d}  missed-rest={mr:4d}")

best = sorted(results)[0]
print(f"\nbest by (false-rest, error): {best[2]}  false-rest={best[0]} err={best[1]*100:.2f}%")

# Per-phase breakdown for the lowest-error candidate and analytic.
def report_phases(pred_rest, name):
    print(f"\n{name}: per-phase (steady, aligned labels)")
    for pi, ph in enumerate(phases):
        mm = steady & (phase == pi)
        if not mm.any():
            continue
        e = float(np.mean(pred_rest[mm] != label_ev[mm].astype(bool)))
        fr = int(np.sum(pred_rest[mm] & (label_ev[mm] == 0)))
        mr = int(np.sum(~pred_rest[mm] & (label_ev[mm] == 1)))
        print(f"  {ph['key']:16s} err={e*100:5.1f}% false-rest={fr:4d} missed-rest={mr:4d} (n={int(mm.sum())})")

best_err = min(results, key=lambda x: x[1])
cand_map = {c[0]: c for c in candidates}
_bname, _bF, _bw = cand_map[best_err[2]]
report_phases(nn_prob(_bF, _bw) > 0.5, f"best NN by error ({best_err[2]})")
report_phases(an, "analytic")

# ---------- export chosen direct-written weights (v13) ----------
FW1, Fb1, FW2, Fb2, FW3, Fb3 = variant(h3_bias=-2.0)
F_final = make_F(peak_center, inw_3s, still_speed)
ferr, ffr, fmr = metrics(nn_prob(F_final, (FW1, Fb1, FW2, Fb2, FW3, Fb3)) > 0.5)
export = {
    "kind": "temporal_rest_gate_mlp",
    "version": 1,
    "features": ["r", "peak_since_center", "inward_recent_max_3s",
                 "still_speed_time", "inward_ewma_50ms", "outward_ewma_50ms"],
    "feature_spec": {
        "normalisation": "nx=(lx-cx)/rx, ny=(ly-cy)/ry using config circle fit",
        "peak_since_center": "reset to r when r<0.10 else max(peak, r)",
        "inward_ewma": "alpha=1-exp(-dt/0.05) on max(0,-dr/dt)",
        "inward_recent_max_3s": "max inward_ewma over trailing 3 s",
        "still_speed_time": "seconds since 2D-speed EWMA (tau 0.10 s) exceeded 0.08/s",
    },
    "W1": FW1.tolist(), "b1": Fb1.tolist(),
    "W2": FW2.tolist(), "b2": Fb2.tolist(),
    "W3": FW3.tolist(), "b3": float(Fb3),
    "metrics_on_capture": {
        "steady_aligned_error_pct": round(ferr * 100, 2),
        "false_rest_samples": ffr, "missed_rest_samples": fmr,
        "note": "same capture used for hand design; needs a second capture to validate",
    },
}
(ROOT / "nn_weights.json").write_text(json.dumps(export, indent=2))
print(f"\nexported nn_weights.json (v13): err={ferr*100:.2f}% "
      f"false-rest={ffr} missed-rest={fmr}")

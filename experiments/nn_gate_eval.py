"""Evaluate FROZEN nn_weights.json (no tuning) on captured datasets.

Usage:
  py -3.14 experiments\\nn_gate_eval.py

Scores the exported hand-written gate weights on nn_dataset_v1.json
(the capture they were designed on) and nn_dataset.json (a later
validation capture), steady segments + event-aligned labels only,
against the analytic CircleCorrector baseline. Feature computation
mirrors experiments/nn_direct_write.py exactly.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from correction import CircleCorrector  # noqa: E402

cfg = json.loads((ROOT / "config.json").read_text())
weights = json.loads((ROOT / "nn_weights.json").read_text())
cx, cy = cfg["circle_center_x"], cfg["circle_center_y"]
rx, ry = cfg["circle_radius_x"], cfg["circle_radius_y"]
W1 = np.array(weights["W1"]); b1 = np.array(weights["b1"])
W2 = np.array(weights["W2"]); b2 = np.array(weights["b2"])
W3 = np.array(weights["W3"]); b3 = float(weights["b3"])


def aligned_labels(P, t, phase, label, phases):
    lab = label.copy()
    for pi in (4, 5, 6, 10):
        idx = np.where(phase == pi)[0]
        if not len(idx):
            continue
        settled = np.median(P[idx][t[idx] >= t[idx][-1] - 1.0], axis=0)
        for j in idx:
            if t[j] > t[idx][-1] - 0.3:
                break
            window = P[(t >= t[j]) & (t < t[j] + 0.25)]
            if len(window) and np.max(np.hypot(window[:, 0] - settled[0],
                                               window[:, 1] - settled[1])) < 0.03:
                lab[idx] = (t[idx] >= t[j] + 0.25).astype(int)
                break
    return lab


def features(P, t):
    n = len(P)
    r = np.hypot(P[:, 0], P[:, 1])
    inw_ewma = np.zeros(n); out_ewma = np.zeros(n); still_speed = np.zeros(n)
    peak_center = np.zeros(n); pk = r[0]
    ie = oe = 0.0; spd_ewma = 0.0; slow_since = t[0]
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
        inw_ewma[i] = ie; out_ewma[i] = oe
        still_speed[i] = t[i] - slow_since
        pk = r[i] if r[i] < 0.10 else max(pk, r[i])
        peak_center[i] = pk
    inw_recent = np.array([inw_ewma[(t >= t[i] - 3.0) & (t <= t[i])].max()
                           for i in range(n)])
    return np.column_stack([r, peak_center, inw_recent, still_speed,
                            inw_ewma, out_ewma])


def evaluate(path, title):
    data = json.loads(Path(path).read_text())
    S = np.array(data["samples"], dtype=float)
    t = S[:, 0]; raw = S[:, 1:3]
    P = np.column_stack([(raw[:, 0] - cx) / rx, (raw[:, 1] - cy) / ry])
    phase = S[:, 3].astype(int)
    label = aligned_labels(P, t, phase, S[:, 4].astype(int), data["phases"])
    F = features(P, t)
    h = np.tanh(F @ W1.T + b1)
    g = np.tanh(h @ W2 + b2)
    p = 1.0 / (1.0 + np.exp(-(g @ W3 + b3)))
    cc = CircleCorrector(center_x=cx, center_y=cy, radius_x=rx, radius_y=ry,
                         deadzone=cfg.get("circle_deadzone", 0.10),
                         settle_secs=cfg.get("adaptive_settle_secs", 0.8))
    an = np.empty(len(S), dtype=bool)
    for i in range(len(S)):
        cc.correct(float(raw[i, 0]), float(raw[i, 1]), now=float(t[i]))
        an[i] = cc._rest
    steady = np.ones(len(S), dtype=bool)
    for c in (np.where(np.diff(label) != 0)[0] + 1):
        steady &= ~((t >= t[c]) & (t < t[c] + 0.3))
    for pi in range(len(data["phases"])):
        idx = np.where(phase == pi)[0]
        if len(idx):
            steady &= ~((phase == pi) & (t < t[idx[0]] + 1.0))
    steady &= label >= 0  # exclude v2 transition samples (label -1)

    def line(pred, name):
        m = steady
        err = float(np.mean(pred[m] != label[m].astype(bool)))
        fr = int(np.sum(pred[m] & (label[m] == 0)))
        mr = int(np.sum(~pred[m] & (label[m] == 1)))
        print(f"  {name:28s} err={err*100:5.2f}% false-rest={fr:4d} missed-rest={mr:4d}")
        return err, fr, mr

    print(f"\n{title} ({path.name}, {len(S)} samples, captured {data.get('when')})")
    line(p > 0.5, "frozen NN gate weights")
    line(an, "analytic (current app)")
    # per-phase for NN
    for pi, ph in enumerate(data["phases"]):
        mm = steady & (phase == pi)
        if mm.any():
            e = float(np.mean((p[mm] > 0.5) != label[mm].astype(bool)))
            print(f"    {ph['key']:16s} NN err={e*100:5.1f}% (n={int(mm.sum())})")


v1 = ROOT / "nn_dataset_v1.json"
v2 = ROOT / "nn_dataset.json"
if v1.exists():
    evaluate(v1, "capture 1 (design data)")
if v2.exists():
    same = v1.exists() and v1.read_bytes() == v2.read_bytes()
    evaluate(v2, "capture 2 (validation)" + (" -- identical file to capture 1!" if same else ""))

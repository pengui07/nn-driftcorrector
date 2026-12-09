"""Evaluate FROZEN nn_weights.json (no tuning) on captured datasets.

Usage:
  py -3.14 experiments\\nn_gate_eval.py

Scores the exported gate weights via the actual runtime `NNGateCorrector`
from `nn-app/nn_gate.py` (single source of truth) across all captured
datasets (`nn_dataset_v1.json`, `nn_dataset_v2.json`, `nn_dataset.json`),
steady segments + event-aligned labels, against the analytic
CircleCorrector baseline.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "nn-app"))
from correction import CircleCorrector  # noqa: E402
from nn_gate import NNGateCorrector  # noqa: E402

cfg = json.loads((ROOT / "config.json").read_text())
WEIGHTS_PATH = ROOT / "nn-app" / "nn_weights.json"
cx, cy = cfg["circle_center_x"], cfg["circle_center_y"]
rx, ry = cfg["circle_radius_x"], cfg["circle_radius_y"]
dz = cfg.get("circle_deadzone", 0.10)


def aligned_labels(P, t, phase, label):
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


def evaluate(path, title):
    data = json.loads(Path(path).read_text())
    S = np.array(data["samples"], dtype=float)
    t = S[:, 0]
    raw = S[:, 1:3]
    P = np.column_stack([(raw[:, 0] - cx) / rx, (raw[:, 1] - cy) / ry])
    phase = S[:, 3].astype(int)
    label = aligned_labels(P, t, phase, S[:, 4].astype(int))

    gate = NNGateCorrector.from_weights_file(
        WEIGHTS_PATH, center_x=cx, center_y=cy,
        radius_x=rx, radius_y=ry, deadzone=dz)
    assert gate is not None, f"Failed to load {WEIGHTS_PATH}"
    p = np.empty(len(S), dtype=float)
    for i in range(len(S)):
        gate.correct(float(raw[i, 0]), float(raw[i, 1]), now=float(t[i]))
        p[i] = gate.last_p_rest

    cc = CircleCorrector(center_x=cx, center_y=cy, radius_x=rx, radius_y=ry,
                         deadzone=dz,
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
        print(f"  {name:28s} err={err*100:5.2f}% false-rest={fr:4d} missed-rest={mr:4d} (n={int(m.sum())})")
        return err, fr, mr, int(m.sum())

    print(f"\n{title} ({path.name}, {len(S)} samples, captured {data.get('when')})")
    nn_res = line(p > 0.5, f"NN gate v{gate.version}")
    an_res = line(an, "analytic (current app)")
    for pi, ph in enumerate(data["phases"]):
        mm = steady & (phase == pi)
        if mm.any():
            e = float(np.mean((p[mm] > 0.5) != label[mm].astype(bool)))
            if e > 0:
                fr = int(np.sum((p[mm] > 0.5) & (label[mm] == 0)))
                mr = int(np.sum((p[mm] <= 0.5) & (label[mm] == 1)))
                print(f"    {ph['key']:16s} NN err={e*100:5.1f}% (fr={fr}, mr={mr}, n={int(mm.sum())})")
    return nn_res, an_res


totals = {"nn_err": 0, "an_err": 0, "nn_fr": 0, "an_fr": 0, "nn_mr": 0, "an_mr": 0, "n": 0}
for fname, title in (
    ("nn_dataset_v1.json", "capture 1 (31 Hz)"),
    ("nn_dataset_v2.json", "capture 2 (31 Hz)"),
    ("nn_dataset.json", "capture 3 (125 Hz)"),
):
    path = ROOT / fname
    if path.exists():
        nn_r, an_r = evaluate(path, title)
        totals["nn_err"] += nn_r[1] + nn_r[2]
        totals["an_err"] += an_r[1] + an_r[2]
        totals["nn_fr"] += nn_r[1]
        totals["an_fr"] += an_r[1]
        totals["nn_mr"] += nn_r[2]
        totals["an_mr"] += an_r[2]
        totals["n"] += nn_r[3]

if totals["n"] > 0:
    print(f"\nPooled across all captures (n={totals['n']} steady samples):")
    print(f"  {'NN gate':28s} err={totals['nn_err']/totals['n']*100:5.2f}% "
          f"false-rest={totals['nn_fr']:4d} missed-rest={totals['nn_mr']:4d}")
    print(f"  {'analytic (current app)':28s} err={totals['an_err']/totals['n']*100:5.2f}% "
          f"false-rest={totals['an_fr']:4d} missed-rest={totals['an_mr']:4d}")

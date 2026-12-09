"""Evaluate FROZEN nn_weights.json (no tuning) on captured datasets.

Usage:
  py -3.14 experiments\\nn_gate_eval.py

Scores the exported gate weights via the actual runtime `NNGateCorrector`
from `nn-app/nn_gate.py` (single source of truth) across all captured
datasets (`nn_dataset_v1.json`, `nn_dataset_v2.json`, `nn_dataset.json`),
against the analytic CircleCorrector baseline.

Reports both:
  * physical-stop aligned error (`+50 ms` after physical stop) + hold-phase
    false rests + median release-to-rest latency (ms)
  * legacy `+250 ms` aligned error for comparison with earlier runs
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
HOLD_PHASES = {0, 1, 2, 3, 7, 8, 9}
REL_PHASES = (4, 5, 6, 10)


def aligned_labels(P, t, phase, label, settle_delay=0.25):
    lab = label.copy()
    stop_times = {}
    for pi in REL_PHASES:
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
                stop_times[pi] = float(t[j])
                lab[idx] = (t[idx] >= t[j] + settle_delay).astype(int)
                break
    return lab, stop_times


def median_reset_latency_ms(pred, t, phase, stop_times):
    lats = []
    for pi, ts in stop_times.items():
        idx = np.where((phase == pi) & (t >= ts) & pred)[0]
        if len(idx):
            lats.append((float(t[idx[0]]) - ts) * 1000.0)
    return float(np.median(lats)) if lats else float("nan")


def evaluate(path, title):
    data = json.loads(Path(path).read_text())
    S = np.array(data["samples"], dtype=float)
    t = S[:, 0]
    raw = S[:, 1:3]
    P = np.column_stack([(raw[:, 0] - cx) / rx, (raw[:, 1] - cy) / ry])
    phase = S[:, 3].astype(int)
    raw_lab = S[:, 4].astype(int)
    lab25, stops = aligned_labels(P, t, phase, raw_lab, 0.25)
    lab05, _ = aligned_labels(P, t, phase, raw_lab, 0.05)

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
    for c in (np.where(np.diff(lab25) != 0)[0] + 1):
        steady &= ~((t >= t[c]) & (t < t[c] + 0.3))
    for pi in range(len(data["phases"])):
        idx = np.where(phase == pi)[0]
        if len(idx):
            steady &= ~((phase == pi) & (t < t[idx[0]] + 1.0))
    steady &= lab25 >= 0
    m_hold = steady & np.isin(phase, list(HOLD_PHASES))

    def line(pred, name):
        m = steady
        e05 = float(np.mean(pred[m] != lab05[m].astype(bool)))
        e25 = float(np.mean(pred[m] != lab25[m].astype(bool)))
        hfr = int(np.sum(pred[m_hold]))
        mr05 = int(np.sum(~pred[m] & (lab05[m] == 1)))
        lat = median_reset_latency_ms(pred, t, phase, stops)
        print(f"  {name:24s} e05={e05*100:5.2f}% holdFR={hfr:3d} mr05={mr05:3d} "
              f"med_reset={lat:4.0f}ms | legacy_e25={e25*100:5.2f}%")
        return (int(np.sum(pred[m] != lab05[m].astype(bool))),
                hfr, mr05, int(m.sum()), lat)

    print(f"\n{title} ({path.name}, {len(S)} samples, captured {data.get('when')})")
    nn_res = line(p > 0.5, f"NN gate v{gate.version}")
    an_res = line(an, "analytic (current app)")
    return nn_res, an_res


totals = {"nn_err": 0, "an_err": 0, "nn_hfr": 0, "an_hfr": 0,
          "nn_mr": 0, "an_mr": 0, "n": 0, "nn_lats": [], "an_lats": []}
for fname, title in (
    ("nn_dataset_v1.json", "capture 1 (31 Hz)"),
    ("nn_dataset_v2.json", "capture 2 (31 Hz)"),
    ("nn_dataset.json", "capture 3 (125 Hz)"),
):
    path = ROOT / fname
    if path.exists():
        nn_r, an_r = evaluate(path, title)
        totals["nn_err"] += nn_r[0]
        totals["an_err"] += an_r[0]
        totals["nn_hfr"] += nn_r[1]
        totals["an_hfr"] += an_r[1]
        totals["nn_mr"] += nn_r[2]
        totals["an_mr"] += an_r[2]
        totals["n"] += nn_r[3]
        totals["nn_lats"].append(nn_r[4])
        totals["an_lats"].append(an_r[4])

if totals["n"] > 0:
    print(f"\nPooled across all captures (n={totals['n']} steady samples, physical-stop +50 ms):")
    print(f"  {'NN gate':24s} e05={totals['nn_err']/totals['n']*100:5.2f}% "
          f"holdFR={totals['nn_hfr']:3d} mr05={totals['nn_mr']:3d} "
          f"med_reset={float(np.nanmedian(totals['nn_lats'])):4.0f}ms")
    print(f"  {'analytic (current app)':24s} e05={totals['an_err']/totals['n']*100:5.2f}% "
          f"holdFR={totals['an_hfr']:3d} mr05={totals['an_mr']:3d} "
          f"med_reset={float(np.nanmedian(totals['an_lats'])):4.0f}ms")

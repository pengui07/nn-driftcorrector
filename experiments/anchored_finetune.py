"""Anchored fine-tuning test for the temporal gate network.

Initialise from the hand-written weights (nn_weights.json), fine-tune
on capture 1 with loss = BCE + lambda * mean((w - w_anchor)^2),
evaluate frozen-style on capture 2 (steady, event-aligned labels).
Compare lambda=0 (free fine-tuning) vs anchored variants.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from correction import CircleCorrector  # noqa: E402,F401  (parity reference)

cfg = json.loads((ROOT / "config.json").read_text())
cx, cy = cfg["circle_center_x"], cfg["circle_center_y"]
rx, ry = cfg["circle_radius_x"], cfg["circle_radius_y"]
W0 = json.loads((ROOT / "nn_weights.json").read_text())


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


def load_dataset(path):
    data = json.loads(Path(path).read_text())
    S = np.array(data["samples"], dtype=float)
    t = S[:, 0]; raw = S[:, 1:3]
    P = np.column_stack([(raw[:, 0] - cx) / rx, (raw[:, 1] - cy) / ry])
    phase = S[:, 3].astype(int)
    lab = aligned_labels(P, t, phase, S[:, 4].astype(int))
    F = features(P, t)
    steady = np.ones(len(S), dtype=bool)
    for c in (np.where(np.diff(lab) != 0)[0] + 1):
        steady &= ~((t >= t[c]) & (t < t[c] + 0.3))
    for pi in range(len(data["phases"])):
        idx = np.where(phase == pi)[0]
        if len(idx):
            steady &= ~((phase == pi) & (t < t[idx[0]] + 1.0))
    grace = np.ones(len(S), dtype=bool)
    for c in (np.where(np.diff(lab) != 0)[0] + 1):
        grace &= ~((t >= t[c]) & (t < t[c] + 0.3))
    steady &= lab >= 0  # exclude v2 transition samples (label -1)
    grace &= lab >= 0
    return F, lab, steady, grace


def init_params():
    return [np.array(W0["W1"], dtype=float), np.array(W0["b1"], dtype=float),
            np.array(W0["W2"], dtype=float), np.array(W0["b2"], dtype=float),
            np.array(W0["W3"], dtype=float), np.array([W0["b3"]], dtype=float)]


def predict(F, params):
    W1, b1, W2, b2, W3, b3 = params
    h = np.tanh(F @ W1.T + b1)
    g = np.tanh(h @ W2 + b2)
    logit = g @ W3 + b3[0]
    return 1.0 / (1.0 + np.exp(-logit))


def metrics(F, lab, steady, params):
    pred = predict(F, params) > 0.5
    m = steady
    err = float(np.mean(pred[m] != lab[m].astype(bool)))
    fr = int(np.sum(pred[m] & (lab[m] == 0)))
    mr = int(np.sum(~pred[m] & (lab[m] == 1)))
    return err, fr, mr


def train(Ftr, ytr, lam, anchor_biases=True, epochs=400, lr=0.005):
    params = init_params()
    anchor = [p.copy() for p in params]
    npar = sum(p.size for p in params)
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    N = len(Ftr)
    y = ytr.astype(float)
    for ep in range(1, epochs + 1):
        W1, b1, W2, b2, W3, b3 = params
        h = np.tanh(Ftr @ W1.T + b1)
        g = np.tanh(h @ W2 + b2)
        logit = g @ W3 + b3[0]
        p = 1.0 / (1.0 + np.exp(-logit))
        dlogit = ((p - y) / N)[:, None]          # (N,1)
        gW3 = (g * dlogit).sum(axis=0); gb3 = np.array([dlogit.sum()])
        dg = (dlogit * W3[None, :]) * (1 - g ** 2)
        gW2 = h.T @ dg; gb2 = dg.sum(axis=0)
        dh = (dg @ W2.T) * (1 - h ** 2)
        gW1 = dh.T @ Ftr; gb1 = dh.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        for i in range(6):
            if lam > 0 and (anchor_biases or i in (0, 2, 4)):
                grads[i] = grads[i] + lam * 2.0 * (params[i] - anchor[i]) / npar
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
            mh = m[i] / (1 - 0.9 ** ep); vh = v[i] / (1 - 0.999 ** ep)
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return params


F1, y1, st1, gr1 = load_dataset(ROOT / "nn_dataset_v1.json")
F2, y2, st2, gr2 = load_dataset(ROOT / "nn_dataset.json")
base = init_params()
print("frozen hand-written baseline:")
for nm, F, y, st in (("capture1", F1, y1, st1), ("capture2", F2, y2, st2)):
    e, fr, mr = metrics(F, y, st, base)
    print(f"  {nm}: err={e*100:.2f}% false={fr} missed={mr}")

print("\nanchored fine-tune on capture1 -> evaluate capture2 (held out):")
for lam, ab, epochs in [(0.0, True, 400), (0.1, True, 400), (1.0, True, 400),
                        (3.0, True, 400), (10.0, True, 400),
                        (0.1, True, 50), (0.0, True, 50),
                        (0.1, False, 400)]:
    params = train(F1[gr1], y1[gr1], lam, anchor_biases=ab, epochs=epochs)
    e1, fr1, mr1 = metrics(F1, y1, st1, params)
    e2, fr2, mr2 = metrics(F2, y2, st2, params)
    drift = float(np.sqrt(np.mean(np.concatenate(
        [(p - a).ravel() for p, a in zip(params, base)]) ** 2)))
    print(f"  lam={lam:<6} anchor_biases={ab!s:5s} epochs={epochs:<4d} driftRMS={drift:.4f} | "
          f"cap1 err={e1*100:.2f}% (f{fr1}/m{mr1})  cap2 err={e2*100:.2f}% (f{fr2}/m{mr2})")

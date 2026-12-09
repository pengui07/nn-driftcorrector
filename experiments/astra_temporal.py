"""Astra-style direct weight writing for the temporal rest/hold gate.

No gradients: hidden units are hand-set template detectors over
temporal features; an AND layer combines them into a rest probability.
Scored vs intent labels on scenario suites, alongside our analytic
CircleCorrector release-signature logic as baseline.
"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\pargi\projects\xbox-stick-fix")
from correction import CircleCorrector

DT = 0.016

# ---------- scenario generation (normalised coords, fit = identity) ----------

def smoothstep(u):
    return u * u * (3 - 2 * u)

def move(p0, p1, secs):
    n = max(2, int(secs / DT))
    pts = []
    for i in range(n):
        a = smoothstep((i + 1) / n)
        pts.append(tuple(p0[k] + (p1[k] - p0[k]) * a for k in range(2)))
    return pts

def snap(p0, p1, secs=0.06):
    n = max(2, int(secs / DT))
    return [tuple(p0[k] + (p1[k] - p0[k]) * (i + 1) / n for k in range(2))
            for i in range(n)]

def hold(p, secs):
    return [tuple(p)] * max(1, int(secs / DT))

def circle(radius, revs, direction, start_ang=0.0):
    n = max(10, int(revs * 90))
    return [(radius * np.cos(start_ang + direction * 2 * np.pi * i / 90),
             radius * np.sin(start_ang + direction * 2 * np.pi * i / 90))
            for i in range(n)]

def build(name):
    """Return (points, desired_rest, grace_mask). desired: 1=rest, 0=active."""
    segs = []  # (points, desired, grace_secs_at_start)
    if name == "hold_direction":
        segs = [(move((0, 0), (0, 0.74), 0.3), 0, 0),
                (hold((0, 0.74), 3.0), 0, 0)]
    elif name == "hold_gate":
        segs = [(move((0, 0), (0, 1.0), 0.3), 0, 0),
                (hold((0, 1.0), 3.0), 0, 0)]
    elif name == "flick_release":
        segs = [(move((0, 0), (0, 1.0), 0.3), 0, 0),
                (snap((0, 1.0), (0, 0.72)), 0, 0),
                (hold((0, 0.72), 0.25), 0, 0),
                (hold((0, 0.72), 2.0), 1, 0)]
    elif name == "release_diagonal":
        d = 0.95 / np.sqrt(2)
        segs = [(move((0, 0), (d, d), 0.3), 0, 0),
                (snap((d, d), (0.6 / np.sqrt(2),) * 2), 0, 0),
                (hold((0.6 / np.sqrt(2),) * 2, 0.25), 0, 0),
                (hold((0.6 / np.sqrt(2),) * 2, 2.0), 1, 0)]
    elif name == "circle":
        segs = [(circle(0.9, 2, +1), 0, 0), (circle(0.9, 2, -1), 0, 0)]
    elif name == "slow_ease_hold":
        segs = [(move((0, 0), (0, 1.0), 0.3), 0, 0),
                (move((0, 1.0), (0, 0.55), 1.5), 0, 0),
                (hold((0, 0.55), 2.0), 0, 0)]
    elif name == "small_stuck_at_load":
        segs = [(hold((0.25, 0.0), 3.0), 0, 0),
                (hold((0.25, 0.0), 0.5), 0, 0.5),   # grace while fallback engages
                (hold((0.25, 0.0), 1.5), 1, 0)]
    pts, des, grace = [], [], []
    for points, d, g in segs:
        pts += points
        des += [d] * len(points)
        gm = [False] * len(points)
        for i in range(min(len(points), int(g / DT))):
            gm[i] = True
        grace += gm
    return np.array(pts), np.array(des), np.array(grace)

SCENARIOS = ["hold_direction", "hold_gate", "flick_release",
             "release_diagonal", "circle", "slow_ease_hold",
             "small_stuck_at_load"]

# ---------- frontend temporal features ----------
def features(P):
    n = len(P)
    r = np.hypot(P[:, 0], P[:, 1])
    lag = int(round(0.5 / DT))
    peak3 = np.array([r[max(0, i - int(3.0 / DT)):i + 1].max()
                      for i in range(n)])
    inward_ewma = np.zeros(n); outward_ewma = np.zeros(n)
    still = np.zeros(n)
    ref = P[0].copy(); since = 0.0; ie = oe = 0.0
    for i in range(n):
        if i > 0:
            rv = (r[i] - r[i - 1]) / DT
            ie += 0.35 * (max(0.0, -rv) - ie)
            oe += 0.35 * (max(0.0, rv) - oe)
            if np.hypot(*(P[i] - ref)) > 0.01:
                ref = P[i].copy(); since = i * DT
        inward_ewma[i] = ie; outward_ewma[i] = oe
        still[i] = i * DT - since
    inw_win = int(round(3.0 / DT))
    inward_recent = np.array([inward_ewma[max(0, i - inw_win):i + 1].max()
                              for i in range(n)])
    return np.column_stack([r, peak3, inward_recent, still,
                            inward_ewma, outward_ewma])

# ---------- hand-written weights (no training) ----------
# Features: [r, r_lag50, inward_recent_max, still_time, inward_ewma, outward_ewma]
W1 = np.array([
    [-4.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # h1 inward travel (r_lag - r)
    [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],    # h2 fast inward recent
    [0.0, 0.0, 0.0, 8.0, 0.0, 0.0],    # h3 settled still
    [-6.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # h4 below gate
    [-10.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # h5 small radius
    [0.0, 0.0, 0.0, 2.5, 0.0, 0.0],    # h6 long still
])
# NOTE: h1's r_lag weight is applied to feature 1 below via W1 row rewrite:
W1 = np.zeros((6, 6))
W1[0] = [-4.0, 4.0, 0.0, 0.0, 0.0, 0.0];  b1 = np.array([-0.24, -2.4, -1.2, 5.4, 3.5, -6.25])
W1[1, 2] = 3.0
W1[2, 3] = 8.0
W1[3, 0] = -6.0
W1[4, 0] = -10.0
W1[5, 3] = 2.5
W2 = np.array([[3.0, 0.0], [3.0, 0.0], [3.0, 0.0], [1.5, 0.0],
               [0.0, 3.0], [0.0, 3.0]])
b2 = np.array([-7.0, -4.5])
W3 = np.array([5.0, 4.0]); b3 = 4.0

def nn_rest_prob(F):
    h = np.tanh(F @ W1.T + b1)
    g = np.tanh(h @ W2 + b2)
    logit = g @ W3 + b3
    return 1.0 / (1.0 + np.exp(-logit))

# ---------- scoring ----------
def score(pred_rest, desired, grace):
    m = ~grace
    return float(np.mean(pred_rest[m] != desired[m].astype(bool))) if m.any() else 0.0

print(f"{'scenario':22s} {'NN err%':>8s} {'analytic err%':>14s}  NN false-rest / missed-rest samples")
tot_nn = tot_an = tot = 0
for name in SCENARIOS:
    P, des, grace = build(name)
    F = features(P)
    p = nn_rest_prob(F)
    nn_pred = p > 0.5
    # Analytic baseline: our CircleCorrector (identity fit), peek _rest.
    cc = CircleCorrector(center_x=0, center_y=0, radius_x=1, radius_y=1,
                         deadzone=0.10, settle_secs=0.8)
    an_pred = np.empty(len(P), dtype=bool)
    for i, (x, y) in enumerate(P):
        cc.correct(float(x), float(y), now=i * DT)
        an_pred[i] = cc._rest
    nn_err = score(nn_pred, des, grace)
    an_err = score(an_pred, des, grace)
    m = ~grace
    fr = int(np.sum(nn_pred[m] & (des[m] == 0)))
    mr = int(np.sum(~nn_pred[m] & (des[m] == 1)))
    tot_nn += np.sum(nn_pred[m] != des[m].astype(bool))
    tot_an += np.sum(an_pred[m] != des[m].astype(bool))
    tot += int(m.sum())
    print(f"{name:22s} {nn_err*100:7.1f}% {an_err*100:13.1f}%  false-rest={fr} missed-rest={mr} (n={int(m.sum())})")
print(f"{'TOTAL':22s} {tot_nn/tot*100:7.2f}% {tot_an/tot*100:13.2f}%  (n={tot})")
nparams = W1.size + b1.size + W2.size + b2.size + W3.size + 1
print(f"direct-written network parameters (dense count): {nparams}")

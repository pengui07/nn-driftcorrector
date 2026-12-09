"""Pure-Python in-app fine-tuner for v6 Structured Hybrid NN gate weights.

Zero third-party dependencies (stdlib only - no numpy/torch required), so it
runs directly inside the lightweight Python 3.12 runtime `.venv`.

Workflow:
  1. Guided ~42 s capture (`FINETUNE_PHASES`) records `(t, lx, ly, phase_idx)`
     samples from the user's physical controller.
  2. `finetune_from_capture(...)` aligns rest labels +50 ms after each physical
     stop, extracts the exact 12D v6 causal features matching `nn_gate.py`,
     mixes in multi-rate behavioral guardrails, and runs Adam with L2
     anchoring toward `nn_weights_base.json` (~3-5 s on CPU).
  3. Built-in behavioral safety checks (rim hold, partial hold, slow ease,
     circles, flick release) verify the tuned model before returning it.
"""

import copy
import json
import math
import statistics
import time
from collections import deque
from pathlib import Path

from nn_gate import NNGateCorrector

# (key, prompt, duration_s, rest_after_s or None, target_xy or None, trans_s)
FINETUNE_PHASES = [
    ("boot_hands_off",     "Hands OFF - do not touch the stick",            2.5, 0.45, ( 0.0,  0.0), 0.45),
    ("hold_up",            "Hold FULLY UP and keep holding",                2.5, None, ( 0.0,  1.0), 0.75),
    ("release_from_up",    "LET GO NOW! Hands completely off",              4.0, 0.70, ( 0.0,  0.0), 0.70),
    ("quick_flick_up",     "Quick FLICK UP, then LET GO immediately",       3.5, 1.00, ( 0.0,  0.0), 1.00),
    ("hold_down",          "Hold FULLY DOWN and keep holding",              2.5, None, ( 0.0, -1.0), 0.75),
    ("release_from_down",  "LET GO NOW! Hands completely off",              4.0, 0.70, ( 0.0,  0.0), 0.70),
    ("hold_left",          "Hold FULLY LEFT and keep holding",              2.5, None, (-1.0,  0.0), 0.75),
    ("release_from_left",  "LET GO NOW! Hands completely off",              3.5, 0.70, ( 0.0,  0.0), 0.70),
    ("hold_right",         "Hold FULLY RIGHT and keep holding",             2.5, None, ( 1.0,  0.0), 0.75),
    ("release_from_right", "LET GO NOW! Hands completely off",              3.5, 0.70, ( 0.0,  0.0), 0.70),
    ("slow_ease_hold",     "Push full, SLOWLY EASE to half & HOLD",         4.5, None, ( 0.0,  0.5), 0.75),
    ("micro_aim",          "Gentle MICRO-AIM (tiny slow moves mid-stick)",  3.5, None, ( 0.0,  0.5), 0.75),
    ("circles",            "Rotate in smooth CIRCLES (CW then CCW)",        4.0, None, None,         0.75),
    ("final_hands_off",    "LET GO NOW! Hands completely off",              3.5, 0.70, ( 0.0,  0.0), 0.70),
]

TOTAL_CAPTURE_SECS = sum(p[2] for p in FINETUNE_PHASES)


def phase_at_time(t_rel, phases=FINETUNE_PHASES):
    """Return (phase_index, raw_label, phase_elapsed) for capture time t_rel."""
    acc = 0.0
    for idx, (_key, _msg, dur, rest_after, _tgt, trans_s) in enumerate(phases):
        if t_rel < acc + dur:
            el = t_rel - acc
            if el < trans_s:
                return idx, -1, el
            if rest_after is None or el < rest_after:
                return idx, 0, el
            return idx, 1, el
        acc += dur
    return len(phases) - 1, 1, phases[-1][2]


def compute_v6_features_py(nx_list, ny_list, t_list, fp):
    """Exact pure-Python 12D causal features matching NNGateCorrector.correct."""
    inw_win = float(fp.get("inw_win", 1.2))
    pos_tau = float(fp.get("pos_tau", 0.026))
    win_disp = float(fp.get("win_disp", 0.060))
    spd_thr = float(fp.get("spd_thr", 0.18))
    out_clear = float(fp.get("out_clear", 0.06))
    inw_cap = float(fp.get("inw_cap", 8.0))
    still_cap = float(fp.get("still_cap", 1.5))

    exp, hypot, sqrt = math.exp, math.hypot, math.sqrt
    n = len(t_list)
    feats = [None] * n
    aux = [None] * n

    pk = tr = rs = pr = 0.0
    mx = my = ie = oe = ss = 0.0
    pn = None
    ph = deque()
    im = deque()

    for i in range(n):
        nx, ny, now = nx_list[i], ny_list[i], t_list[i]
        r = hypot(nx, ny)
        v = vt = vx = vy = 0.0
        if pn is None:
            pk = tr = rs = r
            mx, my = nx, ny
            ss = now
            ph.append((now, nx, ny))
        else:
            dt = now - pn
            if dt >= 1.0 or dt < 0.0:
                mx, my = nx, ny
                ph.clear()
                ph.append((now, nx, ny))
                ie = oe = 0.0
                ss = now
                rs = r
                im.clear()
            else:
                if dt > 0.0:
                    d = dt if dt > 1e-3 else 1e-3
                    a = 1.0 - exp(-d / pos_tau)
                    mx += a * (nx - mx)
                    my += a * (ny - my)
                    ph.append((now, mx, my))
                    while len(ph) > 2 and ph[0][0] < now - win_disp:
                        ph.popleft()
                t0, x0, y0 = ph[0]
                span = now - t0
                if span < 0.03:
                    span = 0.03
                sr = hypot(mx, my)
                tx, ty = (-my / sr, mx / sr) if sr > 0.05 else (-1.0, 0.0)
                dx, dy = mx - x0, my - y0
                inv_span = 1.0 / span
                v = hypot(dx, dy) * inv_span
                vt = abs(dx * tx + dy * ty) * inv_span
                vx, vy = abs(dx) * inv_span, abs(dy) * inv_span
                if dt > 0.0:
                    rv = (r - pr) / d
                    a = 1.0 - exp(-d / 0.05)
                    ie += a * (max(0.0, -rv) - ie)
                    oe += a * (max(0.0, rv) - oe)
                    if v > spd_thr:
                        ss = now
                        rs = r
                    elif r > rs:
                        rs = r
                    if r >= pk or r < 0.10:
                        pk = tr = r
                    if r < tr or ie > 0.8:
                        tr = r
                    if r - tr > out_clear and oe > 0.12:
                        pk = r if r >= tr else tr
                        rs = r
                        im.clear()
        pr, pn = r, now
        while im and im[-1][1] <= ie:
            im.pop()
        im.append((now, ie))
        cut = now - inw_win
        while im and im[0][0] < cut:
            im.popleft()
        still = now - ss
        feats[i] = [
            r,
            max(0.0, pk - r),
            min(inw_cap, im[0][1] if im else 0.0) / 5.0,
            min(still, still_cap) / still_cap,
            max(0.0, r - tr),
            min(v, 5.0) / 5.0,
            max(0.0, rs - r),
            min(vt, 5.0) / 5.0,
            abs(nx),
            abs(ny),
            min(vx, 5.0) / 5.0,
            min(vy, 5.0) / 5.0,
        ]
        aux[i] = (r, still, v)
    return feats, aux


def aligned_stop_labels_py(nx_list, ny_list, t_list, phase_list, raw_lab_list,
                           phases_meta, settle_delay=0.05):
    """Align rest labels +50 ms after physical stop and active labels after physical move.

    Also estimates true high-frequency wiper jitter via second-differences in
    settled tails so smooth creeping drift is never mistaken for wiper chatter.
    """
    n = len(t_list)
    lab = list(raw_lab_list)
    stops = {}
    early = [False] * n
    hf_jitter_vals = []

    for pi, ph in enumerate(phases_meta):
        rest_after = ph[3] if isinstance(ph, (list, tuple)) else ph.get("rest_after")
        idx = [i for i in range(n) if phase_list[i] == pi]
        if len(idx) < 8:
            continue

        if rest_after is None:
            # Active phase: exclude initial reaction latency until user physically moves stick
            x0, y0 = nx_list[idx[0]], ny_list[idx[0]]
            t_move = None
            for i in idx:
                if math.hypot(nx_list[i] - x0, ny_list[i] - y0) > 0.05:
                    t_move = t_list[i]
                    break
            if t_move is not None:
                cutoff = t_move + 0.08
                for i in idx:
                    if t_list[i] < cutoff:
                        lab[i] = -1
            continue

        t_end = t_list[idx[-1]]
        tail = [i for i in idx if t_list[i] >= t_end - 1.0]
        if not tail:
            tail = idx[-5:]
        sx = statistics.median(nx_list[i] for i in tail)
        sy = statistics.median(ny_list[i] for i in tail)

        # High-frequency wiper jitter via 2nd difference (0 for smooth linear creep!)
        for k in range(2, len(tail)):
            i0, i1, i2 = tail[k - 2], tail[k - 1], tail[k]
            d2x = nx_list[i2] - 2.0 * nx_list[i1] + nx_list[i0]
            d2y = ny_list[i2] - 2.0 * ny_list[i1] + ny_list[i0]
            hf_jitter_vals.append(0.5 * math.hypot(d2x, d2y))

        # Find earliest time where stick stays within 0.03 of settled for 0.25 s
        found_ts = None
        for pos, j in enumerate(idx):
            tj = t_list[j]
            if tj > t_end - 0.3:
                break
            ok = True
            k = pos
            while k < len(idx) and t_list[idx[k]] < tj + 0.25:
                ii = idx[k]
                if math.hypot(nx_list[ii] - sx, ny_list[ii] - sy) >= 0.03:
                    ok = False
                    break
                k += 1
            if ok and k > pos:
                found_ts = tj
                break

        if found_ts is not None:
            stops[pi] = found_ts
            for i in idx:
                ti = t_list[i]
                if ti >= found_ts + settle_delay:
                    lab[i] = 1
                    if ti <= found_ts + 0.45:
                        early[i] = True
                else:
                    lab[i] = -1

    jitter_p95 = 0.0
    if hf_jitter_vals:
        hf_jitter_vals.sort()
        jitter_p95 = hf_jitter_vals[int(0.95 * (len(hf_jitter_vals) - 1))]
    return lab, stops, early, jitter_p95


def _build_compact_guards(fp):
    """Compact multi-angle behavioral guardrails (~650 samples) in pure Python."""
    def move(p0, p1, secs, dt):
        steps = max(2, int(round(secs / dt)))
        return [(p0[0] + (p1[0] - p0[0]) * (i + 1) / steps,
                 p0[1] + (p1[1] - p0[1]) * (i + 1) / steps) for i in range(steps)]

    def rot_pts(pts, deg):
        if deg == 0:
            return pts
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        return [(x * c - y * s, x * s + y * c) for x, y in pts]

    def sim(pts, dt, lfn, stride=2):
        n = len(pts)
        nx = [p[0] for p in pts]
        ny = [p[1] for p in pts]
        ts = [i * dt for i in range(n)]
        F, _ = compute_v6_features_py(nx, ny, ts, fp)
        out_x, out_y, out_w = [], [], []
        for i in range(0, n, stride):
            lbl, w = lfn(ts[i])
            if lbl >= 0:
                out_x.append(F[i])
                out_y.append(float(lbl))
                out_w.append(float(w))
        return out_x, out_y, out_w

    gx, gy, gw = [], [], []
    dt = 1.0 / 50.0
    for deg in (0, 90, 45):
        # Rim & mid steady holds
        for ty in (0.50, 0.75, 0.97):
            pts = rot_pts(move((0, 0), (0, ty), 0.3, dt) + [(0, ty)] * int(2.2 / dt), deg)
            x, y, w = sim(pts, dt, lambda t: (0, 4.0) if t >= 0.3 else (-1, 0), stride=3)
            gx += x; gy += y; gw += w
        # Slow ease & hold (must stay strictly active across 0.45-0.65 holds)
        for tgt_h in (0.50, 0.60):
            pts = rot_pts(move((0, 0), (0, 1.0), 0.3, dt)
                          + move((0, 1.0), (0, tgt_h), 1.2, dt)
                          + [(0, tgt_h)] * int(2.2 / dt), deg)
            x, y, w = sim(pts, dt, lambda t: (0, 10.0) if t >= 0.3 else (-1, 0), stride=2)
            gx += x; gy += y; gw += w
        # Pullback then push outward to partial hold
        pts = rot_pts(move((0, 0), (0, 1.0), 0.3, dt)
                      + move((0, 1.0), (0, 0.30), 0.15, dt)
                      + move((0, 0.30), (0, 0.55), 0.3, dt)
                      + [(0, 0.55)] * int(2.0 / dt), deg)
        x, y, w = sim(pts, dt, lambda t: (0, 6.0) if t >= 0.75 else (-1, 0), stride=3)
        gx += x; gy += y; gw += w
        # Fast flick releases (full rim + partial short-tap flicks)
        for pk_y, tgt in ((1.0, 0.40), (1.0, 0.72), (1.0, 0.86), (0.80, 0.70), (0.65, 0.52)):
            pts = rot_pts(move((0, 0), (0, pk_y), 0.16, dt)
                          + move((0, pk_y), (0, tgt), 0.08, dt)
                          + [(0, tgt)] * int(1.0 / dt), deg)
            x, y, w = sim(pts, dt, lambda t: (1, 4.5) if t >= 0.32 else (-1, 0), stride=3)
            gx += x; gy += y; gw += w
        # Sticky rim creep-down (both slow 1.5 s and medium 0.45 s)
        for tgt_y, creep_s in ((0.838, 1.5), (0.85, 0.45), (0.87, 0.40)):
            pts = rot_pts(move((0, 0), (0, 1.0), 0.15, dt)
                          + move((0, 1.0), (0.03, tgt_y), creep_s, dt)
                          + [(0.03, tgt_y)] * int(1.2 / dt), deg)
            start_lbl = 0.15 + creep_s + 0.05
            x, y, w = sim(pts, dt, lambda t, sl=start_lbl: (1, 6.0) if t >= sl else (-1, 0), stride=3)
            gx += x; gy += y; gw += w

    # Smooth circles
    for rad, omega in ((0.60, 2.5), (0.90, -3.0)):
        pts = [(rad * math.cos(omega * i * dt), rad * math.sin(omega * i * dt))
               for i in range(int(2.0 / dt))]
        x, y, w = sim(pts, dt, lambda t: (0, 3.0) if t >= 0.2 else (-1, 0), stride=3)
        gx += x; gy += y; gw += w

    return gx, gy, gw


def evaluate_weights_on_trace(weights, nx_list, ny_list, t_list, phase_list,
                              lab, stops, dz=0.10):
    """Evaluate a weights dict via runtime NNGateCorrector on a normalized trace."""
    gate = NNGateCorrector(weights, center_x=0.0, center_y=0.0,
                           radius_x=1.0, radius_y=1.0, deadzone=dz)
    n = len(t_list)
    probs = [0.0] * n
    r_list = [math.hypot(nx_list[i], ny_list[i]) for i in range(n)]
    for i in range(n):
        gate.correct(nx_list[i], ny_list[i], now=t_list[i])
        probs[i] = gate.last_p_rest

    fr = mr = n_tot = 0
    fr_o = mr_o = n_out = 0
    for i in range(n):
        if lab[i] < 0:
            continue
        n_tot += 1
        pred_zero = (probs[i] > 0.5) or (r_list[i] <= dz)
        y = lab[i] > 0
        if pred_zero and not y:
            fr += 1
        elif not pred_zero and y:
            mr += 1
        if r_list[i] > dz:
            n_out += 1
            if pred_zero and not y:
                fr_o += 1
            elif not pred_zero and y:
                mr_o += 1

    lats = []
    for pi, ts in stops.items():
        tail_r = [r_list[i] for i in range(n) if phase_list[i] == pi and t_list[i] >= ts + 0.5]
        if not tail_r or statistics.median(tail_r) <= dz + 0.02:
            continue
        for i in range(n):
            if phase_list[i] == pi and t_list[i] >= ts and (probs[i] > 0.5 or r_list[i] <= dz):
                lats.append((t_list[i] - ts) * 1000.0)
                break

    return {
        "err_pct": round(100.0 * (fr + mr) / max(1, n_tot), 2),
        "out_dz_err_pct": round(100.0 * (fr_o + mr_o) / max(1, n_out), 2),
        "fr_out": fr_o,
        "mr_out": mr_o,
        "n_out": n_out,
        "med_reset_ms": round(statistics.median(lats), 1) if lats else None,
    }


def verify_safety_invariants(weights):
    """Fast behavioral safety checks ensuring holds/circles never break."""
    def mk():
        return NNGateCorrector(weights, center_x=0.0, center_y=0.0,
                               radius_x=1.0, radius_y=1.0, deadzone=0.10)

    def move(p0, p1, secs, dt=0.03):
        steps = max(2, int(round(secs / dt)))
        return [(p0[0] + (p1[0] - p0[0]) * (i + 1) / steps,
                 p0[1] + (p1[1] - p0[1]) * (i + 1) / steps) for i in range(steps)]

    # 1. Rim holds along Y and X must stay active
    for tx, ty in ((0.0, 0.97), (0.97, 0.0)):
        g = mk(); t = 0.0
        for x, y in move((0, 0), (tx, ty), 0.3) + [(tx, ty)] * 100:
            g.correct(x, y, now=t)
            if t >= 0.35 and g.last_p_rest > 0.5:
                return False, "rim hold false-rest"
            t += 0.03

    # 2. Slow ease-back & hold must stay active
    g = mk(); t = 0.0
    for x, y in move((0, 0), (0, 1.0), 0.3) + move((0, 1.0), (0, 0.55), 1.2) + [(0, 0.55)] * 80:
        g.correct(x, y, now=t)
        if t >= 0.35 and g.last_p_rest > 0.5:
            return False, "slow ease hold false-rest"
        t += 0.03

    # 3. Circle rotation must stay active
    g = mk(); t = 0.0
    for i in range(100):
        a = 2.0 * math.pi * i / 36.0
        g.correct(0.85 * math.cos(a), 0.85 * math.sin(a), now=t)
        if t >= 0.2 and g.last_p_rest > 0.5:
            return False, "circle rotation false-rest"
        t += 0.03

    # 4. Fast flick release & medium rim creep-down must rest
    g = mk(); t = 0.0
    for x, y in move((0, 0), (0, 1.0), 0.25, 0.016) + move((0, 1.0), (0, 0.65), 0.08, 0.016) + [(0, 0.65)] * 40:
        g.correct(x, y, now=t)
        t += 0.016
    if g.last_p_rest <= 0.5:
        return False, "flick release missed"

    g = mk(); t = 0.0
    for x, y in move((0, 0), (0, 1.0), 0.15, 0.016) + move((0, 1.0), (0.03, 0.85), 0.45, 0.016) + [(0.03, 0.85)] * 60:
        g.correct(x, y, now=t)
        t += 0.016
    if g.last_p_rest <= 0.5:
        return False, "sticky flick-up creep missed"

    return True, "ok"


def _adam_finetune_mlp(base_w, X, Y, W, epochs=32, lr=0.008, anchor_wd=0.0015,
                       batch_size=128, progress_cb=None, cancel_check=None):
    """Pure-Python mini-batch Adam trainer for 12 -> 16 -> 8 -> 1 MLP with L2 base anchoring."""
    import random
    W1_0 = [list(map(float, row)) for row in base_w["W1"]]
    b1_0 = list(map(float, base_w["b1"]))
    W2_0 = [list(map(float, row)) for row in base_w["W2"]]
    b2_0 = list(map(float, base_w["b2"]))
    W3_0 = list(map(float, base_w["W3"]))
    b3_0 = float(base_w["b3"])

    h1_n = len(W1_0)
    in_n = len(W1_0[0])
    h2_n = len(W2_0)

    def pack(w1, b1, w2, b2, w3, b3):
        p = []
        for r in w1:
            p.extend(r)
        p.extend(b1)
        for r in w2:
            p.extend(r)
        p.extend(b2)
        p.extend(w3)
        p.append(b3)
        return p

    theta0 = pack(W1_0, b1_0, W2_0, b2_0, W3_0, b3_0)
    theta = list(theta0)
    n_params = len(theta)

    o_b1 = h1_n * in_n
    o_w2 = o_b1 + h1_n
    o_b2 = o_w2 + h2_n * h1_n
    o_w3 = o_b2 + h2_n
    o_b3 = o_w3 + h2_n

    m_vec = [0.0] * n_params
    v_vec = [0.0] * n_params
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    tanh, exp, cos, pi = math.tanh, math.exp, math.cos, math.pi
    n_samples = len(X)
    order = list(range(n_samples))
    rng = random.Random(42)

    h1 = [0.0] * h1_n
    h2 = [0.0] * h2_n
    dh1 = [0.0] * h1_n
    dh2 = [0.0] * h2_n

    n_batches = max(1, (n_samples + batch_size - 1) // batch_size)
    total_steps = epochs * n_batches
    step = 0

    for ep in range(1, epochs + 1):
        if cancel_check is not None and cancel_check():
            return None
        rng.shuffle(order)

        for b_start in range(0, n_samples, batch_size):
            batch_idx = order[b_start:b_start + batch_size]
            b_wsum = sum(W[s] for s in batch_idx)
            if b_wsum <= 0.0:
                continue
            inv_bw = 1.0 / b_wsum
            grad = [0.0] * n_params

            W1 = [theta[i * in_n:(i + 1) * in_n] for i in range(h1_n)]
            b1 = theta[o_b1:o_w2]
            W2 = [theta[o_w2 + j * h1_n:o_w2 + (j + 1) * h1_n] for j in range(h2_n)]
            b2 = theta[o_b2:o_w3]
            W3 = theta[o_w3:o_b3]
            b3 = theta[o_b3]

            for s in batch_idx:
                xs = X[s]
                ys = Y[s]
                ws = W[s] * inv_bw

                for i in range(h1_n):
                    wi = W1[i]
                    z = b1[i]
                    for k in range(in_n):
                        z += wi[k] * xs[k]
                    h1[i] = tanh(z)

                for j in range(h2_n):
                    wj = W2[j]
                    z = b2[j]
                    for i in range(h1_n):
                        z += wj[i] * h1[i]
                    h2[j] = tanh(z)

                logit = b3
                for j in range(h2_n):
                    logit += W3[j] * h2[j]
                if logit > 30.0:
                    prob = 1.0
                elif logit < -30.0:
                    prob = 0.0
                else:
                    prob = 1.0 / (1.0 + exp(-logit))

                dl = ws * (prob - ys)
                grad[o_b3] += dl

                for j in range(h2_n):
                    hj = h2[j]
                    grad[o_w3 + j] += dl * hj
                    dj = dl * W3[j] * (1.0 - hj * hj)
                    dh2[j] = dj
                    grad[o_b2 + j] += dj

                for i in range(h1_n):
                    dh1[i] = 0.0
                for j in range(h2_n):
                    dj = dh2[j]
                    wj = W2[j]
                    base_j = o_w2 + j * h1_n
                    for i in range(h1_n):
                        grad[base_j + i] += dj * h1[i]
                        dh1[i] += dj * wj[i]

                for i in range(h1_n):
                    hi = h1[i]
                    di = dh1[i] * (1.0 - hi * hi)
                    grad[o_b1 + i] += di
                    base_i = i * in_n
                    for k in range(in_n):
                        grad[base_i + k] += di * xs[k]

            step += 1
            lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + cos(pi * (step - 1) / max(1, total_steps))))
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for p_idx in range(n_params):
                g = grad[p_idx] + anchor_wd * (theta[p_idx] - theta0[p_idx])
                m = beta1 * m_vec[p_idx] + (1.0 - beta1) * g
                v = beta2 * v_vec[p_idx] + (1.0 - beta2) * g * g
                m_vec[p_idx] = m
                v_vec[p_idx] = v
                theta[p_idx] -= lr_t * (m / bc1) / (math.sqrt(v / bc2) + eps)

        if progress_cb is not None and (ep % 2 == 0 or ep == epochs):
            progress_cb(ep / epochs, f"Fine-tuning NN... ({ep}/{epochs})")

    def r5(seq):
        return [round(val, 5) for val in seq]

    out = copy.deepcopy(base_w)
    out["W1"] = [r5(theta[i * in_n:(i + 1) * in_n]) for i in range(h1_n)]
    out["b1"] = r5(theta[o_b1:o_w2])
    out["W2"] = [r5(theta[o_w2 + j * h1_n:o_w2 + (j + 1) * h1_n]) for j in range(h2_n)]
    out["b2"] = r5(theta[o_b2:o_w3])
    out["W3"] = r5(theta[o_w3:o_b3])
    out["b3"] = round(theta[o_b3], 5)
    return out


def finetune_from_capture(samples, base_weights, circle_fit,
                          phases_meta=FINETUNE_PHASES,
                          epochs=32, lr=0.008, guard_frac=0.22,
                          fp_weight=5.5, fast_reset_weight=3.5,
                          progress_cb=None, cancel_check=None):
    """Fine-tune v6 base weights on a user capture trace.

    Args:
      samples: list of (t, lx, ly, phase_idx, raw_label)
      base_weights: parsed dict from `nn_weights_base.json`
      circle_fit: (cx, cy, rx, ry, dz)
      phases_meta: phase definitions (FINETUNE_PHASES or composite JSON phases)

    Returns:
      dict with keys: `ok`, `weights`, `base_metrics`, `tuned_metrics`,
      `jitter_p95`, `elapsed_s`, `reason`.
    """
    t0 = time.monotonic()
    cx, cy, rx, ry, dz = circle_fit
    rx = max(0.05, float(rx))
    ry = max(0.05, float(ry))

    if len(samples) < 200:
        return {"ok": False, "reason": "Capture too short (< 200 samples)."}

    t_list = [float(s[0]) for s in samples]
    nx_list = [(float(s[1]) - cx) / rx for s in samples]
    ny_list = [(float(s[2]) - cy) / ry for s in samples]
    phase_list = [int(s[3]) for s in samples]
    raw_lab_list = [int(s[4]) for s in samples]

    if progress_cb:
        progress_cb(0.03, "Aligning release stops & extracting features...")

    lab, stops, early, jitter_p95 = aligned_stop_labels_py(
        nx_list, ny_list, t_list, phase_list, raw_lab_list, phases_meta, settle_delay=0.05)

    # Adapt smoothing/latch ONLY if true high-frequency wiper chatter is detected
    # (smooth creeping drift has ~0 second-difference, whereas sigma=0.009 chatter is >0.015)
    tuned_base = copy.deepcopy(base_weights)
    fp = tuned_base.setdefault("feature_params", {})
    lp = tuned_base.setdefault("latch_params", {})
    if jitter_p95 > 0.008:
        fp["pos_tau"] = round(min(0.038, max(float(fp.get("pos_tau", 0.026)), 0.026 + jitter_p95 * 0.8)), 4)
        latch_spd = min(0.44, max(0.31, 0.31 + jitter_p95 * 6.5))
        lp["w_spd"] = round(-3.5 / latch_spd, 4)

    feats, _aux = compute_v6_features_py(nx_list, ny_list, t_list, fp)
    base_metrics = evaluate_weights_on_trace(
        base_weights, nx_list, ny_list, t_list, phase_list, lab, stops, dz=dz)

    # Collect weighted real samples (stride steady dwell frames to keep training ~3-5 s)
    real_x, real_y, real_w = [], [], []
    n_valid = sum(1 for v in lab if v >= 0)
    stride = max(1, n_valid // 950)
    for i in range(len(t_list)):
        if lab[i] < 0:
            continue
        f = feats[i]
        y = float(lab[i])
        is_early = early[i]
        # Keep 100% of early-reset frames and active high-motion frames; stride steady dwells
        if not is_early and (i % stride != 0):
            continue
        inw = f[2] * 5.0
        creep = f[6]
        rad = f[0]
        no_sig = (y > 0.5) and (inw < 0.4) and (creep < 0.025) and (rad > 0.35)
        if no_sig:
            continue
        w = fp_weight if y < 0.5 else (fast_reset_weight if is_early else 1.0)
        if rad <= dz and y > 0.5:
            w *= 0.25
        real_x.append(f)
        real_y.append(y)
        real_w.append(w)

    if len(real_x) < 60:
        return {"ok": False, "reason": "Not enough labeled stick movement in capture."}

    gx, gy, gw = _build_compact_guards(fp)

    # Normalize sample weights so real = (1 - guard_frac), guards = guard_frac
    sum_r = sum(real_w)
    sum_g = sum(gw)
    scale_r = (1.0 - guard_frac) / max(1e-9, sum_r)
    scale_g = guard_frac / max(1e-9, sum_g)
    X_all = real_x + gx
    Y_all = real_y + gy
    W_all = [w * scale_r for w in real_w] + [w * scale_g for w in gw]

    # Try standard anchor first; if safety check fails, retry with stronger anchor
    chosen = None
    fail_reason = "cancelled"
    for attempt, (a_wd, a_lr) in enumerate(((0.0015, lr), (0.008, lr * 0.6))):
        def _cb(frac, msg):
            if progress_cb:
                progress_cb(0.08 + 0.88 * frac, msg)

        cand = _adam_finetune_mlp(
            tuned_base, X_all, Y_all, W_all,
            epochs=epochs, lr=a_lr, anchor_wd=a_wd,
            progress_cb=_cb, cancel_check=cancel_check,
        )
        if cand is None:
            return {"ok": False, "reason": "Cancelled."}
        safe, reason = verify_safety_invariants(cand)
        if safe:
            chosen = cand
            break
        fail_reason = f"Safety check failed ({reason})."

    if chosen is None:
        return {
            "ok": False,
            "reason": f"{fail_reason} Base weights kept unchanged.",
            "base_metrics": base_metrics,
        }

    tuned_metrics = evaluate_weights_on_trace(
        chosen, nx_list, ny_list, t_list, phase_list, lab, stops, dz=dz)

    chosen["kind"] = "structured_hybrid_2d_finetuned"
    chosen["finetuned"] = True
    chosen["finetuned_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    chosen["finetune_summary"] = {
        "samples": len(samples),
        "train_points": len(X_all),
        "jitter_p95": round(jitter_p95, 5),
        "base_out_dz_err_pct": base_metrics["out_dz_err_pct"],
        "tuned_out_dz_err_pct": tuned_metrics["out_dz_err_pct"],
        "tuned_med_reset_ms": tuned_metrics["med_reset_ms"],
    }

    if progress_cb:
        progress_cb(1.0, "Done!")

    return {
        "ok": True,
        "weights": chosen,
        "base_metrics": base_metrics,
        "tuned_metrics": tuned_metrics,
        "jitter_p95": jitter_p95,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "reason": "ok",
    }

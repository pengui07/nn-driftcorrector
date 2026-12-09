""" Optimized gate, only supports 2d V6 MLP weights.
Benchmark: 125 Hz: 85.6 -> ~38 us/frame; 1000 Hz: 198.5 -> ~61 us/frame.
"""

import json
import math
from collections import deque
from operator import mul
from pathlib import Path


class NNGateCorrector:
    __slots__ = ("center_x", "center_y", "radius_x", "radius_y", "deadzone",
                 "last_p_rest", "version", "_l1", "_l2", "_w3", "_b3", "_fp",
                 "_lp", "_pr", "_pn", "_pk", "_tr", "_rs", "_mx", "_my",
                 "_ie", "_oe", "_ss", "_ph", "_im")

    def __init__(self, weights, center_x=0.0, center_y=0.0, radius_x=1.0,
                 radius_y=1.0, deadzone=0.10):
        w1, b1 = weights["W1"], weights["b1"]
        w2, b2, w3 = weights["W2"], weights["b2"], weights["W3"]
        assert int(weights.get("version", 6)) == 6
        assert w1 and len(b1) == len(w1) and all(len(r) == 12 for r in w1)
        assert w2 and len(b2) == len(w2) == len(w3)
        assert all(len(r) == len(w1) for r in w2)
        self.version = 6
        self._l1 = tuple(zip(w1, b1))
        self._l2 = tuple(zip(w2, b2))
        self._w3 = w3
        self._b3 = float(weights["b3"])
        g = weights.get("feature_params", {}).get
        self._fp = (float(g("inw_win", 1.2)), float(g("pos_tau", 0.02)),
                    float(g("win_disp", 0.065)), float(g("spd_thr", 0.18)),
                    float(g("out_clear", 0.06)), float(g("inw_cap", 8.0)),
                    float(g("still_cap", 1.5)), float(g("boot_latch_max_r", 0.90)))
        g = weights.get("latch_params", {}).get
        self._lp = tuple(float(g(k, d)) for k, d in (
            ("entry_scale", 0.5), ("rim_w_r", -20.0), ("rim_b", 18.4),
            ("g0_w_entry", 3.0), ("g0_w_rim", 3.0), ("g0_b", -3.0),
            ("ctr_w_r", -10.0), ("ctr_b", 4.0),
            ("long_w_still", 2.5), ("long_w_spd", -10.0), ("long_b", -5.5),
            ("g1_w_ctr", 3.0), ("g1_w_long", 3.0), ("g1_b", -4.0),
            ("w_prev", 6.0), ("w_spd", -12.5), ("b_latch", -2.5),
            ("g_scale", 4.0), ("g_bias", -1.5),
            ("or_w_g0", 5.0), ("or_w_g1", 4.0), ("or_w_g2", 5.0),
            ("or_bias", 9.0)))
        self.center_x, self.center_y = center_x, center_y
        self.radius_x, self.radius_y = max(0.05, radius_x), max(0.05, radius_y)
        self.deadzone = deadzone
        self.last_p_rest = 0.0
        self._pr = self._pk = self._tr = self._rs = 0.0
        self._mx = self._my = self._ie = self._oe = self._ss = 0.0
        self._pn = None
        self._ph = deque()
        self._im = deque()

    @classmethod
    def from_weights_file(cls, path, **kw):
        try:
            return cls(json.loads(Path(path).read_text()), **kw)
        except Exception:
            return None

    def correct(self, lx, ly, now):
        tanh, exp, hypot, sqrt = math.tanh, math.exp, math.hypot, math.sqrt
        nx = (lx - self.center_x) / self.radius_x
        ny = (ly - self.center_y) / self.radius_y
        r = hypot(nx, ny)
        inw_win, pos_tau, win_disp, spd_thr, out_clear, inw_cap, still_cap, boot_r = self._fp
        ph, im = self._ph, self._im
        pk, tr, rs = self._pk, self._tr, self._rs
        ie, oe, ss = self._ie, self._oe, self._ss
        mx, my = self._mx, self._my
        p = self.last_p_rest
        v = vt = vx = vy = 0.0
        if self._pn is None:
            pk = tr = rs = r
            mx, my = nx, ny
            ss = now
            ph.append((now, nx, ny))
            p = 1.0 if r < boot_r else 0.0
        else:
            dt = now - self._pn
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
                d2 = dxm = dym = dtm = 0.0
                for _, px, py in ph:
                    dx, dy = px - x0, py - y0
                    q = dx * dx + dy * dy
                    if q > d2:
                        d2 = q
                    a = abs(dx)
                    if a > dxm:
                        dxm = a
                    a = abs(dy)
                    if a > dym:
                        dym = a
                    a = abs(dx * tx + dy * ty)
                    if a > dtm:
                        dtm = a
                v = sqrt(d2) / span
                vt, vx, vy = dtm / span, dxm / span, dym / span
                if dt > 0.0:
                    rv = (r - self._pr) / d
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
        self._pr, self._pn = r, now
        self._pk, self._tr, self._rs = pk, tr, rs
        self._ie, self._oe, self._ss = ie, oe, ss
        self._mx, self._my = mx, my
        while im and im[-1][1] <= ie:
            im.pop()
        im.append((now, ie))
        cut = now - inw_win
        while im and im[0][0] < cut:
            im.popleft()
        still = now - ss
        x = [r, max(0.0, pk - r),
             min(inw_cap, im[0][1] if im else 0.0) / 5.0,
             min(still, still_cap) / still_cap,
             max(0.0, r - tr), min(v, 5.0) / 5.0, max(0.0, rs - r),
             min(vt, 5.0) / 5.0, abs(nx), abs(ny),
             min(vx, 5.0) / 5.0, min(vy, 5.0) / 5.0]
        h1 = [tanh(b + sum(map(mul, w, x))) for w, b in self._l1]
        h2 = [tanh(b + sum(map(mul, w, h1))) for w, b in self._l2]
        e = self._b3 + sum(map(mul, self._w3, h2))
        (es, rw, rb, g0e, g0r, g0b, cw, cb, lws, lwv, lb, g1c, g1l, g1b,
         wp, wv, bl, gs, gb, o0, o1, o2, ob) = self._lp
        logit = (o0 * tanh(g0e * tanh(es * e) + g0r * tanh(rw * r + rb) + g0b)
                 + o1 * tanh(g1c * tanh(cw * r + cb)
                             + g1l * tanh(lws * still + lwv * v + lb) + g1b)
                 + o2 * tanh(gs * tanh(wp * p + wv * v + bl) + gb) + ob)
        if logit > 30.0:
            logit = 30.0
        elif logit < -30.0:
            logit = -30.0
        p = 1.0 / (1.0 + exp(-logit))
        self.last_p_rest = p
        dz = self.deadzone
        if r <= dz or r < 1e-9:
            return (0.0, 0.0)
        s = min(1.0, (r - dz) / max(1e-6, 1.0 - dz))
        fac = s / r
        gate = 1.0 - p
        return (gate * nx * fac, gate * ny * fac)

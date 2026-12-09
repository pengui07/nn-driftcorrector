"""Temporal rest/hold gate network for the NN copy of the app.

Wraps the analytic circle (radial) mapping: the network only predicts
p_rest (probability the stick was released and has settled) from
temporal kinematic features; final output = (1 - p_rest) * radial_map(point).

Supports:
  * version 3 (default): 7 -> 8 -> 3 -> 1 Jordan recurrent gate
    (95 parameters, ~150 arithmetic ops/poll).
    - Uses a 20 ms position-smoothed 55 ms FIR windowed speed (`spd_fir`)
      instead of an IIR speed EWMA, eliminating the ~150 ms exponential
      decay tail while staying immune to 30-250 Hz ADC jitter.
    - Diagonal snap-speed x settle-time neuron (`h2`) resets hard flicks
      in ~110 ms while waiting ~300 ms on soft pullbacks.
    - Creep-immune recurrent latch (`h7`, no `out_rise` veto) + wider
      gentle-creep branch (`g1`) catch both post-rest and un-flicked
      creeping drift without hurting hold_partial or slow_ease_hold.
  * version 2 (legacy): 7 -> 8 -> 3 -> 1 Jordan recurrent gate (IIR speed).
  * version 1 (legacy): 6 -> 6 -> 2 -> 1 feedforward MLP.

Pure Python (math only) - no numpy or torch needed at runtime.
"""

import json
import math
from collections import deque
from pathlib import Path


class NNGateCorrector:
    def __init__(self, weights, center_x=0.0, center_y=0.0, radius_x=1.0,
                 radius_y=1.0, deadzone=0.10):
        self.version = int(weights.get("version", 1))
        self.W1 = weights["W1"]
        self.b1 = weights["b1"]
        self.W2 = weights["W2"]
        self.b2 = weights["b2"]
        self.W3 = weights["W3"]
        self.b3 = float(weights["b3"])
        self._in_dim = len(self.W1[0])
        self._h_dim = len(self.W1)
        self._g_dim = len(self.W2[0])

        hp = weights.get("feature_params", {})
        self._inw_win = float(hp.get("inw_win", 1.2 if self.version >= 2 else 3.0))
        self._pos_tau = float(hp.get("pos_tau", 0.02 if self.version >= 3 else 0.03))
        self._win_disp = float(hp.get("win_disp", 0.065))
        self._spd_tau = float(hp.get("spd_tau", 0.04 if self.version >= 2 else 0.10))
        default_thr = 0.18 if self.version >= 3 else (0.14 if self.version == 2 else 0.08)
        self._spd_thr = float(hp.get("spd_thr", default_thr))
        self._out_clear = float(hp.get("out_clear", 0.06))
        self._inw_cap = float(hp.get("inw_cap", 8.0))

        self.center_x = center_x
        self.center_y = center_y
        self.radius_x = max(0.05, radius_x)
        self.radius_y = max(0.05, radius_y)
        self.deadzone = deadzone
        self.last_p_rest = 0.0

        self._prev_r = None
        self._prev_now = None
        self._prev_p = None
        self._smooth_p = None
        self._peak = 0.0
        self._trough = 0.0
        self._inw_ewma = 0.0
        self._out_ewma = 0.0
        self._spd_ewma = 0.0
        self._slow_since = None
        self._inw_hist = deque()  # (t, inward_ewma)
        self._pos_hist = deque()  # (t, sx, sy) for v3 FIR windowed speed

    @classmethod
    def from_weights_file(cls, path, **fit_kwargs):
        try:
            weights = json.loads(Path(path).read_text())
            gate = cls(weights, **fit_kwargs)
            assert gate._h_dim >= 1 and gate._in_dim >= 6
            assert all(len(row) == gate._in_dim for row in gate.W1)
            assert len(gate.b1) == gate._h_dim
            assert len(gate.W2) == gate._h_dim and gate._g_dim >= 1
            assert all(len(row) == gate._g_dim for row in gate.W2)
            assert len(gate.b2) == gate._g_dim
            assert len(gate.W3) == gate._g_dim
            if gate.version >= 2:
                assert gate._in_dim == 7
            else:
                assert gate._in_dim == 6
            return gate
        except Exception:
            return None

    def _features_v1(self, nx, ny, now):
        r = math.hypot(nx, ny)
        if self._prev_now is not None:
            dt = now - self._prev_now
            if 0 < dt < 1.0:
                alpha = 1.0 - math.exp(-dt / 0.05)
                rv = (r - self._prev_r) / dt
                self._inw_ewma += alpha * (max(0.0, -rv) - self._inw_ewma)
                self._out_ewma += alpha * (max(0.0, rv) - self._out_ewma)
                spd = math.hypot(nx - self._prev_p[0],
                                 ny - self._prev_p[1]) / dt
                self._spd_ewma += (1.0 - math.exp(-dt / self._spd_tau)) * (spd - self._spd_ewma)
                if self._spd_ewma > self._spd_thr:
                    self._slow_since = now
        if self._slow_since is None:
            self._slow_since = now
        self._prev_r = r
        self._prev_now = now
        self._prev_p = (nx, ny)
        self._peak = r if r < 0.10 else max(self._peak, r)
        self._inw_hist.append((now, self._inw_ewma))
        while self._inw_hist and self._inw_hist[0][0] < now - self._inw_win:
            self._inw_hist.popleft()
        inw_recent = max(v for _t, v in self._inw_hist) if self._inw_hist else 0.0
        still_speed = now - self._slow_since
        return [r, self._peak, inw_recent, still_speed,
                self._inw_ewma, self._out_ewma]

    def _features_v2(self, nx, ny, now):
        r = math.hypot(nx, ny)
        if self._prev_now is None:
            self._peak = r
            self._trough = r
            self._smooth_p = (nx, ny)
            self._slow_since = now
        else:
            dt = now - self._prev_now
            if 0 < dt < 1.0:
                dt_eff = max(1e-3, dt)
                rv = (r - self._prev_r) / dt_eff
                a50 = 1.0 - math.exp(-dt_eff / 0.05)
                self._inw_ewma += a50 * (max(0.0, -rv) - self._inw_ewma)
                self._out_ewma += a50 * (max(0.0, rv) - self._out_ewma)

                ap = 1.0 - math.exp(-dt_eff / self._pos_tau)
                sx = self._smooth_p[0] + ap * (nx - self._smooth_p[0])
                sy = self._smooth_p[1] + ap * (ny - self._smooth_p[1])
                spd = math.hypot(sx - self._smooth_p[0],
                                 sy - self._smooth_p[1]) / dt_eff
                self._smooth_p = (sx, sy)
                self._spd_ewma += (1.0 - math.exp(-dt_eff / self._spd_tau)) * (spd - self._spd_ewma)
                if self._spd_ewma > self._spd_thr:
                    self._slow_since = now

                if r > self._peak:
                    self._peak = r
                if r < 0.10:
                    self._peak = r

                if r < self._trough:
                    self._trough = r
                if self._inw_ewma > 0.8:
                    self._trough = r

                if (r - self._trough) > self._out_clear and self._out_ewma > 0.12:
                    self._peak = max(r, self._trough)
                    self._inw_hist.clear()
            elif dt >= 1.0 or dt < 0.0:
                self._smooth_p = (nx, ny)
                self._inw_ewma = 0.0
                self._out_ewma = 0.0
                self._spd_ewma = 0.0
                self._slow_since = now
                self._inw_hist.clear()

        self._prev_r = r
        self._prev_now = now
        self._prev_p = (nx, ny)

        self._inw_hist.append((now, self._inw_ewma))
        while self._inw_hist and self._inw_hist[0][0] < now - self._inw_win:
            self._inw_hist.popleft()
        inw_recent = max(v for _t, v in self._inw_hist) if self._inw_hist else 0.0
        still_time = now - self._slow_since
        peak_drop = max(0.0, self._peak - r)
        out_rise = max(0.0, r - self._trough)
        return [
            r,
            peak_drop,
            inw_recent,
            still_time,
            out_rise,
            self._spd_ewma,
            self.last_p_rest,
        ]

    def _features_v3(self, nx, ny, now):
        r = math.hypot(nx, ny)
        if self._prev_now is None:
            self._peak = r
            self._trough = r
            self._smooth_p = (nx, ny)
            self._slow_since = now
            self._pos_hist.clear()
            self._pos_hist.append((now, nx, ny))
            spd_fir = 0.0
        else:
            dt = now - self._prev_now
            if 0 < dt < 1.0:
                dt_eff = max(1e-3, dt)
                ap = 1.0 - math.exp(-dt_eff / self._pos_tau)
                sx = self._smooth_p[0] + ap * (nx - self._smooth_p[0])
                sy = self._smooth_p[1] + ap * (ny - self._smooth_p[1])
                self._smooth_p = (sx, sy)
                self._pos_hist.append((now, sx, sy))
                while len(self._pos_hist) > 2 and self._pos_hist[0][0] < now - self._win_disp:
                    self._pos_hist.popleft()
                x0, y0 = self._pos_hist[0][1], self._pos_hist[0][2]
                disp = max(math.hypot(px - x0, py - y0) for _, px, py in self._pos_hist)
                span = max(0.03, now - self._pos_hist[0][0])
                spd_fir = disp / span

                rv = (r - self._prev_r) / dt_eff
                a50 = 1.0 - math.exp(-dt_eff / 0.05)
                self._inw_ewma += a50 * (max(0.0, -rv) - self._inw_ewma)
                self._out_ewma += a50 * (max(0.0, rv) - self._out_ewma)

                if spd_fir > self._spd_thr:
                    self._slow_since = now

                if r > self._peak:
                    self._peak = r
                if r < 0.10:
                    self._peak = r

                if r < self._trough:
                    self._trough = r
                if self._inw_ewma > 0.8:
                    self._trough = r

                if (r - self._trough) > self._out_clear and self._out_ewma > 0.12:
                    self._peak = max(r, self._trough)
                    self._inw_hist.clear()
            elif dt >= 1.0 or dt < 0.0:
                self._smooth_p = (nx, ny)
                self._pos_hist.clear()
                self._pos_hist.append((now, nx, ny))
                self._inw_ewma = 0.0
                self._out_ewma = 0.0
                self._slow_since = now
                self._inw_hist.clear()
                spd_fir = 0.0
            else:
                # Duplicate timestamp: reuse current window span without dividing by zero.
                x0, y0 = self._pos_hist[0][1], self._pos_hist[0][2]
                disp = max(math.hypot(px - x0, py - y0) for _, px, py in self._pos_hist)
                span = max(0.03, now - self._pos_hist[0][0])
                spd_fir = disp / span

        self._prev_r = r
        self._prev_now = now
        self._prev_p = (nx, ny)

        self._inw_hist.append((now, self._inw_ewma))
        while self._inw_hist and self._inw_hist[0][0] < now - self._inw_win:
            self._inw_hist.popleft()
        inw_recent = max(v for _t, v in self._inw_hist) if self._inw_hist else 0.0
        still_time = now - self._slow_since
        peak_drop = max(0.0, self._peak - r)
        out_rise = max(0.0, r - self._trough)
        return [
            r,
            peak_drop,
            min(inw_recent, self._inw_cap),
            still_time,
            out_rise,
            spd_fir,
            self.last_p_rest,
        ]

    def _predict_p_rest(self, f):
        h = []
        for i in range(self._h_dim):
            w_row = self.W1[i]
            s = self.b1[i] + sum(w_row[j] * f[j] for j in range(self._in_dim))
            h.append(math.tanh(s))
        g = []
        for k in range(self._g_dim):
            s = self.b2[k] + sum(self.W2[i][k] * h[i] for i in range(self._h_dim))
            g.append(math.tanh(s))
        logit = self.b3 + sum(self.W3[k] * g[k] for k in range(self._g_dim))
        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def correct(self, lx, ly, now):
        """Return (corrected_lx, corrected_ly) for raw lx, ly at time now."""
        nx = (lx - self.center_x) / self.radius_x
        ny = (ly - self.center_y) / self.radius_y
        if self.version >= 3:
            f = self._features_v3(nx, ny, now)
        elif self.version == 2:
            f = self._features_v2(nx, ny, now)
        else:
            f = self._features_v1(nx, ny, now)
        p_rest = self._predict_p_rest(f)
        self.last_p_rest = p_rest
        # Analytic radial map (same formula as CircleCorrector).
        r = math.hypot(nx, ny)
        if r <= self.deadzone or r < 1e-9:
            return (0.0, 0.0)
        scaled = min(1.0, (r - self.deadzone) / max(1e-6, 1.0 - self.deadzone))
        fac = scaled / r
        gate = 1.0 - p_rest
        return (gate * nx * fac, gate * ny * fac)

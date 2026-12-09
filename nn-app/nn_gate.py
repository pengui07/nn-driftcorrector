"""Temporal rest/hold gate network for the NN copy of the app.

Wraps the analytic circle (radial) mapping: the network only predicts
p_rest (probability the stick was released and has settled) from
temporal features; final output = (1 - p_rest) * radial_map(point).

Weights are the hand-written set exported to nn_weights.json by
experiments/nn_direct_write.py (validated on two captures, see
experiments/nn_gate_eval.py). Pure Python (math only) - no numpy or
torch needed at runtime; per poll this is ~100 arithmetic operations.

Feature definitions must match the training/evaluation scripts:
  f0 r                  ellipse-normalised radius now
  f1 peak_since_center  max r since r last went below 0.10
  f2 inward_recent_3s   max inward-speed EWMA over the trailing 3 s
  f3 still_speed_time   seconds since 2D-speed EWMA (tau 0.10 s) > 0.08/s
  f4 inward_ewma        EWMA (tau 0.05 s) of inward radial speed, >= 0
  f5 outward_ewma       EWMA of outward radial speed, >= 0
"""

import json
import math
from collections import deque
from pathlib import Path


class NNGateCorrector:
    def __init__(self, weights, center_x=0.0, center_y=0.0, radius_x=1.0,
                 radius_y=1.0, deadzone=0.10):
        self.W1 = weights["W1"]; self.b1 = weights["b1"]
        self.W2 = weights["W2"]; self.b2 = weights["b2"]
        self.W3 = weights["W3"]; self.b3 = float(weights["b3"])
        self.center_x = center_x; self.center_y = center_y
        self.radius_x = max(0.05, radius_x); self.radius_y = max(0.05, radius_y)
        self.deadzone = deadzone
        self.last_p_rest = 0.0
        self._prev_r = None
        self._prev_now = None
        self._prev_p = None
        self._peak = 0.0
        self._inw_ewma = 0.0
        self._out_ewma = 0.0
        self._spd_ewma = 0.0
        self._slow_since = None
        self._inw_hist = deque()  # (t, inward_ewma) for trailing-3s max

    @classmethod
    def from_weights_file(cls, path, **fit_kwargs):
        try:
            weights = json.loads(Path(path).read_text())
            gate = cls(weights, **fit_kwargs)
            # sanity: shapes
            assert len(gate.W1) == 6 and len(gate.W1[0]) == 6
            assert len(gate.W2) == 6 and len(gate.W2[0]) == 2
            assert len(gate.W3) == 2
            return gate
        except Exception:
            return None

    def _features(self, nx, ny, now):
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
                self._spd_ewma += (1.0 - math.exp(-dt / 0.10)) * (spd - self._spd_ewma)
                if self._spd_ewma > 0.08:
                    self._slow_since = now
        if self._slow_since is None:
            self._slow_since = now
        self._prev_r = r
        self._prev_now = now
        self._prev_p = (nx, ny)
        self._peak = r if r < 0.10 else max(self._peak, r)
        self._inw_hist.append((now, self._inw_ewma))
        while self._inw_hist and self._inw_hist[0][0] < now - 3.0:
            self._inw_hist.popleft()
        inw_recent = max(v for _t, v in self._inw_hist) if self._inw_hist else 0.0
        still_speed = now - self._slow_since
        return [r, self._peak, inw_recent, still_speed,
                self._inw_ewma, self._out_ewma]

    def _predict_p_rest(self, f):
        h = []
        for i in range(6):
            s = self.b1[i] + sum(self.W1[i][j] * f[j] for j in range(6))
            h.append(math.tanh(s))
        g = []
        for k in range(2):
            s = self.b2[k] + sum(self.W2[i][k] * h[i] for i in range(6))
            g.append(math.tanh(s))
        logit = self.b3 + sum(self.W3[k] * g[k] for k in range(2))
        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def correct(self, lx, ly, now):
        """Return (corrected_lx, corrected_ly) for raw lx, ly at time now."""
        nx = (lx - self.center_x) / self.radius_x
        ny = (ly - self.center_y) / self.radius_y
        f = self._features(nx, ny, now)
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

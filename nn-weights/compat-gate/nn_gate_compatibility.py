"""Temporal rest/hold gate network for the NN copy of the app.

Wraps the analytic circle (radial) mapping: the network only predicts
p_rest (probability the stick was released and has settled) from
temporal kinematic features; final output = (1 - p_rest) * radial_map(point).

Supports:
  * version 6 (default): Structured Hybrid 2D/Axis-Aware + Boot-Latched
    entry MLP (12 -> 16 -> 8 -> 1, 353 trained params) + direct-written
    structural guardrails (rim veto r < 0.92, gentle center/creep g1,
    creep-immune recurrent latch g2, and boot-latched startup for r < 0.90).
  * version 5 (legacy): 7D radial Structured Hybrid MLP + neural latch.
  * version 4 (legacy): 8 -> 8 -> 3 -> 1 direct-written Jordan recurrent gate.
  * version 3 (legacy): 7 -> 8 -> 3 -> 1 Jordan recurrent gate (FIR speed).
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
        self._g_dim = len(self.W2) if self.version >= 5 else len(self.W2[0])
        self._latch = weights.get("latch_params", {})

        hp = weights.get("feature_params", {})
        self._inw_win = float(hp.get("inw_win", 1.2 if self.version >= 2 else 3.0))
        self._pos_tau = float(hp.get("pos_tau", 0.02 if self.version >= 3 else 0.03))
        self._win_disp = float(hp.get("win_disp", 0.065))
        self._spd_tau = float(hp.get("spd_tau", 0.04 if self.version >= 2 else 0.10))
        default_thr = 0.18 if self.version >= 3 else (0.14 if self.version == 2 else 0.08)
        self._spd_thr = float(hp.get("spd_thr", default_thr))
        self._out_clear = float(hp.get("out_clear", 0.06))
        self._inw_cap = float(hp.get("inw_cap", 8.0))
        self._still_cap = float(hp.get("still_cap", 1.5))
        self._boot_latch_max_r = float(hp.get("boot_latch_max_r", 0.90))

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
        self._r_slow_start = 0.0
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
            if gate.version >= 6:
                assert gate._in_dim == 12
                assert len(gate.W2) == gate._g_dim and gate._g_dim >= 1
                assert all(len(row) == gate._h_dim for row in gate.W2)
                assert len(gate.b2) == gate._g_dim
                assert len(gate.W3) == gate._g_dim
            elif gate.version == 5:
                assert gate._in_dim == 7
                assert len(gate.W2) == gate._g_dim and gate._g_dim >= 1
                assert all(len(row) == gate._h_dim for row in gate.W2)
                assert len(gate.b2) == gate._g_dim
                assert len(gate.W3) == gate._g_dim
            else:
                assert len(gate.W2) == gate._h_dim and gate._g_dim >= 1
                assert all(len(row) == gate._g_dim for row in gate.W2)
                assert len(gate.b2) == gate._g_dim
                assert len(gate.W3) == gate._g_dim
                if gate.version >= 4:
                    assert gate._in_dim == 8
                elif gate.version >= 2:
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

    def _features_v4(self, nx, ny, now):
        r = math.hypot(nx, ny)
        if self._prev_now is None:
            self._peak = r
            self._trough = r
            self._r_slow_start = r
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
                    self._r_slow_start = r
                elif r > self._r_slow_start:
                    self._r_slow_start = r

                # Track excursion peak; trough rides up to any new peak so a
                # slow monotonic creep-down from the rim keeps out_rise == 0.
                if r >= self._peak:
                    self._peak = r
                    self._trough = r
                if r < 0.10:
                    self._peak = r
                    self._trough = r
                if r < self._trough:
                    self._trough = r
                if self._inw_ewma > 0.8:
                    self._trough = r

                if (r - self._trough) > self._out_clear and self._out_ewma > 0.12:
                    self._peak = max(r, self._trough)
                    self._r_slow_start = r
                    self._inw_hist.clear()
            elif dt >= 1.0 or dt < 0.0:
                self._smooth_p = (nx, ny)
                self._pos_hist.clear()
                self._pos_hist.append((now, nx, ny))
                self._inw_ewma = 0.0
                self._out_ewma = 0.0
                self._slow_since = now
                self._r_slow_start = r
                self._inw_hist.clear()
                spd_fir = 0.0
            else:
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
        creep_drop = max(0.0, self._r_slow_start - r)
        return [
            r,
            peak_drop,
            min(inw_recent, self._inw_cap),
            still_time,
            out_rise,
            spd_fir,
            creep_drop,
            self.last_p_rest,
        ]

    def _features_v6(self, nx, ny, now):
        """12D causal features (v4 + 2D tangential speed + axis-aware X/Y) + raw aux for guardrails."""
        r = math.hypot(nx, ny)
        if self._prev_now is None:
            self._peak = r
            self._trough = r
            self._r_slow_start = r
            self._smooth_p = (nx, ny)
            self._slow_since = now
            self._pos_hist.clear()
            self._pos_hist.append((now, nx, ny))
            # Boot latched when starting hands-off (below rim); un-gates in ~15 ms on first move.
            self.last_p_rest = 1.0 if r < self._boot_latch_max_r else 0.0
            spd_fir = spd_tan = spd_x = spd_y = 0.0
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
                span = max(0.03, now - self._pos_hist[0][0])

                sr = math.hypot(sx, sy)
                ux, uy = (sx / sr, sy / sr) if sr > 0.05 else (0.0, 1.0)
                tx_v, ty_v = -uy, ux

                disp = disp_x = disp_y = disp_tan = 0.0
                for _, px, py in self._pos_hist:
                    dx, dy = px - x0, py - y0
                    d2 = math.hypot(dx, dy)
                    if d2 > disp:
                        disp = d2
                    if abs(dx) > disp_x:
                        disp_x = abs(dx)
                    if abs(dy) > disp_y:
                        disp_y = abs(dy)
                    dtan = abs(dx * tx_v + dy * ty_v)
                    if dtan > disp_tan:
                        disp_tan = dtan
                spd_fir = disp / span
                spd_x = disp_x / span
                spd_y = disp_y / span
                spd_tan = disp_tan / span

                rv = (r - self._prev_r) / dt_eff
                a50 = 1.0 - math.exp(-dt_eff / 0.05)
                self._inw_ewma += a50 * (max(0.0, -rv) - self._inw_ewma)
                self._out_ewma += a50 * (max(0.0, rv) - self._out_ewma)

                if spd_fir > self._spd_thr:
                    self._slow_since = now
                    self._r_slow_start = r
                elif r > self._r_slow_start:
                    self._r_slow_start = r

                if r >= self._peak:
                    self._peak = r
                    self._trough = r
                if r < 0.10:
                    self._peak = r
                    self._trough = r
                if r < self._trough:
                    self._trough = r
                if self._inw_ewma > 0.8:
                    self._trough = r

                if (r - self._trough) > self._out_clear and self._out_ewma > 0.12:
                    self._peak = max(r, self._trough)
                    self._r_slow_start = r
                    self._inw_hist.clear()
            elif dt >= 1.0 or dt < 0.0:
                self._smooth_p = (nx, ny)
                self._pos_hist.clear()
                self._pos_hist.append((now, nx, ny))
                self._inw_ewma = 0.0
                self._out_ewma = 0.0
                self._slow_since = now
                self._r_slow_start = r
                self._inw_hist.clear()
                spd_fir = spd_tan = spd_x = spd_y = 0.0
            else:
                x0, y0 = self._pos_hist[0][1], self._pos_hist[0][2]
                span = max(0.03, now - self._pos_hist[0][0])
                sx, sy = self._smooth_p
                sr = math.hypot(sx, sy)
                ux, uy = (sx / sr, sy / sr) if sr > 0.05 else (0.0, 1.0)
                tx_v, ty_v = -uy, ux
                disp = disp_x = disp_y = disp_tan = 0.0
                for _, px, py in self._pos_hist:
                    dx, dy = px - x0, py - y0
                    d2 = math.hypot(dx, dy)
                    if d2 > disp:
                        disp = d2
                    if abs(dx) > disp_x:
                        disp_x = abs(dx)
                    if abs(dy) > disp_y:
                        disp_y = abs(dy)
                    dtan = abs(dx * tx_v + dy * ty_v)
                    if dtan > disp_tan:
                        disp_tan = dtan
                spd_fir = disp / span
                spd_x = disp_x / span
                spd_y = disp_y / span
                spd_tan = disp_tan / span

        self._prev_r = r
        self._prev_now = now
        self._prev_p = (nx, ny)

        self._inw_hist.append((now, self._inw_ewma))
        while self._inw_hist and self._inw_hist[0][0] < now - self._inw_win:
            self._inw_hist.popleft()
        inw_recent = min(self._inw_cap, max(v for _t, v in self._inw_hist) if self._inw_hist else 0.0)
        still_time = now - self._slow_since
        peak_drop = max(0.0, self._peak - r)
        out_rise = max(0.0, r - self._trough)
        creep_drop = max(0.0, self._r_slow_start - r)
        x12 = [
            r,
            peak_drop,
            inw_recent / 5.0,
            min(still_time, self._still_cap) / self._still_cap,
            out_rise,
            min(spd_fir, 5.0) / 5.0,
            creep_drop,
            min(spd_tan, 5.0) / 5.0,
            abs(nx),
            abs(ny),
            min(spd_x, 5.0) / 5.0,
            min(spd_y, 5.0) / 5.0,
        ]
        return x12, (r, still_time, spd_fir, self.last_p_rest)

    def _predict_p_rest_hybrid(self, x, r, still_s, spd_fir, prev_p_rest):
        """Structured Hybrid forward pass shared by v5 (7D) and v6 (12D)."""
        h1 = [
            math.tanh(self.b1[i] + sum(self.W1[i][j] * x[j] for j in range(self._in_dim)))
            for i in range(self._h_dim)
        ]
        h2 = [
            math.tanh(self.b2[k] + sum(self.W2[k][i] * h1[i] for i in range(self._h_dim)))
            for k in range(self._g_dim)
        ]
        entry_logit = self.b3 + sum(self.W3[k] * h2[k] for k in range(self._g_dim))

        lp = self._latch
        g_entry_raw = math.tanh(float(lp.get("entry_scale", 0.5)) * entry_logit)
        h_not_rim = math.tanh(
            float(lp.get("rim_w_r", -20.0)) * r + float(lp.get("rim_b", 18.4))
        )
        g0 = math.tanh(
            float(lp.get("g0_w_entry", 3.0)) * g_entry_raw
            + float(lp.get("g0_w_rim", 3.0)) * h_not_rim
            + float(lp.get("g0_b", -3.0))
        )

        h5 = math.tanh(
            float(lp.get("ctr_w_r", -10.0)) * r + float(lp.get("ctr_b", 4.0))
        )
        h6 = math.tanh(
            float(lp.get("long_w_still", 2.5)) * still_s
            + float(lp.get("long_w_spd", -10.0)) * spd_fir
            + float(lp.get("long_b", -5.5))
        )
        g1 = math.tanh(
            float(lp.get("g1_w_ctr", 3.0)) * h5
            + float(lp.get("g1_w_long", 3.0)) * h6
            + float(lp.get("g1_b", -4.0))
        )

        h7 = math.tanh(
            float(lp.get("w_prev", 6.0)) * prev_p_rest
            + float(lp.get("w_spd", -12.5)) * spd_fir
            + float(lp.get("b_latch", -2.5))
        )
        g2 = math.tanh(
            float(lp.get("g_scale", 4.0)) * h7 + float(lp.get("g_bias", -1.5))
        )

        logit = (
            float(lp.get("or_w_g0", 5.0)) * g0
            + float(lp.get("or_w_g1", 4.0)) * g1
            + float(lp.get("or_w_g2", 5.0)) * g2
            + float(lp.get("or_bias", 9.0))
        )
        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def _predict_p_rest_v5(self, f_v4):
        """Legacy v5 wrapper delegating to `_predict_p_rest_hybrid`."""
        x = [
            f_v4[0],
            f_v4[1],
            f_v4[2] / 5.0,
            min(f_v4[3], self._still_cap) / self._still_cap,
            f_v4[4],
            min(f_v4[5], 5.0) / 5.0,
            f_v4[6],
        ]
        return self._predict_p_rest_hybrid(x, f_v4[0], f_v4[3], f_v4[5], f_v4[7])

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
        if self.version >= 6:
            x12, aux = self._features_v6(nx, ny, now)
            p_rest = self._predict_p_rest_hybrid(x12, *aux)
        elif self.version == 5:
            f = self._features_v4(nx, ny, now)
            p_rest = self._predict_p_rest_v5(f)
        elif self.version == 4:
            f = self._features_v4(nx, ny, now)
            p_rest = self._predict_p_rest(f)
        elif self.version == 3:
            f = self._features_v3(nx, ny, now)
            p_rest = self._predict_p_rest(f)
        elif self.version == 2:
            f = self._features_v2(nx, ny, now)
            p_rest = self._predict_p_rest(f)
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

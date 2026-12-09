"""Tests for the NN temporal gate (identity circle fit for simplicity).

Run:  ..\\.venv\\Scripts\\python.exe test_nn_gate.py
"""
import math
import random
import unittest
from pathlib import Path

from nn_gate import NNGateCorrector

DT = 0.03


def make_gate():
    gate = NNGateCorrector.from_weights_file(
        Path(__file__).with_name("nn_weights.json"),
        center_x=0.0, center_y=0.0, radius_x=1.0, radius_y=1.0,
        deadzone=0.10)
    assert gate is not None, "nn_weights.json must load"
    return gate


def feed(gate, points, t0=0.0, dt=DT):
    outs = []
    t = t0
    for (x, y) in points:
        outs.append(gate.correct(x, y, now=t))
        t += dt
    return outs, t


def move(p0, p1, secs, dt=DT):
    n = max(2, int(round(secs / dt)))
    return [tuple(p0[k] + (p1[k] - p0[k]) * (i + 1) / n for k in range(2))
            for i in range(n)]


class TestNNGate(unittest.TestCase):
    def test_hold_direction_no_false_rest(self):
        gate = make_gate()
        pts = move((0, 0), (0, 0.74), 0.3) + [(0, 0.74)] * int(2.0 / DT)
        outs, _ = feed(gate, pts)
        for (ox, oy) in outs[-20:]:
            self.assertGreater(oy, 0.5)  # still driving output while held
        self.assertLess(gate.last_p_rest, 0.5)

    def test_flick_release_rest_activates(self):
        gate = make_gate()
        pts = (move((0, 0), (0, 1.0), 0.3)
               + [(0, 0.85), (0, 0.72)]          # snap back fast
               + [(0, 0.72)] * int(1.0 / DT))    # settled stuck point
        outs, _ = feed(gate, pts)
        self.assertGreater(gate.last_p_rest, 0.5)
        self.assertLess(math.hypot(*outs[-1]), 0.05)

    def test_hard_flick_resets_quickly(self):
        """Hard flick release should zero out within ~160 ms of stopping."""
        for dt in (1.0 / 60.0, 1.0 / 125.0):
            gate = make_gate()
            pts = (move((0, 0), (0, 1.0), 0.25, dt=dt)
                   + move((0, 1.0), (0, 0.40), 0.08, dt=dt)
                   + [(0, 0.40)] * int(2.0 / dt))
            t = 0.0
            stop_t = 0.33
            reset_t = None
            for x, y in pts:
                gate.correct(x, y, now=t)
                if t >= stop_t and reset_t is None and gate.last_p_rest > 0.5:
                    reset_t = t - stop_t
                t += dt
            self.assertIsNotNone(reset_t)
            self.assertLess(reset_t, 0.16)

    def test_flick_release_stays_latched_past_3s(self):
        """Regression test: stuck rest outside r=0.35 must not unlatch at t=3s."""
        for dt in (1.0 / 30.0, 1.0 / 125.0):
            gate = make_gate()
            pts = (move((0, 0), (0, 1.0), 0.25, dt=dt)
                   + move((0, 1.0), (0, 0.72), 0.08, dt=dt)
                   + [(0, 0.72)] * int(10.0 / dt))
            outs, _ = feed(gate, pts, dt=dt)
            self.assertGreater(gate.last_p_rest, 0.9)
            self.assertLess(math.hypot(*outs[-1]), 0.02)

    def test_post_rest_creeping_drift_stays_latched(self):
        """Slow outward pot creep after settling must not break the rest latch."""
        dt = 1.0 / 125.0
        gate = make_gate()
        pts = (move((0, 0), (0, 1.0), 0.25, dt=dt)
               + move((0, 1.0), (0, 0.15), 0.10, dt=dt)
               + [(0, 0.15)] * int(1.0 / dt)
               + move((0, 0.15), (-0.063, 0.45), 10.0, dt=dt))
        t = 0.0
        min_p = 1.0
        for x, y in pts:
            gate.correct(x, y, now=t)
            if t >= 1.0:
                min_p = min(min_p, gate.last_p_rest)
            t += dt
        self.assertGreater(min_p, 0.9)

    def test_unflicked_creeping_drift_captures(self):
        """Gradual un-flicked creep to (-0.063, +0.330) must be zeroed out."""
        dt = 1.0 / 60.0
        gate = make_gate()
        pts = (move((0.0, 0.05), (-0.063, 0.330), 5.0, dt=dt)
               + [(-0.063, 0.330)] * int(2.0 / dt))
        outs, _ = feed(gate, pts, dt=dt)
        self.assertGreater(gate.last_p_rest, 0.85)
        self.assertLess(math.hypot(*outs[-1]), 0.04)

    def test_regrab_wakes_up_quickly(self):
        """Moving outward or tangentially from long stuck rest must un-gate fast."""
        dt = 1.0 / 125.0
        for target in ((0.0, 0.88), (0.30, 0.65)):
            gate = make_gate()
            pts = (move((0, 0), (0, 1.0), 0.25, dt=dt)
                   + move((0, 1.0), (0, 0.72), 0.08, dt=dt)
                   + [(0, 0.72)] * int(5.0 / dt))
            _, t1 = feed(gate, pts, dt=dt)
            self.assertGreater(gate.last_p_rest, 0.9)

            regrab = (move((0, 0.72), target, 0.20, dt=dt)
                      + [target] * int(1.0 / dt))
            wake_t = None
            t = t1
            for x, y in regrab:
                gate.correct(x, y, now=t)
                if wake_t is None and gate.last_p_rest < 0.5:
                    wake_t = t - t1
                t += dt
            self.assertIsNotNone(wake_t)
            self.assertLess(wake_t, 0.08)
            self.assertLess(gate.last_p_rest, 0.1)

    def test_hold_partial_after_flick_no_false_rest(self):
        """Pulling back from rim then pushing outward to partial hold must not rest."""
        dt = 1.0 / 125.0
        gate = make_gate()
        pts = (move((0, 0), (0, 1.0), 0.3, dt=dt)
               + move((0, 1.0), (0, 0.30), 0.15, dt=dt)
               + move((0, 0.30), (0, 0.55), 0.3, dt=dt)
               + [(0, 0.55)] * int(3.0 / dt))
        outs, _ = feed(gate, pts, dt=dt)
        for (ox, oy) in outs[-50:]:
            self.assertGreater(oy, 0.4)
        self.assertLess(gate.last_p_rest, 0.1)

    def test_slow_ease_hold_no_false_rest(self):
        """Slowly easing back and holding partial deflection must not rest."""
        dt = 1.0 / 125.0
        gate = make_gate()
        pts = (move((0, 0), (0, 1.0), 0.3, dt=dt)
               + move((0, 1.0), (0, 0.55), 1.2, dt=dt)
               + [(0, 0.55)] * int(3.0 / dt))
        outs, _ = feed(gate, pts, dt=dt)
        for (ox, oy) in outs[-50:]:
            self.assertGreater(oy, 0.4)
        self.assertLess(gate.last_p_rest, 0.1)

    def test_boot_stuck_near_center_activates(self):
        """Gentle center-settle branch activates after >2.2 s when stuck near center."""
        dt = 1.0 / 60.0
        gate = make_gate()
        pts = [(0.0, 0.25)] * int(4.0 / dt)
        outs, _ = feed(gate, pts, dt=dt)
        self.assertGreater(gate.last_p_rest, 0.85)
        self.assertLess(math.hypot(*outs[-1]), 0.05)

    def test_noisy_pot_stays_resting_across_rates(self):
        """Small ADC jitter while resting must not knock the gate out of rest (30-125 Hz)."""
        for dt in (1.0 / 30.0, 1.0 / 125.0):
            rng = random.Random(42)
            gate = make_gate()
            pts = (move((0, 0), (0, 1.0), 0.25, dt=dt)
                   + move((0, 1.0), (0, 0.72), 0.08, dt=dt)
                   + [(rng.gauss(0.0, 0.002), 0.72 + rng.gauss(0.0, 0.002))
                      for _ in range(int(4.0 / dt))])
            t = 0.0
            min_settled_p = 1.0
            for x, y in pts:
                gate.correct(x, y, now=t)
                if t >= 1.5:
                    min_settled_p = min(min_settled_p, gate.last_p_rest)
                t += dt
            self.assertGreater(min_settled_p, 0.9)

    def test_circle_rotation_no_rest(self):
        gate = make_gate()
        pts = [(0.9 * math.cos(2 * math.pi * i / 30),
                0.9 * math.sin(2 * math.pi * i / 30)) for i in range(60)]
        outs, _ = feed(gate, pts)
        for (ox, oy) in outs:
            self.assertGreater(math.hypot(ox, oy), 0.5)
        self.assertLess(gate.last_p_rest, 0.5)

    def test_missing_weights_returns_none(self):
        gate = NNGateCorrector.from_weights_file(
            Path(__file__).with_name("does_not_exist.json"))
        self.assertIsNone(gate)


if __name__ == "__main__":
    unittest.main(verbosity=2)

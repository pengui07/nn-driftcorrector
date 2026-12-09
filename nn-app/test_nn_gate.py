"""Tests for the NN temporal gate (identity circle fit for simplicity).

Run:  ..\\.venv\\Scripts\\python.exe test_nn_gate.py
"""
import math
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


def feed(gate, points, t0=0.0):
    outs = []
    t = t0
    for (x, y) in points:
        outs.append(gate.correct(x, y, now=t))
        t += DT
    return outs, t


def move(p0, p1, secs):
    n = max(2, int(secs / DT))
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

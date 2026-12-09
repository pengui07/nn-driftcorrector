"""Unit tests for the correction math. Run:  py -3.12 test_correction.py"""

import unittest

import math

from correction import (
    AdaptiveAxisCorrection,
    AxisCorrection,
    CircleCorrector,
    StickConfig,
    deadzone_from_jitter,
    fit_circle,
    jitter_stats,
    suggest_from_returns,
    suggest_from_samples,
)


class TestHealthyAxis(unittest.TestCase):
    def setUp(self):
        self.ax = AxisCorrection(center=0.0, deadzone=0.10)

    def test_centre_is_zero(self):
        self.assertEqual(self.ax.correct(0.0), 0.0)

    def test_inside_deadzone_is_zero(self):
        self.assertEqual(self.ax.correct(0.09), 0.0)
        self.assertEqual(self.ax.correct(-0.09), 0.0)

    def test_deadzone_rescales_to_full_range(self):
        # (0.55 - 0.10) / (1 - 0.10) = 0.5
        self.assertAlmostEqual(self.ax.correct(0.55), 0.5)
        self.assertAlmostEqual(self.ax.correct(-0.55), -0.5)

    def test_full_deflection_preserved(self):
        self.assertAlmostEqual(self.ax.correct(1.0), 1.0)
        self.assertAlmostEqual(self.ax.correct(-1.0), -1.0)


class TestDamagedYAxis(unittest.TestCase):
    """Pot rests at +0.20 (drift up) instead of 0."""

    def setUp(self):
        self.ax = AxisCorrection(center=0.20, deadzone=0.15)

    def test_measured_rest_point_is_zero(self):
        self.assertEqual(self.ax.correct(0.20), 0.0)

    def test_full_deflection_still_reaches_extremes(self):
        self.assertAlmostEqual(self.ax.correct(1.0), 1.0)
        self.assertAlmostEqual(self.ax.correct(-1.0), -1.0)

    def test_small_movement_above_rest(self):
        # (0.35-0.20)/(1-0.20) = 0.1875 -> (0.1875-0.15)/0.85 = 0.0441...
        self.assertAlmostEqual(self.ax.correct(0.35), 0.0441, places=3)

    def test_downward_movement_from_rest(self):
        # (0.0-0.20)/(0.20-(-1.0)) = -0.1667 -> -(0.1667-0.15)/0.85 = -0.0196...
        self.assertAlmostEqual(self.ax.correct(0.0), -0.0196, places=3)

    def test_drift_is_cancelled_before_deadzone(self):
        # A raw reading still drifting around the rest point must read 0.
        for raw in (0.16, 0.18, 0.20, 0.22, 0.24):
            self.assertEqual(self.ax.correct(raw), 0.0, f"raw={raw}")

    def test_reduced_travel_on_damaged_side(self):
        # Pot only reaches +0.85 at full push; calibration records that,
        # and full push must still produce +1.0.
        ax = AxisCorrection(center=0.20, deadzone=0.10, range_max=0.85)
        self.assertAlmostEqual(ax.correct(0.85), 1.0)


class TestSuggestFromSamples(unittest.TestCase):
    def test_stable_drift(self):
        center, dz = suggest_from_samples([0.18] * 50)
        self.assertAlmostEqual(center, 0.18)
        self.assertEqual(dz, 0.10)  # floor: spread 0 + margin 0.05 -> min 0.10

    def test_wobbly_return_point(self):
        samples = [0.10, 0.30] * 25  # returns anywhere in 0.10..0.30
        center, dz = suggest_from_samples(samples)
        self.assertAlmostEqual(center, 0.20)
        self.assertGreater(dz, 0.10)

    def test_empty_samples(self):
        center, dz = suggest_from_samples([])
        self.assertEqual((center, dz), (0.0, 0.10))

    def test_deadzone_clamped(self):
        _, dz = suggest_from_samples([-1.0, 1.0] * 10)
        self.assertLessEqual(dz, 0.40)


class TestSuggestFromReturns(unittest.TestCase):
    def test_stuck_at_same_point_both_directions(self):
        # Observed on the real controller: hands off after exercise,
        # LY rests rock-steady at +0.633.
        center, dz = suggest_from_returns([0.633, 0.633])
        self.assertAlmostEqual(center, 0.633)
        self.assertEqual(dz, 0.10)  # min_dz floor

    def test_extreme_centre_cancels_drift(self):
        ax = AxisCorrection(center=0.633, deadzone=0.10)
        self.assertEqual(ax.correct(0.633), 0.0)
        self.assertAlmostEqual(ax.correct(1.0), 1.0)
        self.assertAlmostEqual(ax.correct(-1.0), -1.0)

    def test_hysteresis_wide_return_spread(self):
        # Returns to +0.40 after up, -0.20 after down: centre +0.10,
        # up-side deviation 0.30/0.90 = 0.333 -> dz 0.333+0.04 = 0.373.
        center, dz = suggest_from_returns([0.40, -0.20])
        self.assertAlmostEqual(center, 0.10)
        self.assertAlmostEqual(dz, 0.373, places=3)

    def test_deadzone_set_by_worst_return(self):
        # With the suggested settings, *both* return points output 0.
        center, dz = suggest_from_returns([0.40, -0.20])
        ax = AxisCorrection(center=center, deadzone=dz)
        self.assertEqual(ax.correct(0.40), 0.0)
        self.assertEqual(ax.correct(-0.20), 0.0)

    def test_empty_returns(self):
        self.assertEqual(suggest_from_returns([]), (0.0, 0.10))


class TestJitter(unittest.TestCase):
    def test_zero_jitter_observed_on_real_controller(self):
        stats = jitter_stats([0.6388] * 932)
        self.assertEqual(stats["range"], 0.0)
        self.assertEqual(stats["stdev"], 0.0)
        self.assertAlmostEqual(stats["median"], 0.6388)

    def test_zero_jitter_gives_floor_deadzone(self):
        self.assertEqual(deadzone_from_jitter([0.6388] * 100), 0.04)

    def test_one_lsb_wobble_stays_small(self):
        samples = [0.0445, 0.0457] * 50
        stats = jitter_stats(samples)
        self.assertLess(stats["range"], 0.01)
        self.assertEqual(deadzone_from_jitter(samples), 0.04)

    def test_real_jitter_widens_deadzone(self):
        samples = [0.48, 0.52] * 50  # p95 deviation 0.02 -> 2*0.02+0.02
        self.assertAlmostEqual(deadzone_from_jitter(samples), 0.06)


class TestAdaptiveCentre(unittest.TestCase):
    """Measured returns on the real pot: +0.725 after up, -0.793 after down."""

    def test_learns_stuck_return_point_after_settling(self):
        ax = AdaptiveAxisCorrection(center=-0.034, deadzone=0.04,
                                    settle_secs=0.7)
        # Flick up and release: settles stuck at +0.72.
        out = ax.correct(0.72, now=0.0)
        self.assertGreater(out, 0.5)  # still drifting before it settles
        ax.correct(0.72, now=0.5)
        out = ax.correct(0.72, now=0.8)  # >0.7 s perfectly still
        self.assertEqual(out, 0.0)
        self.assertAlmostEqual(ax.center, 0.72)

    def test_then_full_sensitivity_from_new_centre(self):
        ax = AdaptiveAxisCorrection(center=0.72, deadzone=0.04,
                                    settle_secs=0.7)
        self.assertEqual(ax.correct(0.72, now=0.0), 0.0)
        self.assertAlmostEqual(ax.correct(1.0, now=0.1), 1.0)
        self.assertAlmostEqual(ax.correct(-1.0, now=0.2), -1.0)

    def test_down_stuck_point_learned_too(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.7)
        ax.correct(-0.79, now=0.0)
        self.assertEqual(ax.correct(-0.79, now=1.0), 0.0)
        self.assertAlmostEqual(ax.center, -0.79)

    def test_movement_resets_settle_timer(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.7)
        ax.correct(0.72, now=0.0)
        ax.correct(0.80, now=0.5)   # moved: timer restarts
        ax.correct(0.72, now=0.6)   # moved back: timer restarts
        out = ax.correct(0.72, now=1.0)  # only 0.4 s still: not learned
        self.assertNotEqual(ax.center, 0.72)
        self.assertGreater(out, 0.5)

    def test_lsb_wobble_does_not_reset_timer(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.7, still_eps=0.01)
        ax.correct(0.720, now=0.0)
        ax.correct(0.725, now=0.4)  # 1-LSB wobble inside still_eps
        out = ax.correct(0.721, now=0.8)
        self.assertEqual(out, 0.0)

    def test_full_deflection_hold_is_not_absorbed(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.7)
        ax.correct(1.0, now=0.0)
        out = ax.correct(1.0, now=5.0)
        self.assertAlmostEqual(out, 1.0)
        self.assertEqual(ax.center, 0.0)

    def test_snap_back_release_recentres_quickly(self):
        # Letting go: stick snaps from full up toward centre fast,
        # then stops dead still at the stuck point +0.72. The release
        # signature should re-centre after the short debounce, long
        # before the 0.8 s fallback settle time.
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.8)
        ax.correct(1.0, now=0.00)    # fully up
        out = ax.correct(0.72, now=0.02)  # snap back (fast, toward centre)
        self.assertGreater(out, 0.5)      # not yet re-centred
        out = ax.correct(0.72, now=0.10)  # still, inside debounce
        self.assertGreater(out, 0.5)
        out = ax.correct(0.72, now=0.20)  # 0.18 s still after snap-back
        self.assertEqual(out, 0.0)
        self.assertAlmostEqual(ax.center, 0.72)

    def test_slow_approach_has_no_fast_release(self):
        # Deliberate slow deflection to +0.30, then held: no snap-back,
        # so no quick re-centre; only the long fallback would learn it.
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.8)
        t = 0.0
        v = 0.0
        while v < 0.30:  # slow ease-in, 0.6 units/sec
            v = min(0.30, v + 0.03)
            t += 0.05
            ax.correct(v, now=t)
        out = ax.correct(0.30, now=t + 0.30)  # held still 0.3 s
        self.assertGreater(out, 0.2)          # slow walk still registered
        self.assertEqual(ax.center, 0.0)

    def test_push_away_cancels_pending_release(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.8)
        ax.correct(1.0, now=0.00)
        ax.correct(0.72, now=0.02)  # snap back: fast-return seen
        ax.correct(0.90, now=0.06)  # user pushes up again: cancels
        out = ax.correct(0.90, now=0.30)  # still, but no valid release
        self.assertGreater(out, 0.5)
        self.assertEqual(ax.center, 0.0)

    def test_no_adaptation_before_settle_time(self):
        ax = AdaptiveAxisCorrection(center=0.0, deadzone=0.04,
                                    settle_secs=0.7)
        ax.correct(0.72, now=0.0)
        ax.correct(0.72, now=0.69)
        self.assertEqual(ax.center, 0.0)


def _ellipse_points(cx, cy, rx, ry, revs=4, per_rev=90):
    pts = []
    for i in range(revs * per_rev):
        a = 2 * math.pi * i / per_rev
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


class TestCircleFit(unittest.TestCase):
    def test_recovers_ellipse_centre_and_radii(self):
        fit = fit_circle(_ellipse_points(0.10, -0.20, 0.88, 0.74))
        self.assertAlmostEqual(fit.center_x, 0.10, delta=0.03)
        self.assertAlmostEqual(fit.center_y, -0.20, delta=0.03)
        self.assertAlmostEqual(fit.radius_x, 0.88, delta=0.03)
        self.assertAlmostEqual(fit.radius_y, 0.74, delta=0.03)

    def test_unit_circle(self):
        fit = fit_circle(_ellipse_points(0.0, 0.0, 1.0, 1.0))
        self.assertAlmostEqual(fit.radius_x, 1.0, delta=0.02)
        self.assertAlmostEqual(fit.radius_y, 1.0, delta=0.02)


class TestCircleCorrector(unittest.TestCase):
    def setUp(self):
        self.cc = CircleCorrector(center_x=0.10, center_y=-0.20,
                                  radius_x=0.88, radius_y=0.74,
                                  deadzone=0.10, settle_secs=0.8)

    def test_preserves_circle_during_rotation(self):
        # Rotating continuously: output stays on the unit circle and
        # never falls into rest (2D speed never settles).
        t = 0.0
        for (x, y) in _ellipse_points(0.10, -0.20, 0.88, 0.74,
                                      revs=2, per_rev=36):
            ox, oy = self.cc.correct(x, y, now=t)
            r = math.hypot(ox, oy)
            self.assertAlmostEqual(r, 1.0, delta=0.05,
                                   msg=f"point ({x:.2f},{y:.2f}) t={t:.2f}")
            t += 0.03

    def test_inside_circle_deadzone_is_zero(self):
        ox, oy = self.cc.correct(0.10, -0.20, now=0.0)  # fitted centre
        self.assertEqual((ox, oy), (0.0, 0.0))

    def _release_at_stuck_point(self):
        """Full up, snap back fast to the stuck point, settle -> rest."""
        self.cc.correct(0.10, 0.54, now=0.00)   # top of fitted circle (r=1)
        self.cc.correct(0.10, 0.40, now=0.03)   # snap inward fast, stops
        return self.cc.correct(0.10, 0.40, now=0.35)  # still >0.25 s debounce

    def test_release_settle_snaps_to_zero(self):
        self.cc.correct(0.10, 0.54, now=0.00)
        self.cc.correct(0.10, 0.40, now=0.03)   # fast inward snap-back
        out = self.cc.correct(0.10, 0.40, now=0.10)   # still < debounce
        self.assertNotEqual(out, (0.0, 0.0))
        out = self.cc.correct(0.10, 0.40, now=0.35)   # settled: rest
        self.assertEqual(out, (0.0, 0.0))

    def test_hold_single_direction_no_false_reset(self):
        # Push OUTWARD to a held deflection (run/sprint), hold still
        # for seconds: must never reset. This was the reported bug.
        self.cc.correct(0.10, -0.20, now=0.0)   # fitted centre
        self.cc.correct(0.10, 0.10, now=0.1)    # push up fast (outward)
        self.cc.correct(0.10, 0.35, now=0.2)    # keep pushing out, r=0.74
        for t in (0.5, 1.0, 2.0, 4.0):
            ox, oy = self.cc.correct(0.10, 0.35, now=t)
            self.assertGreater(oy, 0.5, f"held direction reset at t={t}")

    def test_hold_at_gate_no_reset(self):
        self.cc.correct(0.10, -0.20, now=0.0)
        self.cc.correct(0.10, 0.54, now=0.1)    # full up at the gate
        for t in (0.5, 1.5, 3.0):
            ox, oy = self.cc.correct(0.10, 0.54, now=t)
            self.assertGreater(oy, 0.9, f"gate hold reset at t={t}")

    def test_slow_ease_back_and_hold_no_reset(self):
        # Ease back slowly from full up and hold at partial deflection:
        # no fast inward speed, so no release signature.
        self.cc.correct(0.10, 0.54, now=0.0)
        t, y = 0.0, 0.54
        while y > 0.35:
            y = max(0.35, y - 0.03)
            t += 0.2  # slow: radial speed ~0.2/s, below threshold
            self.cc.correct(0.10, y, now=t)
        for dt in (0.3, 1.0, 2.0):
            ox, oy = self.cc.correct(0.10, 0.35, now=t + dt)
            self.assertGreater(oy, 0.5, f"slow hold reset after {dt}s still")

    def test_small_radius_long_fallback(self):
        # Loaded already stuck at a *small* offset, never moved: the
        # long fallback anchors it (but not before ~3 s).
        out = self.cc.correct(0.10, -0.05, now=0.0)  # r=0.20
        self.assertNotEqual(out, (0.0, 0.0))
        out = self.cc.correct(0.10, -0.05, now=1.0)
        self.assertNotEqual(out, (0.0, 0.0))
        out = self.cc.correct(0.10, -0.05, now=3.2)
        self.assertEqual(out, (0.0, 0.0))

    def test_moving_away_from_anchor_resumes(self):
        self.assertEqual(self._release_at_stuck_point(), (0.0, 0.0))
        # Small move within deadzone of anchor: still rest.
        self.assertEqual(self.cc.correct(0.10, 0.43, now=0.45), (0.0, 0.0))
        # Larger move: resumes radial mapping vs fit centre.
        ox, oy = self.cc.correct(0.10, 0.55, now=0.55)
        self.assertGreater(oy, 0.3)

    def test_config_mode_defaults_and_round_trip(self):
        cfg = StickConfig.from_dict({})  # old configs have no circle keys
        self.assertEqual(cfg.mode, "adaptive")
        self.assertEqual(cfg.circle_radius_x, 1.0)
        cfg.mode = "circle"
        cfg.circle_center_y = -0.2
        cfg2 = StickConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg2.mode, "circle")
        self.assertAlmostEqual(cfg2.circle_center_y, -0.2)


class TestConfigRoundTrip(unittest.TestCase):
    def test_dict_round_trip(self):
        cfg = StickConfig()
        cfg.left_y.center = 0.21
        cfg.left_y.deadzone = 0.27
        cfg2 = StickConfig.from_dict(cfg.to_dict())
        self.assertAlmostEqual(cfg2.left_y.center, 0.21)
        self.assertAlmostEqual(cfg2.left_y.deadzone, 0.27)

    def test_adaptive_fields_round_trip_and_default(self):
        # Old config files (pre-adaptive) must load with adaptive ON.
        cfg = StickConfig.from_dict({"left_y": {"center": -0.034,
                                                "deadzone": 0.5}})
        self.assertTrue(cfg.adaptive_enabled)
        self.assertAlmostEqual(cfg.adaptive_settle_secs, 0.8)
        cfg.adaptive_settle_secs = 1.5
        cfg2 = StickConfig.from_dict(cfg.to_dict())
        self.assertAlmostEqual(cfg2.adaptive_settle_secs, 1.5)

    def test_from_dict_tolerates_missing_keys(self):
        cfg = StickConfig.from_dict({"left_y": {"center": -0.15}})
        self.assertAlmostEqual(cfg.left_y.center, -0.15)
        self.assertAlmostEqual(cfg.left_y.deadzone, 0.10)  # axis default


if __name__ == "__main__":
    unittest.main(verbosity=2)

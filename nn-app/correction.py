"""Correction math for a damaged potentiometer stick.

Pure Python, no I/O, so it can be unit-tested without a controller.

Model per axis (the fix for a pot that does not reset to centre):

1. Re-centre: subtract the *measured* resting value instead of assuming 0.
   A stick resting at +0.18 is treated as centre.
2. Re-scale each side separately, so full deflection still reaches +/-1.0
   even though the usable travel on one side is now shorter.
3. Axial deadzone with rescaling: values inside the deadzone become
   exactly 0, and the remaining travel is stretched back to full range.
   Axial = each axis independently. A radial (circular) deadzone would
   couple X and Y and eat diagonal movement; we do not want that when
   only the Y pot is damaged.
4. Optional response curve (exponent), applied after the deadzone.
"""

from dataclasses import dataclass, field
import math
import statistics
import time


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


def _sign(v):
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


@dataclass
class AxisCorrection:
    # Measured resting value of this axis when untouched (damaged pot
    # might rest at e.g. +0.18 rather than 0.0).
    center: float = 0.0
    # Fraction of (re-centred) travel around centre forced to exactly 0.
    deadzone: float = 0.10
    # Measured full-deflection extremes. Defaults assume a healthy pot.
    range_min: float = -1.0
    range_max: float = 1.0
    # 1.0 = linear. >1 = softer near centre, <1 = snappier near centre.
    exponent: float = 1.0

    def correct(self, raw: float) -> float:
        raw = clamp(float(raw))

        # 1+2. Re-centre on the measured rest point; rescale each side
        # by the travel actually available on that side.
        if raw >= self.center:
            span = max(0.05, self.range_max - self.center)
            v = (raw - self.center) / span
        else:
            span = max(0.05, self.center - self.range_min)
            v = (raw - self.center) / span
        v = clamp(v)

        # 3. Axial deadzone with rescaling back to full travel.
        a = abs(v)
        if a <= self.deadzone or self.deadzone >= 0.999:
            return 0.0
        v = _sign(v) * (a - self.deadzone) / (1.0 - self.deadzone)

        # 4. Optional response curve.
        if self.exponent != 1.0:
            v = _sign(v) * (abs(v) ** self.exponent)

        return clamp(v)

    def to_dict(self):
        return {
            "center": self.center,
            "deadzone": self.deadzone,
            "range_min": self.range_min,
            "range_max": self.range_max,
            "exponent": self.exponent,
        }

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(
            center=float(d.get("center", 0.0)),
            deadzone=float(d.get("deadzone", 0.10)),
            range_min=float(d.get("range_min", -1.0)),
            range_max=float(d.get("range_max", 1.0)),
            exponent=float(d.get("exponent", 1.0)),
        )


@dataclass
class StickConfig:
    """One AxisCorrection per stick axis.

    Left Y is the damaged pot: it gets a real centre offset + a wide
    deadzone (set by calibration). Everything else gets only a small
    standard deadzone, so healthy axes are barely touched.
    """

    left_x: AxisCorrection = field(
        default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.06)
    )
    left_y: AxisCorrection = field(
        default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.18)
    )
    right_x: AxisCorrection = field(
        default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.08)
    )
    right_y: AxisCorrection = field(
        default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.08)
    )
    # Adaptive centre mode (left stick): instead of one fixed centre +
    # a deadzone huge enough to cover every possible return point,
    # learn the centre again whenever the stick sits perfectly still
    # (jitter ~ 0) for `adaptive_settle_secs`. The deadzone then only
    # needs to cover measured jitter. Trade-off: a deliberate, perfectly
    # still slow deflection held longer than the settle time will be
    # learned as the new centre; raise the settle time if that matters.
    adaptive_enabled: bool = True
    adaptive_settle_secs: float = 0.8
    # Left-stick correction mode: "adaptive" (per-axis, above) or
    # "circle" (ellipse fit + radial mapping, below). Per-axis mapping
    # warps circular motion (axial deadzone squares small circles;
    # independent per-axis centres squash radii asymmetrically), so
    # circle mode preserves angles/radii for smooth rotation. The
    # right stick always uses its per-axis correction.
    mode: str = "adaptive"
    circle_center_x: float = 0.0
    circle_center_y: float = 0.0
    circle_radius_x: float = 1.0
    circle_radius_y: float = 1.0
    circle_deadzone: float = 0.10

    def to_dict(self):
        return {
            "left_x": self.left_x.to_dict(),
            "left_y": self.left_y.to_dict(),
            "right_x": self.right_x.to_dict(),
            "right_y": self.right_y.to_dict(),
            "adaptive_enabled": self.adaptive_enabled,
            "adaptive_settle_secs": self.adaptive_settle_secs,
            "mode": self.mode,
            "circle_center_x": self.circle_center_x,
            "circle_center_y": self.circle_center_y,
            "circle_radius_x": self.circle_radius_x,
            "circle_radius_y": self.circle_radius_y,
            "circle_deadzone": self.circle_deadzone,
        }

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(
            left_x=AxisCorrection.from_dict(d.get("left_x")),
            left_y=AxisCorrection.from_dict(d.get("left_y")),
            right_x=AxisCorrection.from_dict(d.get("right_x")),
            right_y=AxisCorrection.from_dict(d.get("right_y")),
            adaptive_enabled=bool(d.get("adaptive_enabled", True)),
            adaptive_settle_secs=float(d.get("adaptive_settle_secs", 0.8)),
            mode=str(d.get("mode", "adaptive")),
            circle_center_x=float(d.get("circle_center_x", 0.0)),
            circle_center_y=float(d.get("circle_center_y", 0.0)),
            circle_radius_x=float(d.get("circle_radius_x", 1.0)),
            circle_radius_y=float(d.get("circle_radius_y", 1.0)),
            circle_deadzone=float(d.get("circle_deadzone", 0.10)),
        )


def suggest_from_samples(samples, margin=0.05, min_dz=0.10, max_dz=0.40):
    """Turn hands-off resting samples into (center, deadzone) suggestions.

    center   = median resting value (robust to a stray bump).
    deadzone = 95th-percentile excursion around that centre, plus a
               margin, clamped. The deadzone only has to cover how
               much the *return point varies*, because the centre
               offset already absorbs the fixed part of the drift.
    """
    if not samples:
        return 0.0, min_dz
    center = statistics.median(samples)
    deviations = sorted(abs(s - center) for s in samples)
    # 95th percentile index (nearest-rank).
    idx = min(len(deviations) - 1, int(0.95 * len(deviations)))
    spread = deviations[idx]
    deadzone = clamp(spread_scaled(spread, center) + margin, min_dz, max_dz)
    return center, round(deadzone, 3)


def suggest_from_returns(returns, margin=0.04, min_dz=0.10, max_dz=0.50):
    """Suggest (center, deadzone) from measured return points per direction.

    `returns` is a list of resting values sampled after releasing the
    stick from full deflection in each direction, e.g.
    [after-full-up, after-full-down] for Y. Hysteresis means these can
    differ wildly (a bad pot might return to +0.63 after up but +0.10
    after down). One centre cannot be right for both, so:

    center   = midpoint of the return points
    deadzone = largest distance from that centre to any return point,
               converted into re-centred units (each side scaled by
               the travel available on that side), plus a margin.
               The deadzone *must* at least cover the farthest return
               point, or the stick will drift whenever it settles there.
    """
    vals = [v for v in returns if v is not None]
    if not vals:
        return 0.0, min_dz
    center = (max(vals) + min(vals)) / 2.0
    worst = 0.0
    for v in vals:
        if v >= center:
            dev = (v - center) / max(0.05, 1.0 - center)
        else:
            dev = (center - v) / max(0.05, center - (-1.0))
        worst = max(worst, dev)
    deadzone = clamp(worst + margin, min_dz, max_dz)
    return center, round(deadzone, 3)


def jitter_stats(samples):
    """Describe how much a stationary axis wobbles around its median.

    Jitter is high-frequency noise *while stationary*. It is distinct
    from drift offset (where it rests) and from return-point spread /
    hysteresis (where it rests depending on where it came from) —
    all three need measuring separately. On the reference damaged
    controller, jitter was literally zero: 900+ hands-off samples
    reported one identical value.
    """
    vals = [float(v) for v in samples]
    if not vals:
        return {"count": 0, "median": 0.0, "range": 0.0,
                "stdev": 0.0, "p95_deviation": 0.0, "max_deviation": 0.0}
    med = statistics.median(vals)
    deviations = sorted(abs(v - med) for v in vals)
    idx = min(len(deviations) - 1, int(0.95 * len(deviations)))
    return {
        "count": len(vals),
        "median": med,
        "range": max(vals) - min(vals),
        "stdev": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        "p95_deviation": deviations[idx],
        "max_deviation": deviations[-1],
    }


def deadzone_from_jitter(samples, floor=0.04, ceiling=0.25, safety=2.0,
                         margin=0.02):
    """Deadzone sized from measured jitter, not guessed.

    needed = safety * (95th-percentile excursion from the median)
             + margin, clamped to [floor, ceiling]. Zero jitter lands
    on the small floor (there to cover USB/quantisation steps), which
    is the correct answer for a stick whose only fault is offset /
    hysteresis rather than noise.
    """
    stats = jitter_stats(samples)
    needed = safety * stats["p95_deviation"] + margin
    return round(clamp(needed, floor, ceiling), 3)


class AdaptiveAxisCorrection:
    """AxisCorrection with a centre that re-learns when the stick settles.

    For a pot whose return point depends on history (e.g. rests at
    +0.72 after an up-flick, -0.79 after a down-flick), no single fixed
    centre works without an unusable ~0.5 deadzone. Instead, detect
    the *release*: letting go makes the axis snap/move fast toward
    centre (often with a brief bounce/jitter) and then stop dead
    still. When that signature is seen — fast toward-centre movement
    of at least `release_travel`, then stillness (within `still_eps`)
    for `release_debounce_secs` — the settled value becomes the new
    centre and the output snaps to 0. That emulates the spring return
    the hardware no longer provides, and the deadzone around the
    moving centre only needs to cover measured jitter.

    Fallback: if there was no fast snap-back (e.g. values simply stop
    changing), the centre is still re-learned after `settle_secs` of
    stillness. Trade-off: a deliberate slow deflection reached slowly
    and then held perfectly still longer than `settle_secs` will be
    learned as centre; raise `settle_secs` if a game relies on long,
    perfectly-still partial deflections. The fast-release path does
    not have this problem, because a slow approach has no snap-back.

    Other guards:
    * Never learns near full deflection (|raw| >= 0.95), so holding a
      full-throttle / sprint deflection still does not get absorbed.
    * Pushing away from centre again cancels a pending fast-release.
    * 1-LSB wobble inside `still_eps` does not reset the still timer,
      but a genuine release bounce larger than that simply delays
      detection until the bounce decays inside the band.
    """

    def __init__(self, center=0.0, deadzone=0.05, settle_secs=0.8,
                 still_eps=0.01, release_debounce_secs=0.15,
                 release_speed=1.0, release_travel=0.15,
                 range_min=-1.0, range_max=1.0, exponent=1.0):
        self.base = AxisCorrection(
            center=center, deadzone=deadzone,
            range_min=range_min, range_max=range_max, exponent=exponent,
        )
        self.settle_secs = settle_secs
        self.still_eps = still_eps
        self.release_debounce_secs = release_debounce_secs
        self.release_speed = release_speed
        self.release_travel = release_travel
        self._still_ref = None
        self._still_since = None
        self._prev_raw = None
        self._prev_now = None
        self._peak_raw = None
        self._fast_return = False

    @property
    def center(self):
        return self.base.center

    def reset_center(self, center):
        self.base.center = center
        self._still_ref = None
        self._still_since = None
        self._prev_raw = None
        self._prev_now = None
        self._peak_raw = None
        self._fast_return = False

    def correct(self, raw, now=None):
        if now is None:
            now = time.monotonic()
        raw = clamp(float(raw))
        center = self.base.center

        # 1. Release signature: fast movement *toward* centre.
        if self._prev_raw is not None and self._prev_now is not None:
            dt = now - self._prev_now
            if 0 < dt < 1.0:
                vel = (raw - self._prev_raw) / dt
                offset = raw - center
                if offset != 0 and vel != 0:
                    toward_centre = (vel > 0) != (offset > 0)
                    if toward_centre and abs(vel) >= self.release_speed:
                        self._fast_return = True
                    elif (not toward_centre
                            and abs(raw - self._prev_raw) > self.still_eps):
                        self._fast_return = False
        self._prev_raw = raw
        self._prev_now = now

        # Track the peak deflection of the current excursion, so we
        # know how far the axis travelled back toward centre.
        if self._peak_raw is None:
            self._peak_raw = raw
        elif (raw - center) * (self._peak_raw - center) < 0:
            self._peak_raw = raw  # crossed to the other side: new excursion
        elif abs(raw - center) > abs(self._peak_raw - center):
            self._peak_raw = raw
        toward_travel = (abs(self._peak_raw - center)
                         - abs(raw - center))

        # 2. Stillness: settled (within jitter band) for long enough.
        if (self._still_ref is None
                or abs(raw - self._still_ref) > self.still_eps
                or self._still_since is None
                or now < self._still_since):
            self._still_ref = raw
            self._still_since = now
        else:
            fast_release = (self._fast_return
                            and toward_travel >= self.release_travel)
            required = (self.release_debounce_secs if fast_release
                        else self.settle_secs)
            if (now - self._still_since >= required
                    and abs(raw) < 0.95):
                self.base.center = raw
                self._still_ref = raw
                self._peak_raw = raw
                self._fast_return = False
        return self.base.correct(raw)


@dataclass
class CircleFit:
    """Axis-aligned ellipse fitted to a traced circle (raw stick units)."""

    center_x: float = 0.0
    center_y: float = 0.0
    radius_x: float = 1.0
    radius_y: float = 1.0
    count: int = 0

    def to_dict(self):
        return {"center_x": self.center_x, "center_y": self.center_y,
                "radius_x": self.radius_x, "radius_y": self.radius_y,
                "count": self.count}


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def fit_circle(samples):
    """Fit centre/radii from traced (lx, ly) samples.

    Uses robust 0.5%/99.5% extremes per axis: tracing against the gate
    reaches the true extremes, and percentiles reject single-sample
    spikes from a damaged pot without needing a least-squares fit.
    Clockwise and counter-clockwise loops (hysteresis gives two
    slightly offset loops) are averaged by this combined fit.
    """
    pts = [(clamp(float(x)), clamp(float(y))) for x, y in samples]
    if len(pts) < 10:
        return CircleFit(count=len(pts))
    xs = sorted(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    x_lo, x_hi = _percentile(xs, 0.005), _percentile(xs, 0.995)
    y_lo, y_hi = _percentile(ys, 0.005), _percentile(ys, 0.995)
    return CircleFit(
        center_x=max(-0.7, min(0.7, (x_lo + x_hi) / 2.0)),
        center_y=max(-0.7, min(0.7, (y_lo + y_hi) / 2.0)),
        radius_x=max(0.30, min(1.05, (x_hi - x_lo) / 2.0)),
        radius_y=max(0.30, min(1.05, (y_hi - y_lo) / 2.0)),
        count=len(pts),
    )


class CircleCorrector:
    """Radial-mapping left-stick corrector driven by a CircleFit.

    Mapping (while moving): normalise by the fitted ellipse, apply a
    *radial* deadzone, rescale to the unit circle. Angles and circular
    motion are preserved - no axial squaring, no per-axis egg warp.

    Rest handling in 2D - release signature only. Merely stopping
    after moving is NOT a release: holding the stick in one direction
    (run, sprint, aim) also stops. Rest is entered only when all hold:

    * the point moved *inward* (radius shrinking) fast
      (`release_speed`, normalised units/sec) shortly before stopping,
      travelling at least `release_travel` inward from its recent
      peak radius - the snap-back of letting go;
    * then it sat still (within `still_eps`) for
      `release_debounce_secs`;
    * and its radius is at most `rest_max_radius`, so holding near
      the gate never resets.

    Pushing outward to a held deflection has no inward travel, so it
    never resets however long it is held. A slow ease-back-and-hold
    also does not (no fast inward speed) - flick toward centre and
    let go to reset. The only fallback is a very long stillness
    (max(3 s, settle_secs)) at small radius (<= `fallback_max_radius`),
    which cleans up a small stuck offset present at load.

    Mid-circle this never triggers: at any instant at least one axis
    is moving at full rotational speed, and radius stays ~constant.
    Moving away from the rest anchor by more than the radial
    deadzone resumes fit-centre mapping (a jump proportional to the
    anchor's own deflection is possible on regrab - the trade-off
    for emulating the missing spring).
    """

    def __init__(self, center_x=0.0, center_y=0.0, radius_x=1.0,
                 radius_y=1.0, deadzone=0.10, settle_secs=0.8,
                 still_eps=0.01, release_debounce_secs=0.25,
                 release_speed=1.2, release_travel=0.12,
                 rest_max_radius=0.90, fallback_max_radius=0.35):
        self.center_x = center_x
        self.center_y = center_y
        self.radius_x = max(0.05, radius_x)
        self.radius_y = max(0.05, radius_y)
        self.deadzone = deadzone
        self.settle_secs = settle_secs
        self.still_eps = still_eps
        self.release_debounce_secs = release_debounce_secs
        self.release_speed = release_speed
        self.release_travel = release_travel
        self.rest_max_radius = rest_max_radius
        self.fallback_max_radius = fallback_max_radius
        self._prev_radius = None
        self._prev_now = None
        self._still_ref = None
        self._still_since = None
        self._rest = False
        self._anchor = None  # normalised coords of the rest point
        self._peak_radius = 0.0
        self._fast_inward_at = None  # last time inward speed was fast

    def _normalised(self, lx, ly):
        return ((lx - self.center_x) / self.radius_x,
                (ly - self.center_y) / self.radius_y)

    def _radial_map(self, nx, ny):
        r = math.hypot(nx, ny)
        if r <= self.deadzone or r < 1e-9:
            return (0.0, 0.0)
        scaled = min(1.0, (r - self.deadzone) / max(1e-6, 1.0 - self.deadzone))
        f = scaled / r
        return (nx * f, ny * f)

    def correct(self, lx, ly, now=None):
        if now is None:
            now = time.monotonic()
        raw = (clamp(float(lx)), clamp(float(ly)))
        nx, ny = self._normalised(*raw)
        radius = math.hypot(nx, ny)

        # Radial velocity: fast *inward* movement is the snap-back
        # signature of letting go. Outward movement (pushing into a
        # held direction) cancels any pending signature.
        if self._prev_radius is not None and self._prev_now is not None:
            dt = now - self._prev_now
            if 0 < dt < 1.0:
                radial_vel = (radius - self._prev_radius) / dt
                if radial_vel <= -self.release_speed:
                    self._fast_inward_at = now
                elif radial_vel >= 0.5:
                    self._fast_inward_at = None
        self._prev_radius = radius
        self._prev_now = now

        # Peak radius of the current excursion (reset at centre/rest).
        if radius > self._peak_radius:
            self._peak_radius = radius
        if radius < self.deadzone:
            self._peak_radius = radius

        if (self._still_ref is None
                or math.hypot(raw[0] - self._still_ref[0],
                              raw[1] - self._still_ref[1]) > self.still_eps
                or self._still_since is None
                or now < self._still_since):
            self._still_ref = raw
            self._still_since = now
            still_for = 0.0
        else:
            still_for = now - self._still_since

        if self._rest:
            if math.hypot(nx - self._anchor[0],
                          ny - self._anchor[1]) > self.deadzone:
                self._rest = False
                self._peak_radius = radius
                self._fast_inward_at = None
            else:
                return (0.0, 0.0)

        # Release signature: fast inward shortly before stopping,
        # enough inward travel from the peak, settled below the gate.
        fast_recent = (
            self._fast_inward_at is not None
            and self._still_since is not None
            and self._fast_inward_at >= self._still_since - 0.5)
        released = (
            still_for >= self.release_debounce_secs
            and fast_recent
            and (self._peak_radius - radius) >= self.release_travel
            and radius <= self.rest_max_radius)
        # Long-still fallback at small radius only (stuck at load).
        fallback = (
            still_for >= max(3.0, self.settle_secs)
            and radius <= self.fallback_max_radius)
        if released or fallback:
            self._rest = True
            self._anchor = (nx, ny)
            self._peak_radius = radius
            self._fast_inward_at = None
            return (0.0, 0.0)

        return self._radial_map(nx, ny)


def spread_scaled(spread, center):
    """Approx. convert a raw-unit spread to re-centred units.

    Re-centring stretches one side by 1/(1-|center|), so inflate the
    observed spread by roughly that factor. Good enough for a
    *suggested* starting deadzone; the user can fine-tune the slider.
    """
    return spread / max(0.70, 1.0 - abs(center))

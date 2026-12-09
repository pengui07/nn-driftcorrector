"""Config, right-stick deadzone, and ellipse-fit math for Xbox Stick Drift Fix.

Pure Python, no I/O, so it can be unit-tested without a controller.
Left-stick drift correction is handled by `nn_gate.NNGateCorrector`; the
legacy per-axis and analytic circle correctors live in `../archive/`.
"""

from dataclasses import dataclass, field


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


def _sign(v):
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


@dataclass
class AxisCorrection:
    """Simple per-axis deadzone / rescale (used for the healthy right stick)."""

    center: float = 0.0
    deadzone: float = 0.10
    range_min: float = -1.0
    range_max: float = 1.0
    exponent: float = 1.0

    def correct(self, raw: float) -> float:
        raw = clamp(float(raw))
        if raw >= self.center:
            span = max(0.05, self.range_max - self.center)
            v = (raw - self.center) / span
        else:
            span = max(0.05, self.center - self.range_min)
            v = (raw - self.center) / span
        v = clamp(v)

        a = abs(v)
        if a <= self.deadzone or self.deadzone >= 0.999:
            return 0.0
        v = _sign(v) * (a - self.deadzone) / (1.0 - self.deadzone)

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
    """Persisted app configuration (circle fit, NN radial deadzone, right stick).

    Legacy per-axis keys (`left_x`, `left_y`, `adaptive_*`, `mode`) are
    retained for backwards-compatible config loading and round-tripping.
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
    adaptive_enabled: bool = True
    adaptive_settle_secs: float = 0.8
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

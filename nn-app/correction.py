from dataclasses import dataclass, field


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


@dataclass(slots=True)
class AxisCorrection:
    center: float = 0.0
    deadzone: float = 0.10
    range_min: float = -1.0
    range_max: float = 1.0
    exponent: float = 1.0

    def correct(self, raw):
        raw = max(-1.0, min(1.0, float(raw)))
        c = self.center
        span = max(0.05, self.range_max - c) if raw >= c else max(0.05, c - self.range_min)
        v = max(-1.0, min(1.0, (raw - c) / span))
        dz = self.deadzone
        a = abs(v)
        if a <= dz or dz >= 0.999:
            return 0.0
        m = (a - dz) / (1.0 - dz)
        if self.exponent != 1.0:
            m = m ** self.exponent
        return max(-1.0, min(1.0, m if v > 0.0 else -m if v < 0.0 else 0.0))

    def to_dict(self):
        return {"center": self.center, "deadzone": self.deadzone,
                "range_min": self.range_min, "range_max": self.range_max,
                "exponent": self.exponent}

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(center=float(d.get("center", 0.0)),
                   deadzone=float(d.get("deadzone", 0.10)),
                   range_min=float(d.get("range_min", -1.0)),
                   range_max=float(d.get("range_max", 1.0)),
                   exponent=float(d.get("exponent", 1.0)))


@dataclass(slots=True)
class StickConfig:
    left_x: AxisCorrection = field(default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.06))
    left_y: AxisCorrection = field(default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.18))
    right_x: AxisCorrection = field(default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.08))
    right_y: AxisCorrection = field(default_factory=lambda: AxisCorrection(center=0.0, deadzone=0.08))
    adaptive_enabled: bool = True
    adaptive_settle_secs: float = 0.8
    mode: str = "adaptive"
    circle_center_x: float = 0.0
    circle_center_y: float = 0.0
    circle_radius_x: float = 1.0
    circle_radius_y: float = 1.0
    circle_deadzone: float = 0.10
    left_nn_enabled: bool = True
    right_nn_enabled: bool = True
    right_circle_center_x: float = 0.0
    right_circle_center_y: float = 0.0
    right_circle_radius_x: float = 1.0
    right_circle_radius_y: float = 1.0
    right_circle_deadzone: float = 0.08

    def to_dict(self):
        return {"left_x": self.left_x.to_dict(), "left_y": self.left_y.to_dict(),
                "right_x": self.right_x.to_dict(), "right_y": self.right_y.to_dict(),
                "adaptive_enabled": self.adaptive_enabled,
                "adaptive_settle_secs": self.adaptive_settle_secs,
                "mode": self.mode,
                "circle_center_x": self.circle_center_x,
                "circle_center_y": self.circle_center_y,
                "circle_radius_x": self.circle_radius_x,
                "circle_radius_y": self.circle_radius_y,
                "circle_deadzone": self.circle_deadzone,
                "left_nn_enabled": self.left_nn_enabled,
                "right_nn_enabled": self.right_nn_enabled,
                "right_circle_center_x": self.right_circle_center_x,
                "right_circle_center_y": self.right_circle_center_y,
                "right_circle_radius_x": self.right_circle_radius_x,
                "right_circle_radius_y": self.right_circle_radius_y,
                "right_circle_deadzone": self.right_circle_deadzone}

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
            left_nn_enabled=bool(d.get("left_nn_enabled", True)),
            right_nn_enabled=bool(d.get("right_nn_enabled", True)),
            right_circle_center_x=float(d.get("right_circle_center_x", 0.0)),
            right_circle_center_y=float(d.get("right_circle_center_y", 0.0)),
            right_circle_radius_x=float(d.get("right_circle_radius_x", 1.0)),
            right_circle_radius_y=float(d.get("right_circle_radius_y", 1.0)),
            right_circle_deadzone=float(d.get("right_circle_deadzone", 0.08)))


@dataclass(slots=True)
class CircleFit:
    center_x: float = 0.0
    center_y: float = 0.0
    radius_x: float = 1.0
    radius_y: float = 1.0
    count: int = 0

    def to_dict(self):
        return {"center_x": self.center_x, "center_y": self.center_y,
                "radius_x": self.radius_x, "radius_y": self.radius_y,
                "count": self.count}


def fit_circle(samples):
    xs, ys = [], []
    for x, y in samples:
        xs.append(max(-1.0, min(1.0, float(x))))
        ys.append(max(-1.0, min(1.0, float(y))))
    n = len(xs)
    if n < 10:
        return CircleFit(count=n)
    xs.sort()
    ys.sort()
    lo, hi = round(0.005 * (n - 1)), round(0.995 * (n - 1))
    x_lo, x_hi = xs[lo], xs[hi]
    y_lo, y_hi = ys[lo], ys[hi]
    return CircleFit(
        center_x=max(-0.7, min(0.7, (x_lo + x_hi) / 2.0)),
        center_y=max(-0.7, min(0.7, (y_lo + y_hi) / 2.0)),
        radius_x=max(0.30, min(1.05, (x_hi - x_lo) / 2.0)),
        radius_y=max(0.30, min(1.05, (y_hi - y_lo) / 2.0)),
        count=n)

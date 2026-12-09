"""Astra-style test: hand-construct (no gradients) a tiny network that
computes the ellipse radial map, evaluate vs the analytic ground truth.
Weights are set by formula; only forward evaluations are used to check
and adjust the two design scalars (unit bias dz_unit, output scale)."""
import numpy as np

rng = np.random.default_rng(7)
CX, CY, RX, RY, DZ = 0.08, -0.15, 0.9, 0.8, 0.10

def analytic(P):
    r = np.hypot(P[:, 0], P[:, 1])
    scaled = np.clip((r - DZ) / (1 - DZ), 0, 1)
    f = np.where(r > 1e-9, scaled / np.maximum(r, 1e-9), 0.0)
    return P * f[:, None]

def forward(P, K, dz_unit, C):
    th = 2 * np.pi * np.arange(K) / K
    D = np.column_stack([np.cos(th), np.sin(th)])
    A = np.maximum(P @ D.T - dz_unit, 0.0)
    return C * (A @ D)

def scale_for(K, dz_unit):
    # Forward pass at R=1, angle 0: choose C so output magnitude = 1.
    th = 2 * np.pi * np.arange(K) / K
    M1 = np.sum(np.cos(th) * np.maximum(np.cos(th) - dz_unit, 0.0))
    return 1.0 / M1

# Test set: reachable disk in normalised coords (R <= 1.05).
n = 40000
ang = rng.uniform(0, 2 * np.pi, n)
rad = 1.05 * np.sqrt(rng.uniform(0, 1, n))
Pte = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
Yte = analytic(Pte)

for K, dz_unit in [(32, 0.08), (32, 0.09), (64, 0.08)]:
    C = scale_for(K, dz_unit)
    pred = forward(Pte, K, dz_unit, C)
    err = np.abs(pred - Yte)
    rmse = float(np.sqrt(np.mean((pred - Yte) ** 2)))
    p99 = float(np.percentile(err, 99)); mx = float(err.max())
    nparams = 5 * K + 2  # dense 2-K-2 equivalent (+6 ellipse affine, shared)
    # Magnitude curve at angle 0 for shape inspection
    curve = []
    for R in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
        o = forward(np.array([[R, 0.0]]), K, dz_unit, C)[0]
        tgt = min(1.0, max(0.0, (R - DZ) / (1 - DZ)))
        curve.append(f"R{R}:{o[0]:.2f}/{tgt:.2f}")
    print(f"K={K:3d} dz_unit={dz_unit:.2f} params~{nparams+6:4d} "
          f"RMSE={rmse:.4f} p99={p99:.4f} max={mx:.4f} | " + " ".join(curve))

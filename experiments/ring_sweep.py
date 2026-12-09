"""Sweep two-ring bias pairs (scales solved at R=0.5,1.0); no training."""
import numpy as np

rng = np.random.default_rng(999)
CX, CY, RX, RY, DZ = 0.08, -0.15, 0.9, 0.8, 0.10

def analytic_raw(X):
    P = np.column_stack([(X[:, 0] - CX) / RX, (X[:, 1] - CY) / RY])
    r = np.hypot(P[:, 0], P[:, 1])
    scaled = np.clip((r - DZ) / (1 - DZ), 0, 1)
    f = np.where(r > 1e-9, scaled / np.maximum(r, 1e-9), 0.0)
    return P * f[:, None]

ang = rng.uniform(0, 2 * np.pi, 20000)
rad = 1.05 * np.sqrt(rng.uniform(0, 1, 20000))
Pte = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
Yte = Pte * np.clip((rad - DZ) / (1 - DZ), 0, 1)[:, None] / np.maximum(rad, 1e-9)[:, None]
Yte = np.where(rad[:, None] > 1e-9, Yte, 0.0)

K = 32
th = 2 * np.pi * np.arange(K) / K
cos, sin = np.cos(th), np.sin(th)
D = np.column_stack([cos, sin])

def basis(R, b):
    return float(np.sum(cos * np.maximum(R * cos - b, 0.0)))

def target(R):
    return min(1.0, max(0.0, (R - DZ) / (1 - DZ)))

def eval_net(biases, scales):
    out = np.zeros_like(Pte)
    for b, c in zip(biases, scales):
        A = np.maximum(Pte @ D.T - b, 0.0)
        out += c * (A @ D)
    err = np.abs(out - Yte)
    return float(np.sqrt(np.mean((out - Yte) ** 2))), float(np.percentile(err, 99))

# single-ring baseline (bias 0.08, scale from R=1)
c1 = 1.0 / basis(1.0, 0.08)
rmse, p99 = eval_net([0.08], [c1])
print(f"single ring bias0.08            RMSE={rmse:.5f} p99={p99:.5f}")

for b1, b2 in [(0.04, 0.22), (0.06, 0.35), (0.08, 0.45), (0.03, 0.50),
               (0.08, 0.70), (0.05, 0.60), (0.10, 0.40)]:
    A = np.array([[basis(0.5, b1), basis(0.5, b2)],
                  [basis(1.0, b1), basis(1.0, b2)]])
    try:
        c1, c2 = np.linalg.solve(A, np.array([target(0.5), target(1.0)]))
    except np.linalg.LinAlgError:
        continue
    rmse, p99 = eval_net([b1, b2], [c1, c2])
    print(f"two-ring biases ({b1:.2f},{b2:.2f}) scales ({c1:+.3f},{c2:+.3f}) "
          f"RMSE={rmse:.5f} p99={p99:.5f}")

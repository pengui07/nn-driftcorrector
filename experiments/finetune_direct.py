"""Fine-tune the hand-constructed ring network with Adam; measure before/after."""
import numpy as np

rng = np.random.default_rng(123)
CX, CY, RX, RY, DZ = 0.08, -0.15, 0.9, 0.8, 0.10
K, DZ_UNIT = 32, 0.08

def analytic_raw(X):
    P = np.column_stack([(X[:, 0] - CX) / RX, (X[:, 1] - CY) / RY])
    r = np.hypot(P[:, 0], P[:, 1])
    scaled = np.clip((r - DZ) / (1 - DZ), 0, 1)
    f = np.where(r > 1e-9, scaled / np.maximum(r, 1e-9), 0.0)
    return P * f[:, None]

def gen_disk(n):
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = 1.05 * np.sqrt(rng.uniform(0, 1, n))
    P = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    X = np.column_stack([CX + RX * P[:, 0], CY + RY * P[:, 1]])
    return np.clip(X, -1, 1), analytic_raw(np.clip(X, -1, 1))

def gen_square(n):
    X = rng.uniform(-1, 1, (n, 2))
    return X, analytic_raw(X)

# --- direct (hand-written) weights, K=32 ring ---
th = 2 * np.pi * np.arange(K) / K
cos, sin = np.cos(th), np.sin(th)
M1 = np.sum(cos * np.maximum(cos - DZ_UNIT, 0.0))
C = 1.0 / M1
W1 = np.column_stack([cos / RX, sin / RY]).copy()          # (K,2)
b1 = -(CX * cos / RX + CY * sin / RY) - DZ_UNIT
W2 = (C * np.column_stack([cos, sin])).copy()               # (K,2)
b2 = np.zeros(2)
params = [W1, b1, W2, b2]

def forward(X, params):
    W1, b1, W2, b2 = params
    H = np.maximum(X @ W1.T + b1, 0.0)
    return H @ W2 + b2, H

def metrics(X, Y, params, label):
    pred, _ = forward(X, params)
    err = np.abs(pred - Y)
    print(f"{label:28s} RMSE={np.sqrt(np.mean((pred-Y)**2)):.5f} "
          f"p99={np.percentile(err, 99):.5f} max={err.max():.5f}")
    return float(np.sqrt(np.mean((pred - Y) ** 2)))

Xtr, Ytr = gen_disk(30000)
Xte_disk, Yte_disk = gen_disk(20000)
Xte_sq, Yte_sq = gen_square(20000)

print("--- before fine-tuning (hand-written weights) ---")
metrics(Xte_disk, Yte_disk, params, "disk test")
metrics(Xte_sq, Yte_sq, params, "square test (for context)")

# --- Adam fine-tuning (ReLU backprop) ---
m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
N = len(Xtr); lr = 0.002; EPOCHS = 300
for ep in range(1, EPOCHS + 1):
    W1, b1, W2, b2 = params
    pre = Xtr @ W1.T + b1
    H = np.maximum(pre, 0.0)
    Y = H @ W2 + b2
    dY = (Y - Ytr) * (2.0 / N)
    gW2 = H.T @ dY; gb2 = dY.sum(axis=0)
    dH = (dY @ W2.T) * (pre > 0)
    gW1 = dH.T @ Xtr; gb1 = dH.sum(axis=0)
    # gW1 shape check: dH (N,K), Xtr (N,2) -> want (K,2) = dH.T @ Xtr
    grads = [gW1, gb1, gW2, gb2]
    for i in range(4):
        m[i] = 0.9 * m[i] + 0.1 * grads[i]
        v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
        mh = m[i] / (1 - 0.9 ** ep); vh = v[i] / (1 - 0.999 ** ep)
        params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
    if ep % 100 == 0:
        metrics(Xte_disk, Yte_disk, params, f"disk test @ epoch {ep}")

print("--- after fine-tuning ---")
metrics(Xte_disk, Yte_disk, params, "disk test")
metrics(Xte_sq, Yte_sq, params, "square test (for context)")
print(f"params: {sum(p.size for p in params)}")

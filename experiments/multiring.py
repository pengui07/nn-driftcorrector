"""Two-ring direct construction + fine-tune, vs single-ring plateau."""
import numpy as np

rng = np.random.default_rng(123)
CX, CY, RX, RY, DZ = 0.08, -0.15, 0.9, 0.8, 0.10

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

Xtr, Ytr = gen_disk(30000)
Xte, Yte = gen_disk(20000)
_ = gen_square(20000)  # consume rng identically to previous script

K = 32
th = 2 * np.pi * np.arange(K) / K
cos, sin = np.cos(th), np.sin(th)

def ring_basis(R, b):
    return float(np.sum(cos * np.maximum(R * cos - b, 0.0)))

def target(R):
    return min(1.0, max(0.0, (R - DZ) / (1 - DZ)))

# Solve scales for two rings (biases 0.04, 0.22) matching T(0.5), T(1.0)
b_a, b_b = 0.04, 0.22
A = np.array([[ring_basis(0.5, b_a), ring_basis(0.5, b_b)],
              [ring_basis(1.0, b_a), ring_basis(1.0, b_b)]])
c_a, c_b = np.linalg.solve(A, np.array([target(0.5), target(1.0)]))
print(f"two-ring scales: bias {b_a} -> {c_a:+.3f}, bias {b_b} -> {c_b:+.3f}")

def ring_params(bias, scale):
    W1 = np.column_stack([cos / RX, sin / RY])
    b1 = -(CX * cos / RX + CY * sin / RY) - bias
    W2 = scale * np.column_stack([cos, sin])
    return W1, b1, W2

W1a, b1a, W2a = ring_params(b_a, c_a)
W1b, b1b, W2b = ring_params(b_b, c_b)
params = [np.vstack([W1a, W1b]), np.concatenate([b1a, b1b]),
          np.vstack([W2a, W2b]), np.zeros(2)]

def forward(X, params):
    W1, b1, W2, b2 = params
    return np.maximum(X @ W1.T + b1, 0.0) @ W2 + b2

def metrics(X, Y, params, label):
    pred = forward(X, params)
    err = np.abs(pred - Y)
    print(f"{label:30s} RMSE={np.sqrt(np.mean((pred-Y)**2)):.5f} "
          f"p99={np.percentile(err, 99):.5f} max={err.max():.5f}")

print("--- two-ring direct weights (no training) ---")
metrics(Xte, Yte, params, "disk test (init)")

# Fine-tune exactly as the single-ring run (Adam lr0.002, 300 epochs)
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
    grads = [dH.T @ Xtr, dH.sum(axis=0), gW2, gb2]
    for i in range(4):
        m[i] = 0.9 * m[i] + 0.1 * grads[i]
        v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
        mh = m[i] / (1 - 0.9 ** ep); vh = v[i] / (1 - 0.999 ** ep)
        params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
    if ep in (100, 300):
        metrics(Xte, Yte, params, f"disk test @ epoch {ep}")

print(f"params: {sum(p.size for p in params)}")
print("single-ring reference (previous run): init RMSE=0.00699 p99=0.0385 -> "
      "fine-tuned RMSE=0.00637 p99=0.0328 (162 params)")

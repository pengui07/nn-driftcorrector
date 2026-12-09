# Machine learning approach to potentiometer damage correction software

Early attempt at using machine learning to correct potentiometer damage.

The current model, V6 Base, is a 353-parameter Structured Hybrid Temporal Gate — basically a tiny 12 → 16 → 8 → 1 MLP wrapped in strict physical safeguards. It reads 12 real-time kinematic features (position, snap-back, tangential speed, creep, stillness) and outputs a rest probability p_rest that zeroes stick drift only when you've let go, running at ~22 µs/frame in pure Python (zero NumPy/PyTorch).

The hardcoded shell prevented overfitting and shortcut learning on a single-controller dataset, allowing V6 Base to generalize across X/Y/diagonal drift and noisy pots (~4% LORO error vs ~15–16% for the analytic baseline) while supporting ~4 s pure-Python fine-tuning per controller right inside the app. However, these hardcoded cutoffs eventually limit generalization across diverse hardware. More diverse training data will let us remove the hardcoded shell and move to a pure end-to-end recurrent network like a GRU.


## Results

Before touching gradient descent, the project started with non-ML baselines and then moved to **hand-written (LLM) weights (`v1`–`v4`, 59–103 params)** — directly setting every neuron's weights and biases by hand to act as smooth, differentiable gates (snap-back detector, outward-push veto, rim veto, recurrent rest latch, and FIR speed filter). Even with zero training, hand-written weights (`v3`–`v4`) beat both the untuned and LORO-tuned analytic baselines (`10.8%` vs `14.6–16.3%` outside-deadzone error) and cut reset latency from `125 ms` down to `39 ms`.
         
Once a 5-run composite dataset (`comp-5`, 21,440 samples) was recorded, swapping the hand-written entry core for a PyTorch-trained MLP (`v5` → `v6` → `v6 Base`) cut outside-deadzone error another **3–4×** while generalizing symmetrically across Y-drift, X-drift, diagonal drift, and noisy pots.

Evaluated on the **5-run composite dataset** (`13,278` outside-deadzone samples, `+50 ms` physical-stop labels):

| Stage | Model | Params | 5-Fold LORO Out-DZ | Comp-5 Out-DZ | FR / MR | Med Reset* | X-Drift (90°) | Noisy Pot (`σ=0.005`) | Speed (125 Hz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Non-ML** | Analytic (untuned) | 7 | 16.30% | 16.30% | 1,180 / 984 | 125 ms | 16.30% | 32.66% | 1.9 µs |
| **Non-ML** | Analytic (LORO-tuned) | 7 | 15.20% | 14.57% | 878 / 1,057 | 156 ms | 14.57% | 32.66% | 1.7 µs |
| **Hand-written NN** | v1 (feedforward MLP) | 59 | — | 20.97% | 772 / 2,012 | 446 ms | 20.97% | 32.66% | 36.2 µs |
| **Hand-written NN** | v2 (recurrent latch) | 95 | — | 12.09% | 555 / 1,050 | 250 ms | 12.09% | 32.66% | 29.0 µs |
| **Hand-written NN** | v3 (FIR + creep latch) | 95 | — | 10.76% | 745 / 684 | 39 ms | 10.76% | 17.20% | 30.6 µs |
| **Hand-written NN** | v4 (rim creep-down) | 103 | — | 10.79% | 753 / 680 | 39 ms | 10.79% | 17.39% | 31.5 µs |
| **Trained Hybrid** | v5 (7D radial) | 273 | 7.53% | 6.57% | 109 / 763 | 55 ms | 6.57% | 14.70% | 60.2 µs |
| **Trained Hybrid** | v6 (12D Y-only) | 353 | 3.06% | 2.07% | 116 / 159 | 8 ms | 20.56% | 12.17% | 27.2 µs |
| **Trained Hybrid** | **v6 Base (generalized)** | **353** | **4.20%** | **2.96%** | **300 / 93** | **0 ms** | **3.01%** | **5.78%** | **26.9 µs** |

*\* **5-Fold LORO Out-DZ** is strict Leave-One-Run-Out cross-validation (trained on 4 runs, tested on the held-out 5th; **v6 Base** scores `4.20%` Y / `4.20%` X / `4.10%` diagonal / `8.24%` noisy Y). **Med Reset** is median latency to zero out for releases settling outside the deadzone past the physical-stop timestamp. **Speed** is pure Python stdlib inference (no NumPy/PyTorch); `v6` / `v6 Base` run in `O(1)` at ~22–27 µs/frame all the way up to 1000 Hz.*
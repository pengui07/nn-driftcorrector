# NN gate copy (experimental)

A copy of the main app (`../app.py`, unchanged) with one addition:
a third left-stick mode, **Circle + NN gate**, where a tiny temporal
network decides resting-vs-held instead of the analytic
release-signature logic. The analytic radial mapping is unchanged;
the network only gates its output to zero when it believes the stick
was released and has settled.

- Weights: `nn_weights.json` (version 2) — direct-written 7 → 8 → 3 → 1
  Jordan recurrent gate (95 parameters) validated across all three
  captures (`nn_dataset_v1.json`, `nn_dataset_v2.json`,
  `nn_dataset.json`) via `../experiments/nn_gate_eval.py`:
  - `nn_dataset_v1.json` (31 Hz): 8.24% vs analytic 9.05%
  - `nn_dataset_v2.json` (31 Hz): 0.41% (4 false / 0 missed) vs analytic 2.95%
  - `nn_dataset.json` (125 Hz): 0.00% (0 false / 0 missed) vs analytic 0.32%
  - Pooled steady error: 1.50% vs analytic 2.30%
- Recurrent feedback (`prev_p_rest`) lets a 3rd neural latch branch hold
  rest indefinitely (fixing the 3-second unlatch on stuck offsets) while
  a short 1.2 s inward window + outward-rise veto reject partial holds
  and slow eases.
- If `nn_weights.json` is missing/unreadable, this mode falls back
  to the analytic circle corrector automatically.
- Runtime: pure-Python inference (`nn_gate.py`, ~150 arithmetic
  operations per poll, 95 parameters). No GPU, no numpy.
- Own config (`config.json` here, git-ignored) and own
  single-instance lock, so it cannot be confused with the main app.
  The HidHide whitelist already covers the shared Python interpreter.

Run it **instead of** the main app (never both at once — two virtual
pads would fight):

```
cd nn-app
..\.venv\Scripts\python.exe app_nn.py
```

Then select the **Circle + NN gate** radio, Start correction, and
watch `p_rest` in the readout: near 0 while holding/moving, rising
toward 1 about 0.3–0.45 s after you flick and let go, and dropping back
to 0 within ~20 ms when you re-grab.

Tests: `..\.venv\Scripts\python.exe test_nn_gate.py`

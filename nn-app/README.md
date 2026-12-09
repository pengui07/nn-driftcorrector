# NN gate copy (experimental)

A copy of the main app (`../app.py`, unchanged) with one addition:
a third left-stick mode, **Circle + NN gate**, where a tiny temporal
network decides resting-vs-held instead of the analytic
release-signature logic. The analytic radial mapping is unchanged;
the network only gates its output to zero when it believes the stick
was released and has settled.

- Weights: `nn_weights.json` — hand-written (no gradient training),
  designed in `../experiments/nn_direct_write.py` from capture #1 and
  validated frozen on capture #2 (`../experiments/nn_gate_eval.py`):
  pooled steady-segment error 4.7% vs analytic 6.0%, false rests
  halved. Anchored fine-tuning was tested and did not beat the
  frozen weights (`../experiments/anchored_finetune.py`).
- If `nn_weights.json` is missing/unreadable, this mode falls back
  to the analytic circle corrector automatically.
- Runtime: pure-Python inference (`nn_gate.py`, ~100 arithmetic
  operations per poll, weights are 59 numbers). No GPU, no numpy.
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
toward 1 about 0.25–0.5 s after you flick and let go.

Tests: `..\.venv\Scripts\python.exe test_nn_gate.py`

# NN gate copy (experimental)

A copy of the main app (`../app.py`, unchanged) with one addition:
a third left-stick mode, **Circle + NN gate**, where a tiny temporal
network decides resting-vs-held instead of the analytic
release-signature logic. The analytic radial mapping is unchanged;
the network only gates its output to zero when it believes the stick
was released and has settled.

- Weights: `nn_weights.json` (version 3) — direct-written 7 → 8 → 3 → 1
  Jordan recurrent gate (95 parameters) validated across all three
  captures (`nn_dataset_v1.json`, `nn_dataset_v2.json`,
  `nn_dataset.json`) via `../experiments/nn_gate_eval.py`:
  - **Fast reset (~110 ms on hard flicks, ~240 ms on moderate flicks):**
    20 ms position-smoothed 55 ms FIR windowed speed eliminates the old
    ~150 ms IIR decay tail, and a diagonal snap-speed × settle-time
    neuron (`h2`) resets hard snaps rapidly while staying cautious on
    soft pullbacks.
  - **Creeping-drift immunity:** the recurrent rest latch (`h7`) no
    longer unlatches on slow outward pot creep (`out_rise` removed from
    `h7`), and the gentle-settle branch (`g1`) captures slow un-flicked
    creep up to `r ≈ 0.37` after 2.2 s.
  - **Fast wake-up (~10–20 ms)** on outward or tangential re-grab, and
    **0 hold-phase false rests** on the 125 Hz capture (`nn_dataset.json`).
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
toward 1 in ~0.10–0.25 s after you flick and let go, and dropping back
to 0 within ~15 ms when you re-grab.

Tests: `..\.venv\Scripts\python.exe test_nn_gate.py`

# NN gate app

Main Xbox Stick Drift Fix GUI with **Adaptive**, **Circle**, and
**Circle + NN gate** modes. In Circle + NN gate mode, a tiny temporal
network decides resting-vs-held while the analytic radial mapping
handles stick geometry. The pre-NN app is preserved at the
`stable-circle-v1` git tag.

- Weights: `nn_weights.json` (version 6) — **Structured Hybrid 2D/Axis-Aware +
  Boot-Latched** entry MLP (`12 → 16 → 8 → 1`, 353 learned params) +
  direct-written structural guardrails (boot latch for `r < 0.90`, rim
  veto `r < 0.92`, gentle center/creep branch `g1`, and creep-immune
  recurrent latch `g2`), trained on the 5-run composite
  (`nn_dataset_composite.json`) via `../experiments/train_hybrid_v6.py`:
  - **Strict 5-fold Leave-One-Run-Out CV:** **3.81%** total / **3.06%**
    outside-deadzone (`193` FR / `213` MR vs Analytic `16.30%` / `1,180`
    FR / `984` MR), **47 ms** median outside-deadzone reset speed.
  - **Runtime:** pure-Python inference (`nn_gate.py`, ~400 arithmetic
    operations per poll, zero numpy/torch).
- If `nn_weights.json` is missing/unreadable, this mode falls back
  to the analytic circle corrector automatically.
- Local state (`config.json`, `calibration_log.json`, `circle_log.json`,
  all git-ignored) is stored here alongside the app.
  The HidHide whitelist already covers the shared Python interpreter.

Run via `run_nn.bat` (creates `..\.venv` on first run) or directly:

```
cd nn-app
..\.venv\Scripts\python.exe app_nn.py
```

Then select the **Circle + NN gate** radio, Start correction, and
watch `p_rest` in the readout: near 0 while holding/moving, rising
toward 1 in ~0.10–0.25 s after you flick and let go, and dropping back
to 0 within ~15 ms when you re-grab.

Tests: `..\.venv\Scripts\python.exe -m unittest discover -s ..\tests`

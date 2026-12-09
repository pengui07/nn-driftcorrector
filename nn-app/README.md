# NN gate app

Main Xbox Stick Drift Fix GUI using **Circle + NN gate** mode: a tiny
temporal neural network decides resting-vs-held while radial ellipse
mapping handles stick geometry. The legacy per-axis adaptive and
analytic circle correctors are archived under `../archive/` (and
preserved at the `stable-circle-v1` git tag).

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
- If `nn_weights.json` is missing/unreadable, the app falls back to
  plain radial deadzone mapping automatically.
- Local state (`config.json`, `circle_log.json`, both git-ignored) is
  stored here alongside the app.
  The HidHide whitelist already covers the shared Python interpreter.

Run via `run_nn.bat` (creates `..\.venv` on first run) or directly:

```
cd nn-app
..\.venv\Scripts\python.exe app_nn.py
```

Click **Start correction**, and watch `p_rest` in the readout: near 0
while holding/moving, rising toward 1 shortly after you let go, and
dropping back to 0 within ~15 ms when you re-grab.

Tests: `..\.venv\Scripts\python.exe -m unittest discover -s ..\tests`

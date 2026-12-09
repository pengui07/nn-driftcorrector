# Xbox Stick Drift Fix

Software correction for a damaged left-stick potentiometer (`pot`) on an
Xbox controller, where the vertical (Y) axis no longer resets to centre
when released and the game character keeps drifting.

**PC only** (Windows 10/11): the program sits between the physical pad
and the game. It reads the real controller, fixes the values, and feeds
them to a *virtual* Xbox pad, so every PC game sees corrected input. It
cannot run standalone on an Xbox console — Microsoft doesn't allow
middleware there; on a console you'd need a hardware adapter
(Titan Two / Cronus class) doing the same trick in hardware.

## Why the stick drifts

Each stick axis is a rotary potentiometer. A worn pot's wiper makes poor
contact, so when you let go of the stick the Y reading settles at, say,
`+0.18` instead of `0.00`. The game sees "stick pushed up 18%" forever
→ drift. Two things are wrong, and they need two different fixes:

1. **Fixed offset** — it *reliably* comes back to +0.18. Fixed by
   re-centring on the measured rest point.
2. **Inconsistent return (hysteresis)** — it comes back to +0.18
   sometimes, +0.26 after a hard flick down, +0.11 after a gentle one.
   Fixed by a deadzone wide enough to cover that spread.

A normal circular ("radial") deadzone slider fixes neither properly: it
still assumes centre is 0, and it couples X into Y, eating diagonals.
That's why this program corrects **per axis**.

## How the correction works

Per axis, in `nn-app/correction.py`:

1. **Re-centre** on the measured rest value `center`
   (`v = raw - center`, rescaled by the travel left on that side so
   full deflection still reaches ±1.0).
2. **Axial deadzone with rescaling** — anything within `deadzone` of
   the new centre becomes exactly `0`; the rest is stretched back to
   full range, so you don't lose top speed / aim sensitivity.
3. Optional **response curve** exponent (1.0 = linear).

Worked example — pot rests at +0.20, deadzone 0.15:

| raw Y   | meaning          | output |
|--------:|------------------|-------:|
| +0.20   | hands off (rest) |  0.000 |
| +0.35   | pushed up a bit  | +0.044 |
| +1.00   | full up          | +1.000 |
| 0.00    | pushed down a bit| −0.020 |
| −1.00   | full down        | −1.000 |

### Adaptive centre mode (default ON) — jitter instead of a huge deadzone

The fixed-centre scheme above breaks when the return point depends on
history. Measured on the reference controller: LY returned to **+0.725**
after a full-up release and **−0.793** after full-down (it basically
stays where pushed), while stationary **jitter was 0.0000** (900+
hands-off samples, one identical reported value; LX range 0.0012).
Covering that return spread with one fixed deadzone needs ~0.50 —
half the stick travel, unusable.

So with adaptive centre ON (left stick):

- The deadzone is sized from **measured jitter** while stationary
  (`deadzone_from_jitter`: ~2× the 95th-percentile excursion + margin,
  floor 0.04) — tiny when the pot is electrically stable, however far
  from centre it sits.
- The centre is **re-learned on release**: letting go produces a fast
  snap-back movement toward centre (often a brief bounce), then dead
  stillness. That signature — fast toward-centre travel of ≥0.15,
  then stillness within the jitter band for 0.15 s — snaps the centre
  to the settled value and the output to 0, emulating the missing
  spring return. A slow deliberate deflection has no snap-back, so it
  is *not* quickly absorbed.
- Fallback: with no snap-back signature, stillness for
  `adaptive_settle_secs` (slider, default 0.8 s) also re-centres.
  Trade-off: a perfectly-still partial deflection held longer than
  that *will* be learned as centre — raise the settle time if a game
  needs long still partial holds. Full deflection (|raw| ≥ 0.95) is
  never learned, so sprint/throttle holds are safe.

Turn adaptive OFF for the plain fixed-centre + return-spread deadzone.

### Circle mode (smooth circular motion)

Per-axis correction warps circles: the axial deadzone squares small
circles and independent per-axis centres (e.g. Y learned at +0.72)
squash radii asymmetrically into an egg. **Circle mode** instead:

1. **Calibrate circle:** rotate the left stick in smooth full circles
   against the edge for 12 s (clockwise ×2, counter-clockwise ×2).
   The raw trace is fitted with an ellipse (robust percentile extremes
   per axis → centre + radius_x/radius_y; saved to `circle_log.json`).
2. **Radial mapping:** raw point → ellipse-normalised → radial
   deadzone → rescale to the unit circle. Angles and radii survive.
3. **Rest snap in 2D, release-signature only:** output snaps to
   exactly 0 only when the stick *snaps back toward centre* fast
   (inward radial speed ≥ ~1.2/s, travelling ≥0.12 inward from its
   peak) and then settles still for 0.25 s below 90% deflection.
   Merely stopping is not a release: pushing outward into a held
   direction (run/sprint/aim, including at the gate) and holding it
   for seconds never resets — an earlier motion+stillness trigger
   false-reset on exactly that and was removed. Slow ease-back-and-hold
   likewise does not reset (no snap); flick toward centre and let go
   to reset. The sole fallback is ≥3 s of perfect stillness at small
   radius, for a small stuck offset present at load. Moving away
   from the rest anchor resumes fit-centre mapping (regrabbing from
   a deflected rest point can therefore jump — the trade-off for
   emulating the missing spring).

Select it with the mode radios; the circle deadzone has its own
slider. Right stick is unaffected.

Only the damaged left-Y axis gets a big centre offset / deadzone.
Left-X and the right stick get small standard deadzones only.
Triggers and all buttons are forwarded unchanged.
(The Guide button can't be sent to a virtual pad via ViGEm, so it
isn't forwarded — use the physical pad / keyboard for that.)

## Architecture

```
physical Xbox pad ──XInput──▶ nn-app/app_nn.py (GUI, ~60 Hz poll)
                                   │  nn-app/nn_gate.py + nn-app/nn_weights.json
                                   │  (ellipse fit + Structured Hybrid v6 NN gate)
                                   ▼
                     nn-app/virtual_pad.py ──ViGEmBus──▶ virtual Xbox 360 pad
                                   ▲                        │
                                   └──── every PC game ─────┘
```

| File | Purpose |
|---|---|
| `nn-app/app_nn.py` | Tkinter GUI: live stick plot, radial deadzone slider, circle calibration, in-app NN fine-tuning, virtual pad |
| `nn-app/nn_gate.py` | Pure-Python v6 NN rest-gate inference (~38 µs/frame, zero numpy/torch) |
| `nn-app/nn_finetune.py` | Pure-Python in-app fine-tuner (42 s guided capture + L2-anchored Adam + safety checks) |
| `nn-app/correction.py` | Config, right-stick deadzone, and ellipse-fit (`fit_circle`) math |
| `nn-app/xinput_reader.py` | Physical pad reading via Windows XInput (stdlib `ctypes`, no deps) |
| `nn-app/virtual_pad.py` | Virtual pad via `vgamepad` + ViGEmBus, friendly errors if missing |
| `nn-weights/tools/nn_capture_app.py` | 19-phase v3 dataset capture GUI (5-run composite) |
| `nn-app/config.json` | Created on first calibrate/save; your tuned settings live here |

## Setup (one time)

1. **ViGEmBus driver** (free): install
   `ViGEmBus_1.22.0_x64_x86_arm64.exe` from
   <https://github.com/nefarius/ViGEm/ViGEmBus/releases>
   (run as Administrator). This is the same driver DS4Windows uses.
2. **Python 3.12** (the `vgamepad` wheel isn't available for newer
   Pythons): `py -3.12 -m venv .venv`
3. `.\.venv\Scripts\python.exe -m pip install -r nn-app\requirements.txt`

…or just double-click **`nn-app/run_nn.bat`**, which does steps 2–3 on first run.

## Usage

1. Connect the controller (USB or Xbox wireless receiver), run the app.
   You should see it detected, with the red "raw" dot sitting **off**
   centre while your hands are off — that's your drift, made visible.
2. **Calibrate (4-direction wizard, ~20 s):** click Calibrate, then
   follow each prompt — push the left stick *fully* up / down / left /
   right, let it snap back, hands off while that return point is
   sampled. A worn pot often returns to a different point after up vs
   down (hysteresis — on the reference controller LY was measured
   resting at a steady **+0.633** hands-off after exercise), so one
   snapshot isn't enough. The wizard sets each centre between its two
   return points and sizes the deadzone to cover their spread.
   Raw return points are saved to `calibration_log.json`.
   With **Adaptive centre ON** (default), the wizard instead sizes the
   deadzone from measured stationary jitter per step (logged as
   `jitter_range` / `jitter_deadzone`) and uses the midpoint only as
   the starting centre — actual re-centring then happens on each
   release. Re-run the wizard after toggling adaptive mode.
3. Fine-tune with the sliders while watching the plot: hands off, the
   green "fixed" dot should sit dead centre at 0.000.
   - Still creeping in a direction? Raise that axis's deadzone a notch.
   - Movement feels "sticky" near centre? Lower it.
4. Click **Start correction**, leave the window open (minimise is fine),
   and play. Settings auto-save to `config.json`.

Quick check without the GUI: `.\.venv\Scripts\python.exe tools\diagnose.py`

### If a game still drifts (reading the physical pad)

Games usually enumerate pads at launch and read only the first one
(player 1). If the physical pad connected first, it owns slot 0 and
the virtual pad is slot 1 — the game never looks at slot 1. Fix by
making the virtual pad first:

1. Quit the game. In the app: **Stop correction**, unplug the
   controller (USB cable or wireless receiver).
2. Click **Start correction** — the virtual pad now takes the first
   free XInput slot. The app explicitly ignores its own virtual slot
   and locks onto the physical pad when it appears, so replugging is
   safe (watch the "physical pad / virtual pad" indices in the GUI).
3. Plug the controller back in, wait for the plot to show raw input,
   **then relaunch the game**.

Steam users: also set the game to *Disable Steam Input* (Steam
library → game → Properties → Controller), or Steam binds the
physical pad itself. As a last resort, ViGEm's **HidHide** can cloak
the physical controller — note its GUI cannot reliably cloak
Xbox/XInput devices; the HidHide CLI is needed for those (see
docs.nefarius.at/projects/HidHide/CLI-Usage).

## Limits of a software fix

- It hides the *symptom*. A badly damaged pot can also jump/spike
  mid-travel or drop out entirely; no deadzone fixes a signal that
  isn't there. If the raw dot in the app jumps around while you move
  slowly (visible even within the travel), the pot needs replacing —
  it's a ~€10 part and a 15-minute solder job on most board revisions.
- Because the Y deadzone might end up wide (0.20–0.35 is common for a
  bad pot), fine aiming near centre on that axis gets coarser. That's
  inherent: the information in that wobble band is already lost.
- PC only, as above.

## Verified on this machine

- Python 3.12 venv + `vgamepad` installed; ViGEmBus 1.22.0 installed.
- 16/16 unit tests pass (`test_correction.py`).
- Live reads of the connected Series controller (hands off):
  initially LX −0.051 / LY +0.009 (settled, untouched); after the stick
  was exercised, LY rested rock-steady at **+0.633** (291 identical
  samples) — severe *hysteresis*, the offset appearing/changing after
  movement. This is why calibration is a 4-direction return-point
  wizard rather than one snapshot, and why the Y centre slider range
  is ±0.80 (an earlier ±0.40 range could not re-centre this pot).
- The 4-direction wizard on that controller measured LY returns of
  **+0.725 (after up) / −0.793 (after down)** with stationary jitter
  **range 0.0000** — hence adaptive centre mode: a fixed deadzone
  would need 0.50, a jitter-sized one needs 0.04. 33+ unit tests pass,
  including snap-back release detection and slow-hold non-absorption.
- Circle mode (47 unit tests total): ellipse fit recovers synthetic
  centres/radii, radial mapping keeps a traced circle on the unit
  circle throughout rotation without rest-triggering, snap-back
  release snaps output to zero in 2D, and outward/gate/slow holds
  verified not to false-reset.
- Virtual pad created via ViGEmBus appears as a second XInput device
  and accepts corrected frames end-to-end.
- Nothing-plugged-in regression (fixed): vgamepad's `get_index()` is a
  ViGEm target index, **not** the XInput slot (measured: returns 1
  while the pad sits at slot 0), which once let the app lock onto its
  own virtual pad and sustain a fake ±1 corner input with no
  controller connected. The virtual slot is now detected by
  before/after enumeration, slot renumbering is handled, a neutral
  frame is forced at creation (via a sub-poll blip, since identical
  repeat reports are swallowed by the driver) and while disconnected,
  and a single-instance guard prevents two GUIs fighting over pads.
  Verified with nothing plugged in: virtual detected at slot 0,
  axes exactly 0.0, physical search returns none.

## Project layout

```
xbox-stick-fix/
├── .gitignore
├── README.md
├── nn-app/
│   ├── app_nn.py              Main GUI (Circle + NN gate + Fine-tune button)
│   ├── nn_gate.py             Pure-Python runtime inference (v6, ~38 us/frame)
│   ├── nn_finetune.py         Pure-Python guided capture + in-app fine-tuning
│   ├── nn_weights_base.json   Generalized base v6 weights (Y/X/diagonal + noisy pots)
│   ├── nn_weights.json        Active NN gate weights (base or user fine-tuned)
│   ├── correction.py          Config, right-stick deadzone, and ellipse-fit math
│   ├── xinput_reader.py       Raw XInput reader (ctypes, no deadzone)
│   ├── virtual_pad.py         ViGEmBus virtual Xbox 360 pad wrapper
│   └── run.bat                One-click launcher (creates .venv on first run)
├── nn-weights/
│   ├── nn_weights_V1..V6.json Archived weight snapshots (V1–V6)
│   ├── compat-gate/           Standalone compatibility gate reference
│   └── tools/
│       └── nn_capture_app.py  19-phase v3 dataset capture GUI (5-run composite)
├── docs/
│   ├── index.html             GitHub Pages comp-5 browser dataset collector (Web Gamepad API)
│   └── data-sets/             Local capture datasets (git-ignored)
├── .github/ISSUE_TEMPLATE/
│   └── dataset_submission.yml GitHub Issue form for comp-5 dataset submissions
└── archive/                   Local archived experiments, tests, and CLI tools (git-ignored)
```

## Contributing Stick Data (Comp-5)

To help generalize the base NN model across more controllers, drift types, and healthy sticks:

1. Open **<https://pengui07.github.io/nn-driftcorrector/>** in Chrome or Edge (zero install, uses the Web Gamepad API).
2. Connect your controller, pick Left or Right stick + stick condition, and record a **5-run composite (`comp-5`)**.
3. Click **Download Comp-5 JSON**, then click **Open GitHub Issue** and drag & drop the downloaded `.json` file into the issue form.

*(Enable GitHub Pages once in repo **Settings → Pages → Deploy from branch `main` / `/docs`**.)*

## Development / regression safety

This folder is a git repository. Before changing correction behaviour:

1. Run the unit tests:
   - `.\.venv\Scripts\python.exe -m unittest discover -s tests` (all 63 tests)
   - or individually: `tests\test_correction.py` (47 tests) and `tests\test_nn_gate.py` (16 tests)
2. Commit in small steps with a message saying what behaviour changed
   and which test covers it. `config.json`, calibration logs, and
   `docs/data-sets/nn_dataset*.json` are git-ignored local state.
3. To return to a known-good state: `git log` to find the commit, then
   `git checkout <commit> -- <files>` (restore individual files) or
   `git revert <commit>` (undo a commit safely). The tag
   `stable-circle-v1` marks the first fully working baseline
   (circle mode + release-signature gate + HidHide setup). Historical
   NN weight sets are also archived in `nn-weights/nn_weights_V1..V6.json`.

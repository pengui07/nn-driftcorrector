"""Quick hands-off diagnostic: py -3.12 diagnose.py

Samples the left stick for 3 seconds and prints where it actually rests,
plus the centre/deadzone the GUI calibration would suggest. Keep your
hands off the stick while it runs (push it around and release first
for a realistic worst case).
"""

import statistics
import time

from correction import deadzone_from_jitter, jitter_stats, suggest_from_samples
from xinput_reader import XboxReader


def main():
    reader = XboxReader()
    idx, state = reader.find_first()
    if state is None:
        print("No Xbox controller found via XInput. Connect it and retry.")
        return
    print(f"Controller found at XInput index {idx}. "
          "Hands OFF the left stick for 3 seconds...\n")
    xs, ys = [], []
    start = time.monotonic()
    while time.monotonic() - start < 3.0:
        _, s = reader.find_first()
        if s:
            xs.append(s["lx"])
            ys.append(s["ly"])
        time.sleep(0.01)

    for name, vals in (("LX", xs), ("LY", ys)):
        if not vals:
            continue
        centre, dz = suggest_from_samples(vals)
        stats = jitter_stats(vals)
        print(f"{name}: median {statistics.median(vals):+.3f}   "
              f"min {min(vals):+.3f}   max {max(vals):+.3f}   "
              f"mean {statistics.fmean(vals):+.3f}   samples {len(vals)}")
        print(f"     jitter while stationary: range {stats['range']:.4f}, "
              f"stdev {stats['stdev']:.5f} "
              f"-> jitter-based deadzone {deadzone_from_jitter(vals):.2f}")
        print(f"     -> suggested centre {centre:+.3f}, deadzone {dz:.2f}")
    print("\n healthy stick: median ~0.000, tight min/max.")
    print(" damaged pot:   median well off 0 and/or wide min/max spread.")


if __name__ == "__main__":
    main()

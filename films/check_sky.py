"""Checks the Rust core's view from the ship against SciPy.

    python films/check_sky.py        (needs numpy, scipy, and the sky_table example built)

Here a photon is followed in the frame of the stars, with the bubble moving through it
and the momentum p as it stands. The core works in the bubble's frame, with a direction
and a log energy. Only Alcubierre's equations are shared.
"""
import subprocess
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

TABLE = Path(__file__).parents[1] / "target/release/examples/sky_table"
R = 1.0


def light(v, D):
    s = 2 / D
    norm = 2 * np.tanh(s * R)

    def f(r):
        return (np.tanh(s * (r + R)) - np.tanh(s * (r - R))) / norm

    def slope(r):
        return s * (np.cosh(np.clip(s * (r + R), -300, 300)) ** -2 - np.cosh(np.clip(s * (r - R), -300, 300)) ** -2) / norm

    def rate(t, u):
        x, y, px, py = u                         # H = |p| + v f(r) px, with r from the ship at x = v t
        r, p = np.hypot(x - v * t, y), np.hypot(px, py)
        pull = -v * px * slope(r) / max(r, 1e-12)
        return [px / p + v * f(r), py / p, pull * (x - v * t), pull * y]
    return rate


worst_turn = worst_shift = 0
for v, D in ((0.5, 0.2), (0.99, 0.2), (2, 0.2), (2, 0.4), (5, 0.1)):
    rows = np.array([line.split() for line in subprocess.run([TABLE, str(v), str(100 * D), "19"], capture_output=True, text=True, check=True).stdout.splitlines()], float)
    rate, reach = light(v, D), R + 12 * D
    for seen, came, shift in rows[1:-1]:
        if not shift > 0.02:
            continue
        # it reaches the ship at t = 0: solve back to where it was before the bubble came
        back = solve_ivp(rate, (0, -40), [0, 0, -np.cos(seen), -np.sin(seen)], "DOP853", rtol=1e-11, atol=1e-13)
        x, y, px, py = back.y[:, -1]
        assert np.hypot(x - v * back.t[-1], y) > reach
        worst_turn = max(worst_turn, abs(np.arctan2(-py, -px) - came))
        worst_shift = max(worst_shift, abs(1 / np.hypot(px, py) - shift))
        assert abs(shift - (1 + v * np.cos(came))) < 1e-8
    dark = rows[np.isnan(rows[:, 1]), 0]
    print(f"{v} c, wall {D} R: from at most {np.degrees(np.nanmax(rows[:, 1])):.3f} degrees", f"(limit {np.degrees(np.arccos(max(-1, -1 / v))):.3f})")
print(f"star directions off by at most {worst_turn:.1e} radians, shifts by {worst_shift:.1e}")
assert worst_turn < 1e-6 and worst_shift < 1e-6
print("all ok")

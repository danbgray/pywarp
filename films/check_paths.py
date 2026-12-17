"""Checks films/build against Alcubierre's formulas, written out here and solved by SciPy.

    python films/check_paths.py        (needs numpy and scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp

BUILD = Path(__file__).parent / "build"
facts = json.loads((BUILD / "facts.json").read_text())
v, R, D = facts["speed"], 1.0, facts["thickness_m"] / facts["radius_m"]
s = 2 / D


def f(r):
    return (np.tanh(s * (r + R)) - np.tanh(s * (r - R))) / (2 * np.tanh(s * R))


def f1(r):
    return s * (np.cosh(s * (r + R)) ** -2 - np.cosh(s * (r - R)) ** -2) / (2 * np.tanh(s * R))


def load(name, *shape):
    return np.fromfile(BUILD / name, "<f4").reshape(shape)


def worst(name, got, want, limit):
    off = float(np.max(np.abs(got - want)))
    print(f"{name}: off by at most {off:.1e}")
    assert off <= limit, name


times = np.linspace(0, facts["end"], facts["frames"])
x0 = np.linspace(*facts["lines"][:2], facts["lines"][2])
y0 = np.linspace(*facts["rows"][:2], facts["rows"][2])
markers = load("markers.f32", len(x0), len(y0), len(times))


def solve(x, y, own):
    def speed(t, x):
        return v * f(np.hypot(x - v * t, y)) + own
    return solve_ivp(speed, (0, times[-1]), np.atleast_1d(x), "DOP853", times, rtol=1e-10, atol=1e-12, max_step=0.02).y


lines = np.arange(0, len(x0), 4)
for row in range(0, len(y0), 8):
    worst(f"markers {y0[row]:.1f} R from the axis", markers[lines, row], solve(x0[lines], y0[row], 0), 2e-5)
worst("the flash", load("flash.f32", len(times)), solve(0.0, 0.0, 1)[0], 2e-5)
worst("the ship, against speed x time", load("ship.f32", len(times)), v * times, 2e-5)

half, n = facts["field"]
side = np.linspace(-half, half, n)
x, y = np.meshgrid(side, side)
r = np.hypot(x, y) + 1e-12
stretching, energy = v * x / r * f1(r), -((v * f1(r) * y / r) ** 2) / (32 * np.pi)
radius = facts["radius_m"]
worst("stretching, against its peak", load("stretching.f32", n, n) * radius / np.abs(stretching).max(), stretching / np.abs(stretching).max(), 1e-6)
worst("energy, against its peak", load("energy.f32", n, n) * radius**2 / np.abs(energy).max(), energy / np.abs(energy).max(), 1e-6)

total = -v**2 / 12 * quad(lambda r: (f1(r) * r) ** 2, 0, 5, points=[R], epsabs=1e-13)[0] * radius / 1476.625
print(f"total: {facts['solar_masses']:.6f} solar masses, here {total:.6f}")
assert abs(total / facts["solar_masses"] - 1) < 1e-5 and facts["positive_solar_masses"] == 0
print("all ok")

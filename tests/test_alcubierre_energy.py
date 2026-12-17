"""The solver against published results for the Alcubierre drive.

The resting observer's energy density is T^tt, because the lapse is 1.
Equation numbers are from gr-qc/0009013 unless another paper is named.
"""

import types

import numpy as np
import pytest

from warp.core import alcubierre_comoving_metric, alcubierre_metric, energy_tensor, minkowski_metric
from warp.metrics.utils import threePlusOneBuilder

V, R, SIGMA = 0.5, 2.0, 2.0


def wall_slope(r):
    """df/dr, differentiated by hand from equation 6."""
    sech2 = lambda u: 1 / np.cosh(u) ** 2
    return SIGMA * (sech2(SIGMA * (r + R)) - sech2(SIGMA * (r - R))) / (2 * np.tanh(SIGMA * R))


def equation_19(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    ratio = np.divide(y**2 + z**2, r**2, out=np.zeros_like(r), where=r > 0)
    return -(V**2) * ratio * wall_slope(r) ** 2 / (32 * np.pi)


def bubble(h, depth=4.0):
    """The bubble's own frame: all of x, and y and z from the axis outwards."""
    nx, ny, nz = int(round(8 / h)) + 1, int(round(4 / h)) + 1, int(round(depth / h)) + 1
    metric = alcubierre_comoving_metric((1, nx, ny, nz), (0, 4, 0, 0), V, R, SIGMA, (1, h, h, h))
    axes = np.arange(nx) * h - 4, np.arange(ny) * h, np.arange(nz) * h
    return metric, np.meshgrid(*axes, indexing="ij")


def worst_error(h, order, margin=0.375):
    """Largest error as a share of the peak, away from the box's edges.

    The box cuts through the wall, so its edges use one-sided differences.
    """
    metric, points = bubble(h, depth=2.0)
    exact = equation_19(*points)
    found = energy_tensor(metric, diff_order=order)["tensor"][0, 0, 0]
    crop = int(round(margin / h))
    inside = (slice(crop, -crop),) * 3
    return np.abs(found - exact)[inside].max() / np.abs(exact).max()


@pytest.mark.parametrize("order, rate, limit", [("second", 3.5, 0.02), ("fourth", 12, 0.001)])
def test_energy_density_matches_equation_19(order, rate, limit):
    """Halving the spacing cuts the error by nearly 4x and 16x."""
    coarse, fine = worst_error(0.125, order), worst_error(0.0625, order)
    assert fine < limit
    assert coarse / fine > rate


def test_static_frame_gives_the_same_energy():
    h = 0.25
    metric = alcubierre_metric((7, 27, 13, 9), (3 * h, 13 * h, 0, 0), V, R, SIGMA, (h,) * 4)
    axes = (np.arange(27) - 13) * h, np.arange(13) * h, np.arange(9) * h
    exact = equation_19(*np.meshgrid(*axes, indexing="ij"))
    found = energy_tensor(metric)["tensor"][0, 0, 3]
    inside = (slice(3, -3),) * 3
    assert np.abs(found - exact)[inside].max() < 0.05 * np.abs(exact).max()


# Every component in the bubble's frame at (0.75, 1.5, 1), from exact derivatives in SymPy.
REFERENCE = np.array([
    [-0.0020849191683969485, 0.00945100821515132, 0.00038942040072011575, 0.0002596136004800772],
    [0.00945100821515132, -0.010423150564522856, 0.0027106618770847786, 0.001807107918056519],
    [0.00038942040072011575, 0.0027106618770847786, -0.002838749222766628, 0.0019245407708279524],
    [0.0002596136004800772, 0.001807107918056519, 0.0019245407708279524, -0.004442533198456588],
])
SPACINGS = (1 / 16, 1 / 32, 1 / 40, 1 / 25)


def test_every_component_in_the_bubbles_frame():
    _ht, hx, hy, hz = SPACINGS
    centre = (0, 4 * hx - 0.75, 4 * hy - 1.5, 4 * hz - 1)  # the middle point is (0.75, 1.5, 1)
    metric = alcubierre_comoving_metric((1, 9, 9, 9), centre, V, R, SIGMA, SPACINGS)
    found = energy_tensor(metric)["tensor"][:, :, 0, 4, 4, 4]
    assert np.allclose(found, REFERENCE, rtol=0, atol=1e-6)


def test_every_component_while_the_bubble_moves():
    """The same point seen from outside, with x = x' + v t, away from t = 0."""
    ht, hx, hy, hz = SPACINGS
    time = 0.5
    centre = (4 * ht - time, 4 * hx - 0.75 - V * time, 4 * hy - 1.5, 4 * hz - 1)
    metric = alcubierre_metric((9, 9, 9, 9), centre, V, R, SIGMA, SPACINGS)
    found = energy_tensor(metric)["tensor"][:, :, 4, 4, 4, 4]
    change = np.eye(4)
    change[1, 0] = V
    assert np.allclose(found, change @ REFERENCE @ change.T, rtol=0, atol=1e-6)


def test_a_moving_bubble_needs_more_than_one_time():
    metric = alcubierre_metric((1, 9, 9, 9), (0, 1, 1, 1), V, R, SIGMA, (1, 0.25, 0.25, 0.25))
    with pytest.raises(ValueError, match="alcubierre_comoving_metric"):
        energy_tensor(metric)
    still = alcubierre_metric((1, 9, 9, 9), (0, 1, 1, 1), 0, R, SIGMA, (1, 0.25, 0.25, 0.25))
    assert np.allclose(energy_tensor(still)["tensor"], 0, atol=1e-14)


def test_space_around_a_black_hole_is_empty():
    """Schwarzschild in isotropic coordinates, mass 1, well outside the horizon.

    Space is curved and clocks run at different rates here, so this reaches the
    parts of the solver that the Alcubierre drive leaves at zero.
    """
    def largest(h):
        n = int(round(2 / h)) + 1
        x, y, z = np.meshgrid(*[start + np.arange(n) * h for start in (3, 1, 2)], indexing="ij")
        u = 1 / (2 * np.sqrt(x**2 + y**2 + z**2))[np.newaxis]
        zero = np.zeros_like(u)
        g = threePlusOneBuilder((1 - u) / (1 + u), [zero] * 3, [(1 + u) ** 4] * 3 + [zero] * 3)
        metric = {**minkowski_metric(u.shape, (1, h, h, h)), "tensor": g}
        return np.abs(energy_tensor(metric)["tensor"]).max()

    coarse, fine = largest(0.25), largest(0.125)
    assert fine < 1e-6
    assert coarse / fine > 10


def test_expanding_universe_of_dust():
    """Space grows as t^(2/3): density 1 / (6 pi t^2) and no pressure (Einstein-de Sitter)."""
    ht, size = 0.05, (9, 6, 6, 6)
    t = 1 + np.arange(size[0]) * ht
    metric = minkowski_metric(size, (ht, 0.2, 0.3, 0.4))
    for i in (1, 2, 3):
        metric["tensor"][i, i] = (t ** (4 / 3))[:, None, None, None]
    found = energy_tensor(metric)["tensor"][:, :, 4, 3, 3, 3]
    expected = np.zeros((4, 4))
    expected[0, 0] = 1 / (6 * np.pi * t[4] ** 2)
    assert np.allclose(found, expected, rtol=0, atol=1e-4 * expected[0, 0])


def test_total_energy_matches_pfenning_and_ford():
    """Equation 26 of gr-qc/9702026, for this wall."""
    h = 0.25
    metric, _points = bubble(h)
    density = energy_tensor(metric)["tensor"][0, 0, 0]
    half = lambda n: np.where(np.arange(n) == 0, 1.0, 2.0)  # y and z cover one side
    total = np.einsum("xyz,y,z->", density, half(density.shape[1]), half(density.shape[2])) * h**3
    r = np.linspace(0, 12, 200001)
    expected = -(V**2) / 12 * np.sum(r**2 * wall_slope(r) ** 2) * r[1]
    assert total == pytest.approx(expected, rel=0.02)


def test_si_units():
    metric, _points = bubble(0.25, depth=1.5)
    plain = energy_tensor(metric)
    si = energy_tensor(metric, units="si")
    assert plain["units"] == "geometric" and si["units"] == "si"
    assert np.allclose(si["tensor"], plain["tensor"] * 1.2103e44, rtol=1e-4)
    with pytest.raises(ValueError, match="units"):
        energy_tensor(metric, units="furlongs")


@pytest.mark.parametrize("points", [(1, 1, 9, 9), (1, 9, 9, 1)])
def test_flat_slice_is_refused(points):
    with pytest.raises(ValueError, match="flat slice"):
        energy_tensor(minkowski_metric(points))


def test_grid_too_small_is_refused():
    with pytest.raises(ValueError, match="at least 6 grid points along t"):
        energy_tensor(minkowski_metric((3, 9, 9, 9)))


def test_singular_metric_is_refused():
    metric = minkowski_metric((1, 6, 6, 6))
    metric["tensor"][3, 3, 0, 2, 2, 2] = 0
    with pytest.raises(ValueError, match="singular"):
        energy_tensor(metric)


def test_metric_singular_up_to_rounding_is_refused():
    metric = minkowski_metric((1, 6, 6, 6))
    metric["tensor"][0, 0] = np.nextafter(0.09, 1)
    metric["tensor"][0, 1] = metric["tensor"][1, 0] = 0.3
    with pytest.raises(ValueError, match="singular"):
        energy_tensor(metric)


def test_half_filled_metric_is_refused():
    metric = minkowski_metric((1, 6, 6, 6))
    metric["tensor"][0, 1] = 0.3
    with pytest.raises(ValueError, match="symmetric"):
        energy_tensor(metric)


def test_input_is_not_changed():
    metric = minkowski_metric((1, 6, 6, 6))
    metric["tensor"] = metric["tensor"].astype(int)
    before = metric["tensor"].copy()
    first, second = energy_tensor(metric), energy_tensor(metric)
    assert np.array_equal(metric["tensor"], before)
    assert np.allclose(first["tensor"], 0, atol=1e-14)
    assert np.array_equal(first["tensor"], second["tensor"])


def test_gpu_path_matches(monkeypatch):
    """NumPy stands in for CuPy, so this runs the GPU code without a GPU."""
    import importlib

    solver = importlib.import_module("warp.solver.get_energy_tensor")
    metric, _points = bubble(0.25, depth=1.5)
    expected = energy_tensor(metric)["tensor"]
    fake = types.SimpleNamespace(**{n: getattr(np, n) for n in dir(np) if not n.startswith("_")})
    fake.asnumpy = np.asarray
    monkeypatch.setattr(solver, "cp", fake)
    assert np.allclose(energy_tensor(metric, try_gpu=1)["tensor"], expected, atol=1e-14)

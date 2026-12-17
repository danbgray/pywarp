"""The metric functions against Alcubierre's paper (gr-qc/0009013)."""

import warnings

import numpy as np
import pytest

from warp.core import alcubierre_comoving_metric, alcubierre_metric, minkowski_metric
from warp.metrics.utils import shapeFunction_Alcubierre, threePlusOneBuilder

V, R, SIGMA = 0.5, 2.0, 2.0
SPACING = 0.25
SPACE = 17
CENTRE = (SPACE // 2) * SPACING


def comoving():
    return alcubierre_comoving_metric(
        (1, SPACE, SPACE, SPACE), (0, CENTRE, CENTRE, CENTRE), V, R, SIGMA, (1,) + (SPACING,) * 3
    )


def static():
    return alcubierre_metric(
        (3, SPACE, SPACE, SPACE), (SPACING, CENTRE, CENTRE, CENTRE), V, R, SIGMA, (SPACING,) * 4
    )


def test_shape_is_one_at_the_ship_and_zero_far_away():
    f = shapeFunction_Alcubierre(np.array([0.0, 2.0, 10.0]), 2.0, 8.0)
    assert f[0] == pytest.approx(1.0, abs=1e-12)
    assert f[1] == pytest.approx(0.5, abs=1e-12)
    assert 0 <= f[2] < 1e-12


@pytest.mark.parametrize("build", [static, comoving])
def test_metric_matches_the_line_element(build):
    """ds^2 = -dt^2 + (dx + g_tx dt)^2 + dy^2 + dz^2, whose determinant is -1."""
    g = build()["tensor"]
    assert np.allclose(g[0, 0], -1 + g[0, 1] ** 2, atol=1e-12)
    det = np.linalg.det(np.moveaxis(g, (0, 1), (-2, -1)))
    assert np.allclose(det, -1, atol=1e-12)


def test_the_two_frames_agree_at_the_ship():
    ship = SPACE // 2
    assert static()["tensor"][0, 1, 1, ship, ship, ship] == pytest.approx(-V)
    assert comoving()["tensor"][0, 1, 0, ship, ship, ship] == pytest.approx(0, abs=1e-12)


def test_builder_with_a_full_spatial_metric():
    """The inverse metric's time part depends only on the lapse."""
    rng = np.random.default_rng(1)
    shape = (2, 3, 2, 2)
    a = rng.normal(size=shape + (3, 3))
    h = np.einsum("...ik,...jk->...ij", a, a) + 3 * np.eye(3)
    gamma = [h[..., i, j] for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]]
    alpha = rng.uniform(0.5, 2, size=shape)
    beta = [rng.normal(size=shape) for _ in range(3)]

    g = threePlusOneBuilder(alpha, beta, gamma)

    assert np.allclose(g, np.swapaxes(g, 0, 1))
    for value, place in zip(gamma, [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]):
        assert np.array_equal(g[place], value)
    inverse = np.linalg.inv(np.moveaxis(g, (0, 1), (-2, -1)))
    assert np.allclose(inverse[..., 0, 0], -1 / alpha**2)


@pytest.mark.parametrize("radius, sigma", [(0, 1), (-1, 1), (1, 0), (1, -2)])
def test_bad_radius_or_sigma_is_refused(radius, sigma):
    with pytest.raises(ValueError, match="greater than 0"):
        shapeFunction_Alcubierre(np.array([1.0]), radius, sigma)


@pytest.mark.parametrize("build", [alcubierre_metric, alcubierre_comoving_metric])
def test_a_wall_the_grid_cannot_resolve_warns(build):
    with pytest.warns(UserWarning, match="0.125"):
        build((1, 20, 20, 20), (0, 10, 10, 10), 0.5, 8, 4, (1, 1, 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build((1, 20, 20, 20), (0, 1, 1, 1), 0.5, 8, 4, (1, 0.1, 0.1, 0.1))


@pytest.mark.parametrize("axis", [1, 2, 3])
def test_the_coarsest_axis_decides_the_warning(axis):
    scale = [1, 0.1, 0.1, 0.1]
    scale[axis] = 1
    with pytest.warns(UserWarning, match="grid spacing is 1"):
        alcubierre_comoving_metric((1, 9, 9, 9), (0, 1, 1, 1), 0.5, 8, 4, scale)


def test_a_time_step_that_jumps_the_wall_warns():
    """The bubble must not move more than a quarter of its wall in 1 step."""
    size, centre = (7, 9, 9, 9), (0, 1, 1, 1)
    with pytest.warns(UserWarning, match="time step"):
        alcubierre_metric(size, centre, 0.5, 2, 2, (1, 0.25, 0.25, 0.25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alcubierre_metric(size, centre, 0.5, 2, 2, (0.25,) * 4)


def test_short_grid_scaling_is_refused():
    with pytest.raises(ValueError, match="4 spacings"):
        minkowski_metric((6, 6, 6, 6), (0.1, 0.1, 0.1))

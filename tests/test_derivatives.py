"""Finite differences: exact where they should be, and of the order they claim."""

import numpy as np
import pytest

from warp.solver.derivatives import first_derivative, second_derivative


@pytest.mark.parametrize("order, degree", [("second", 2), ("fourth", 4)])
def test_exact_on_polynomials(order, degree):
    h = 0.3
    x = np.arange(9) * h
    p = np.polynomial.Polynomial(np.arange(1.0, degree + 2))
    a = np.broadcast_to(p(x)[None, :, None], (2, 9, 3))

    first = first_derivative(a, 1, h, order)
    second = second_derivative(a, 1, 1, h, h, order)

    assert first.shape == second.shape == a.shape
    assert np.allclose(first, p.deriv(1)(x)[None, :, None], atol=1e-9)
    assert np.allclose(second, p.deriv(2)(x)[None, :, None], atol=1e-9)


def test_mixed_derivative():
    x, y = np.meshgrid(np.arange(8) * 0.2, np.arange(7) * 0.1, indexing="ij")
    result = second_derivative(x**2 * y**3, 0, 1, 0.2, 0.1, "fourth")
    assert np.allclose(result, 6 * x * y**2, atol=1e-9)


@pytest.mark.parametrize("order, rate", [("second", 3.5), ("fourth", 13)])
def test_error_falls_at_the_stated_rate(order, rate):
    def worst(n):
        x = np.linspace(0, 3, n)
        h = x[1]
        first = np.abs(first_derivative(np.sin(x), 0, h, order) - np.cos(x)).max()
        second = np.abs(second_derivative(np.sin(x), 0, 0, h, h, order) + np.sin(x)).max()
        return np.array([first, second])

    assert np.all(worst(61) / worst(121) > rate)


@pytest.mark.parametrize("order, needed", [("second", 4), ("fourth", 6)])
def test_too_few_points_is_refused(order, needed):
    first_derivative(np.zeros(needed), 0, 1, order)
    with pytest.raises(ValueError, match=f"at least {needed}"):
        first_derivative(np.zeros(needed - 1), 0, 1, order)


def test_unknown_order_is_refused():
    with pytest.raises(ValueError, match="'fourth' or 'second'"):
        first_derivative(np.zeros(9), 0, 1, "sixth")

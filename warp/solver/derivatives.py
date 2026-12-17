"""Finite differences of a stated order, on an even grid."""

from functools import lru_cache
from math import factorial

import numpy as np

_ACCURACY = {"second": 2, "fourth": 4}
POINTS_NEEDED = {"second": 4, "fourth": 6}


@lru_cache(maxsize=None)
def _weights(offsets, derivative):
    """Weights that give ``derivative`` from samples at ``offsets`` grid steps."""
    powers = np.vander(np.array(offsets, dtype=float), increasing=True).T
    target = np.zeros(len(offsets))
    target[derivative] = factorial(derivative)
    return np.linalg.solve(powers, target)


def _difference(a, axis, spacing, derivative, order, xp):
    if order not in _ACCURACY:
        raise ValueError("Order Flag Not Specified Correctly. Options: 'fourth' or 'second'")
    accuracy, needed = _ACCURACY[order], POINTS_NEEDED[order]
    a = xp.moveaxis(xp.asarray(a, dtype=float), axis, 0)
    n = a.shape[0]
    if n < needed:
        raise ValueError(
            f"A {order}-order difference needs at least {needed} grid points along an axis; got {n}."
        )

    half = accuracy // 2
    out = xp.zeros_like(a)
    centred = _weights(tuple(range(-half, half + 1)), derivative)
    for k, w in enumerate(centred):
        out[half:n - half] += float(w) * a[k:n - 2 * half + k]

    # Edges: a one-sided stencil, 1 point longer for a second derivative.
    width = accuracy + derivative
    for i in range(half):
        for row, start in ((i, 0), (n - 1 - i, n - width)):
            offsets = tuple(range(start - row, start - row + width))
            for k, w in enumerate(_weights(offsets, derivative)):
                out[row] += float(w) * a[start + k]

    return xp.moveaxis(out / spacing**derivative, 0, axis)


def first_derivative(a, axis, spacing, order, xp=np):
    """The derivative of ``a`` along ``axis``."""
    return _difference(a, axis, spacing, 1, order, xp)


def second_derivative(a, axis1, axis2, spacing1, spacing2, order, xp=np):
    """The second derivative of ``a`` along ``axis1`` and ``axis2``."""
    if axis1 == axis2:
        return _difference(a, axis1, spacing1, 2, order, xp)
    return first_derivative(first_derivative(a, axis1, spacing1, order, xp), axis2, spacing2, order, xp)

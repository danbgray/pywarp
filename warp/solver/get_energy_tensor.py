"""The energy tensor of a metric on a grid.

Arrays are ``(4, 4, t, x, y, z)``: 2 tensor indices, then the grid. The time
coordinate is a length (ct), and G = c = 1 unless SI units are asked for.
"""

from datetime import date

import numpy as np
from numba import njit

from .derivatives import POINTS_NEEDED, first_derivative, second_derivative

try:
    import cupy as cp  # type: ignore
except Exception:  # pragma: no cover - CuPy optional
    cp = None

# c^4 / G in newtons (CODATA 2018). On a grid in metres it turns the geometric
# energy density, in 1/m^2, into J/m^3.
SI_FACTOR = 299792458.0**4 / 6.67430e-11


def c4Inv(tensor):
    """Invert the 4x4 matrix held at each grid point."""
    if tensor.shape[0] != 4 or tensor.shape[1] != 4:
        raise ValueError("The first two dimensions of the input tensor must be of size 4.")
    matrices = np.moveaxis(np.asarray(tensor, dtype=float), (0, 1), (-2, -1))
    try:
        inverse = np.linalg.inv(matrices)
    except np.linalg.LinAlgError:
        inverse = np.full_like(matrices, np.inf)
    # Singular up to rounding: the inverse has no correct digits left.
    size = np.abs(matrices).max(axis=(-2, -1)) * np.abs(inverse).max(axis=(-2, -1))
    if np.any(size > 1e14):
        raise ValueError("Metric tensor is singular and cannot be inverted.")
    return np.ascontiguousarray(np.moveaxis(inverse, (-2, -1), (0, 1)))


def _check_grid(shape, order):
    """Refuse a grid that would give a wrong answer without saying so."""
    needed = POINTS_NEEDED[order]
    for name, points in zip("txyz", shape):
        if points == 1 and name == "t":
            continue  # a metric that does not change with time
        if points == 1:
            raise ValueError(
                f"The grid is a flat slice, with 1 point along {name}. The curvature across "
                f"it would be left out. Use at least {needed} points along {name}."
            )
        if points < needed:
            raise ValueError(
                f"A {order}-order solution needs at least {needed} grid points along {name}; "
                f"got {points}."
            )


@njit
def _ricciT_loops(diff1_flat, diff2_flat, inv_flat):
    """Numba-accelerated loops for Ricci tensor calculation."""
    ricci_flat = np.zeros((4, 4, diff1_flat.shape[-1]))
    for i in range(4):
        for j in range(i, 4):
            for idx in range(diff1_flat.shape[-1]):
                temp = 0.0
                for a in range(4):
                    for b in range(4):
                        temp -= 0.5 * (
                            diff2_flat[i, j, a, b, idx]
                            + diff2_flat[a, b, i, j, idx]
                            - diff2_flat[i, b, j, a, idx]
                            - diff2_flat[j, b, i, a, idx]
                        ) * inv_flat[a, b, idx]
                for a in range(4):
                    for b in range(4):
                        for c in range(4):
                            for d in range(4):
                                temp += 0.5 * (
                                    0.5 * diff1_flat[a, c, i, idx] * diff1_flat[b, d, j, idx]
                                    + diff1_flat[i, c, a, idx] * diff1_flat[j, d, b, idx]
                                    - diff1_flat[i, c, a, idx] * diff1_flat[j, b, d, idx]
                                ) * inv_flat[a, b, idx] * inv_flat[c, d, idx]
                                temp -= 0.25 * (
                                    diff1_flat[j, c, i, idx]
                                    + diff1_flat[i, c, j, idx]
                                    - diff1_flat[i, j, c, idx]
                                ) * (
                                    2 * diff1_flat[b, d, a, idx] - diff1_flat[a, b, d, idx]
                                ) * inv_flat[a, b, idx] * inv_flat[c, d, idx]
                ricci_flat[i, j, idx] = temp
                if i != j:
                    ricci_flat[j, i, idx] = temp
    return ricci_flat


def _ricciT_loops_gpu(diff1_flat, diff2_flat, inv_flat):
    """CuPy implementation of the Ricci tensor loops."""
    ricci_flat = cp.zeros((4, 4, diff1_flat.shape[-1]))
    for i in range(4):
        for j in range(i, 4):
            temp = cp.zeros(diff1_flat.shape[-1])
            for a in range(4):
                for b in range(4):
                    temp -= 0.5 * (
                        diff2_flat[i, j, a, b]
                        + diff2_flat[a, b, i, j]
                        - diff2_flat[i, b, j, a]
                        - diff2_flat[j, b, i, a]
                    ) * inv_flat[a, b]
            for a in range(4):
                for b in range(4):
                    for c in range(4):
                        for d in range(4):
                            temp += 0.5 * (
                                0.5 * diff1_flat[a, c, i] * diff1_flat[b, d, j]
                                + diff1_flat[i, c, a] * diff1_flat[j, d, b]
                                - diff1_flat[i, c, a] * diff1_flat[j, b, d]
                            ) * inv_flat[a, b] * inv_flat[c, d]
                            temp -= 0.25 * (
                                diff1_flat[j, c, i]
                                + diff1_flat[i, c, j]
                                - diff1_flat[i, j, c]
                            ) * (
                                2 * diff1_flat[b, d, a] - diff1_flat[a, b, d]
                            ) * inv_flat[a, b] * inv_flat[c, d]
            ricci_flat[i, j] = temp
            if i != j:
                ricci_flat[j, i] = temp
    return ricci_flat

def ricciT(inv_metric, metric, delta, try_gpu=0, order="fourth"):
    """The covariant Ricci tensor of a covariant metric.

    ``delta`` is the grid spacing along t, x, y and z. A time axis of 1 point
    means the metric does not change with time.
    """
    gpu = bool(try_gpu) and cp is not None
    xp = cp if gpu else np
    metric = xp.asarray(metric, dtype=float)
    inv_metric = xp.asarray(inv_metric, dtype=float)
    grid = metric.shape[2:]
    _check_grid(grid, order)

    # diff_1[i, j, k] = d_k g_ij and diff_2[i, j, k, n] = d_k d_n g_ij
    diff_1 = xp.zeros((4, 4, 4) + grid)
    diff_2 = xp.zeros((4, 4, 4, 4) + grid)
    varying = [k for k in range(4) if grid[k] > 1]
    for k in varying:
        diff_1[:, :, k] = first_derivative(metric, 2 + k, delta[k], order, xp)
        for n in varying:
            if n < k:
                diff_2[:, :, k, n] = diff_2[:, :, n, k]
            else:
                diff_2[:, :, k, n] = second_derivative(
                    metric, 2 + k, 2 + n, delta[k], delta[n], order, xp
                )

    loops = _ricciT_loops_gpu if gpu else _ricciT_loops
    ricci = loops(
        diff_1.reshape(4, 4, 4, -1), diff_2.reshape(4, 4, 4, 4, -1), inv_metric.reshape(4, 4, -1)
    )
    if gpu:
        ricci = cp.asnumpy(ricci)
    return ricci.reshape((4, 4) + grid)

def ricciS(ricci_tensor, inv_metric):
    """The Ricci scalar: the Ricci tensor summed with the inverse metric."""
    return np.einsum("ij...,ij...->...", ricci_tensor, inv_metric)

def einT(ricci_tensor, ricci_scalar, metric):
    """The covariant Einstein tensor."""
    return ricci_tensor - 0.5 * ricci_scalar * metric

def einE(einstein_tensor, inv_metric):
    """The contravariant energy tensor, in geometric units: G^kl / (8 pi)."""
    raised = np.einsum("ij...,ik...,jl...->kl...", einstein_tensor, inv_metric, inv_metric)
    return raised / (8 * np.pi)

def met2den(tensor, scaling, try_gpu=0, order="fourth"):
    """The contravariant energy tensor of a covariant metric, in geometric units."""
    inv_metric = c4Inv(tensor)
    ricci_tensor = ricciT(inv_metric, tensor, scaling, try_gpu, order)
    ricci_scalar = ricciS(ricci_tensor, inv_metric)
    return einE(einT(ricci_tensor, ricci_scalar, tensor), inv_metric)

def met2den2(tensor, scaling, try_gpu=0):
    """``met2den`` with second-order differences."""
    return met2den(tensor, scaling, try_gpu, order="second")

def get_energy_tensor(metric, diffOrder='fourth', try_gpu=0, units='geometric'):
    """Compute the contravariant stress-energy tensor from ``metric``.

    Parameters
    ----------
    metric : dict
        Metric tensor dictionary with a covariant ``tensor`` entry.
    diffOrder : str, optional
        Differentiation order to use (``'second'`` or ``'fourth'``),
        by default ``'fourth'``. These need 4 and 6 grid points along each
        axis. A time axis may also have 1 point, for a steady metric.
    try_gpu : int, optional
        Attempt GPU computation when non-zero and CuPy is available.
    units : str, optional
        ``'geometric'`` (G = c = 1, the default) gives 1/length^2 in the grid's
        own length unit. ``'si'`` gives J/m^3 for a grid in metres.

    Returns
    -------
    dict
        Dictionary containing the stress-energy tensor and metadata.  The tensor
        has shape ``(4, 4, *metric['tensor'].shape[2:])``.

    Raises
    ------
    ValueError
        If ``diffOrder`` or ``units`` is invalid, the metric is singular or not
        ``covariant``, or the grid has too few points.
    """
    if diffOrder not in POINTS_NEEDED:
        raise ValueError("Order Flag Not Specified Correctly. Options: 'fourth' or 'second'")
    if units not in ('geometric', 'si'):
        raise ValueError("units must be 'geometric' or 'si'.")
    if metric['index'].lower() != "covariant":
        raise ValueError("Metric index must be 'covariant' for this calculation.")
    tensor = np.asarray(metric['tensor'])
    if not np.allclose(tensor, np.swapaxes(tensor, 0, 1), equal_nan=True):
        raise ValueError("The metric is not symmetric: g[i, j] and g[j, i] must be the same.")
    if tensor.shape[2] == 1 and not metric.get('steady', True):
        raise ValueError(
            "This bubble moves through the grid, and 1 time point cannot show that. Use "
            f"alcubierre_comoving_metric, or at least {POINTS_NEEDED[diffOrder]} time points."
        )

    energy_tensor = met2den(tensor, metric['scaling'], try_gpu, diffOrder)
    if units == 'si':
        energy_tensor = energy_tensor * SI_FACTOR

    return {
        'type': "Stress-Energy",
        'tensor': energy_tensor,
        'coords': metric['coords'],
        'index': "contravariant",
        'order': diffOrder,
        'units': units,
        'name': metric['name'],
        'date': date.today()
    }

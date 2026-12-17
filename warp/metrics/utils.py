import warnings

import numpy as np

def setMinkowskiThreePlusOne(gridSize):
    alpha = np.ones(gridSize)
    beta = [np.zeros(gridSize) for _ in range(3)]
    gamma = [np.zeros(gridSize) for _ in range(6)]

    # Assign Minkowski values
    gamma[0][:] = 1  # g_xx = 1
    gamma[1][:] = 1  # g_yy = 1
    gamma[2][:] = 1  # g_zz = 1

    return alpha, beta, gamma

def shapeFunction_Alcubierre(r, R, sigma):
    """Alcubierre's equation 6: 1 inside the bubble, 0 far outside, 0.5 at ``R``.

    ``sigma`` is 1/length. The wall's thickness, taken as 1 divided by its
    steepest slope, is ``2 / sigma``.
    """
    if R <= 0 or sigma <= 0:
        raise ValueError("R and sigma must both be greater than 0.")
    return (np.tanh(sigma * (r + R)) - np.tanh(sigma * (r - R))) / (2 * np.tanh(sigma * R))

def warnIfWallUnresolved(gridScale, sigma):
    """Warn when fewer than 4 grid points cross the bubble's wall."""
    needed = 0.5 / sigma
    widest = max(gridScale[1:4])
    if widest > needed:
        warnings.warn(
            f"The bubble's wall is {2 / sigma:g} thick and the grid spacing is {widest:g}. "
            f"Use a spacing of {needed:g} or less, or a smaller sigma; "
            "energies from this grid will be wrong.",
            UserWarning,
            stacklevel=4,
        )

def threePlusOneBuilder(alpha, beta, gamma):
    """Build the covariant metric from its 3+1 parts.

    ``beta`` is the shift with its index down. ``gamma`` is the spatial metric
    in the order xx, yy, zz, xy, xz, yz.
    """
    gridSize = alpha.shape
    tensor = np.zeros((4, 4) + gridSize)

    for value, (i, j) in zip(gamma, [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]):
        tensor[i, j] = tensor[j, i] = value
    for i in range(3):
        tensor[0, i + 1] = tensor[i + 1, 0] = beta[i]

    # g_tt = -alpha^2 + beta_i beta^i
    spatial = np.moveaxis(tensor[1:, 1:], (0, 1), (-2, -1))
    shift = np.moveaxis(tensor[0, 1:], 0, -1)
    beta_up = np.linalg.solve(spatial, shift[..., np.newaxis])[..., 0]
    tensor[0, 0] = -alpha**2 + np.sum(shift * beta_up, axis=-1)

    return tensor

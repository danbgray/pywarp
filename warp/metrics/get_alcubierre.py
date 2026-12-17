import numpy as np
from datetime import date
from .utils import (
    setMinkowskiThreePlusOne,
    shapeFunction_Alcubierre,
    threePlusOneBuilder,
    warnIfWallUnresolved,
)

def metric_get_alcubierre(gridSize, worldCenter, v, R, sigma, gridScale=(1, 1, 1, 1)):
    metric = {
        # The bubble crosses this grid, so one moment does not tell the solver everything.
        "steady": v == 0,
        "params": {
            "gridSize": gridSize,
            "worldCenter": worldCenter,
            "velocity": v,
            "R": R,
            "sigma": sigma,
        },
        "type": "metric",
        "name": "Alcubierre",
        "scaling": gridScale,
        "coords": "cartesian",
        "index": "covariant",
        "date": str(date.today()),
    }

    alpha, beta, gamma = setMinkowskiThreePlusOne(gridSize)

    t_indices, x_indices, y_indices, z_indices = np.indices(gridSize)

    x = x_indices * gridScale[1] - worldCenter[1]
    y = y_indices * gridScale[2] - worldCenter[2]
    z = z_indices * gridScale[3] - worldCenter[3]
    t = t_indices * gridScale[0] - worldCenter[0]

    xs = t * v
    r = np.sqrt((x - xs)**2 + y**2 + z**2)
    fs = shapeFunction_Alcubierre(r, R, sigma)
    warnIfWallUnresolved(gridScale, sigma, v if gridSize[0] > 1 else 0)

    beta[0] = -v * fs

    metric["tensor"] = threePlusOneBuilder(alpha, beta, gamma)

    return metric

def metric_get_alcubierre_comoving(gridSize, worldCenter, v, R, sigma, gridScale=(1, 1, 1, 1)):
    if gridSize[0] > 1:
        raise ValueError('The time grid is greater than 1, only a size of 1 can be used in comoving')

    metric = {
        "params": {
            "gridSize": gridSize,
            "worldCenter": worldCenter,
            "velocity": v,
            "R": R,
            "sigma": sigma,
        },
        "type": "metric",
        "name": "Alcubierre Comoving",
        "scaling": gridScale,
        "coords": "cartesian",
        "index": "covariant",
        "date": str(date.today()),
    }

    alpha, beta, gamma = setMinkowskiThreePlusOne(gridSize)

    x_indices, y_indices, z_indices = np.indices(gridSize[1:])

    x = x_indices * gridScale[1] - worldCenter[1]
    y = y_indices * gridScale[2] - worldCenter[2]
    z = z_indices * gridScale[3] - worldCenter[3]

    r = np.sqrt(x**2 + y**2 + z**2)
    fs = shapeFunction_Alcubierre(r, R, sigma)
    warnIfWallUnresolved(gridScale, sigma)

    beta[0] = v * (1 - fs)

    metric["tensor"] = threePlusOneBuilder(alpha, beta, gamma)

    return metric

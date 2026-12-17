# Troubleshooting

## Singular matrix errors

Some routines invert the metric tensor and will fail if it becomes singular. If you encounter `ValueError: Metric tensor is singular and cannot be inverted`, check the metric you passed in: its determinant is 0 at some grid point. The built-in metrics are never singular.

## The wall is too thin for the grid

This warning means fewer than 4 grid points cross the bubble's wall, so the energies will be wrong. Use a smaller grid spacing or a smaller `sigma`.

## Recommended Alcubierre parameters

For experimentation use:

```python
from warp.core import alcubierre_comoving_metric
metric = alcubierre_comoving_metric(
    (1, 49, 49, 49), (0, 12, 12, 12), v=0.5, R=8, sigma=1, grid_scale=(1, 0.5, 0.5, 0.5)
)
```

The wall is 2 thick and the points are 0.5 apart, so 4 points cross it.

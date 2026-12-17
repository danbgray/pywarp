# Units and Conventions

PyWarp operates in natural units where the speed of light \(c\) is set to one. Time and distance are therefore measured relative to the grid scaling provided when a metric is generated.

## Grid scaling

Each metric generator accepts a `grid_scale` (or `grid_scaling`) argument specifying the spacing along `(t, x, y, z)`. For example `grid_scale=(1, 10, 10, 10)` treats each spatial step as ten times larger than the default.

## Energy units

Energies are in geometric units, where G and c are both 1, so an energy density is 1/length^2 in the
grid's own length unit. For a grid in metres, `energy_tensor(metric, units="si")` gives J/m^3.

One geometric unit is 1.2e44 J/m^3, so rounding noise looks large in SI: flat space can show 1e28 J/m^3
or more. Compare a value with the peak before reading anything into it.

The time coordinate is a length too: the distance light travels in that time.

# Changelog

## 0.2.0

**Energies from 0.1.0 are wrong. Please recompute them.**

Fixed:
- The solver summed over y and z in space instead of over the tensor's indices. For an Alcubierre
  drive whose energy density runs from -0.00249 to 0, it gave -162.6 to 41.8.
- The Alcubierre shape function was a shell that peaked at the wall. It is now equation 6 of
  [Alcubierre's paper](https://arxiv.org/abs/gr-qc/0009013): 1 at the ship, 0 far away.
- The metric's time term left out `beta_i beta^i`.
- The result was the Einstein tensor. It is now divided by `8 pi`, so it is the energy tensor.
- `"second"` and `"fourth"` ran the same code. They are now second- and fourth-order differences.
- `pip install .` stopped with an error.

Changed:
- **`sigma` is now 1/length**, as in the paper. It was a width. The wall is `2 / sigma` thick, so a
  larger `sigma` gives a thinner wall.
- Energies are in geometric units (G = c = 1). `energy_tensor(metric, units="si")` gives J/m^3 for a
  grid in metres.
- A grid needs 4 points along each axis for `"second"` and 6 for `"fourth"`. The time axis can also
  have 1 point, for a metric that does not change with time. A flat slice in space is refused.
- A singular metric is an error. It used to be replaced by the identity.
- You get a warning when the grid is too coarse for the bubble's wall.
- The Rust extension is installed as `warp.warp_core`. The solver does not use it in this release.
- `takeFiniteDifference1` and `takeFiniteDifference2` are replaced by `warp.solver.derivatives`.

Switched off until 0.3.0:
- `eval_metric`, `get_energy_conditions`, `get_scalars` and `do_frame_transfer` raise
  `NotReliableError`, and so do `run_parameter_sweep` and `run_time_evolution`, which call them.
  They gave wrong answers, and `eval_metric` returned zeros, meaning "no violation", when its
  calculations failed.
- The notebooks use these functions and do not run on 0.2.0.

Known: flow lines (`get_momentum_flow_lines`) fail with recent versions of NumPy.

pywarp follows the structure of [WarpFactory](https://github.com/NerdsWithAttitudes/WarpFactory).
`LICENSE` now carries its copyright notice.

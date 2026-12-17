# Example Workflows

> Switched off in 0.2.0, because the answers were wrong. `eval_metric` and the notebooks
> need functions that raise `NotReliableError`
> until they are rewritten for 0.3.0.

The notebooks in the repository showcase how to combine metric generation, stress--energy computation and visualization into a single workflow. Start with `notebooks/intro.ipynb` for a pure Python example or `notebooks/rust_demo.ipynb` to see the Rust extension in action.

Typical steps:

1. Build a metric using one of the helper functions:
   ```python
   from warp.core import alcubierre_comoving_metric
   metric = alcubierre_comoving_metric(
       (1, 49, 49, 49), (0, 12, 12, 12), v=0.5, R=8, sigma=1, grid_scale=(1, 0.5, 0.5, 0.5)
   )
   ```
2. Compute the stress--energy tensor and evaluate energy conditions:
   ```python
   from warp.core import energy_tensor
   from warp.analyzer.eval_metric import eval_metric
   tensor = energy_tensor(metric)
   results = eval_metric(metric)
   ```
3. Visualize the results with the helpers in ``warp.visualizer``:
   ```python
   from warp.visualizer import plot_scalar_field, plot_vector_field

   # Energy conditions are returned as scalar fields
   fig = plot_scalar_field(results["null"], backend="matplotlib")

   # Momentum flow lines are lists of arrays
   lines = get_momentum_flow_lines(results["energy_tensor"], [...], 0.1, 100, 1.0)
   fig2 = plot_vector_field(lines, backend="plotly")
   ```

Additional examples and visualizations will be added once the pending features from `docs/TASKS.md` are implemented.

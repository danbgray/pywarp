# PyWarp

Pywarp is a set of functions and methods to evaluate warp drive spacetimes using Einstein's theory of General Relativity inspired by Warp Factory https://github.com/NerdsWithAttitudes/WarpFactory as a numerical process.

PyWarp is a Python package for calculating the stress-energy tensor from a given metric tensor using Einstein's Field Equations. This package provides a set of functions to compute various tensors, including the Ricci tensor, Ricci scalar, Einstein tensor, and the stress-energy tensor itself.

## Installation

PyWarp uses a Rust extension built with [maturin](https://github.com/PyO3/maturin).
You can either install the package directly with `pip` or set up a development
environment using the helper script.

### Standard `pip` install

Create a fresh virtual environment and install the project. The Rust extension
is compiled automatically during installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install .
```

### Development setup with `scripts/install.sh`

If you prefer working with `pipenv`, clone the repository and run the helper
script which installs all Python dependencies:

```bash
git clone https://github.com/danbgray/pywarp.git
cd pywarp
./scripts/install.sh
pipenv shell
maturin develop
```
Running `maturin develop` compiles the `warp_core` crate and installs it into
the active environment.

## Usage

This builds an Alcubierre drive in the bubble's own frame and finds its energy density:

```python
from warp.core import alcubierre_comoving_metric, energy_tensor

# half the speed of light, radius 8, wall 2 / sigma = 2 thick, points every 0.5
metric = alcubierre_comoving_metric(
    (1, 49, 49, 49), (0, 12, 12, 12), v=0.5, R=8, sigma=1, grid_scale=(1, 0.5, 0.5, 0.5)
)
density = energy_tensor(metric)["tensor"][0, 0, 0]  # seen by an observer at rest

print(density.min())  # about -0.0006: negative energy, in the wall
```

Energies are in geometric units (G = c = 1). Pass `units="si"` for J/m^3 on a grid in metres.

The results are checked against equation 19 of
[Alcubierre's paper](https://arxiv.org/abs/gr-qc/0009013) and the total energy in
[Pfenning and Ford](https://arxiv.org/abs/gr-qc/9702026).

**Switched off until 0.3.0:** energy conditions, the kinematic scalars, `eval_metric` and the
pipeline functions. They gave wrong answers and now raise `NotReliableError`. The notebooks in
`notebooks/` need them, so they do not run on 0.2.0. See [CHANGELOG.md](CHANGELOG.md).

For a full manual that mirrors the structure of the WarpFactory GitBook see
`docs/guide/index.md`.

## Building the Rust extension

`warp.warp_core` holds Rust versions of the solver's inner steps. In 0.2.0 the solver does
not use them; 0.3.0 will. Installing with `pip` or running `maturin develop` compiles the extension
for the active environment. To rebuild it during development run:

```bash
maturin develop
```
This command compiles the `warp_core` crate and installs it into the current
environment. To create a wheel manually you can also run `maturin build`.

## GPU acceleration

Some solver routines can run on a CUDA capable device when
[CuPy](https://cupy.dev/) is installed. Pass ``try_gpu=1`` to functions such as
``energy_tensor`` to enable the GPU kernels. If CuPy is not
available or no compatible GPU is detected the code automatically falls back to
NumPy implementations.

## Testing

The test suite uses `pytest`. After setting up a clean environment and building
the Rust extension you can run the tests. When using `pipenv` the commands are:

```bash
./scripts/install.sh
pipenv shell
maturin develop
pipenv run pytest
```

If you installed the package with `pip` in a virtualenv simply run `pytest` from
that environment.

## Credit

PyWarp follows the structure of [WarpFactory](https://github.com/NerdsWithAttitudes/WarpFactory)
by Christopher Helmerich, Jared Fuchs and colleagues, which is also under the MIT licence. Their
paper is "Analyzing Warp Drive Spacetimes with Warp Factory",
[arXiv:2404.03095](https://arxiv.org/abs/2404.03095).

# Reproduction

The repository ships no installed environments or binary dependencies. Python 3.10+ and NumPy 1.23+ are sufficient for the package, all core tests and the study, fieldwork and topology examples. The continuation test is skipped when SciPy is absent. Use a Python and NumPy combination available on your platform. Complex-time continuation, the seven research cases and the full reference suite also use SciPy. Run commands from the source root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
python -m examples.study > study.json
python -m examples.fieldwork > fieldwork.json
```

For the measured comparison environment use Python 3.12, install `requirements-benchmark.txt` and then install the package. The two pinned runtime dependencies are separate from the package's minimum requirements. A standard setuptools build uses pip's isolated build environment.

```sh
python -m pip install -r requirements-benchmark.txt
python -m pip install .
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.flagships > local-flagships.json
python -m benchmarks.advances > local-advances.json
python -m benchmarks.paths > paths.json
python -m benchmarks.topology > local-topology.json
python -m benchmarks.run --quick
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.run > local-run.json
python -m benchmarks.run --only shift
python -m benchmarks.particles > local-particles.json
```

Use `--only` with `inverse`, `blocks`, `shift`, `certification`, `sampling`, `hub` or `dynamics`. Every method constructs its input from the script. Seeds are fixed. The script writes progress to standard error and the report to standard output. Compare rational decisions and recovered labels exactly. Use tolerances for floating-point calculations, and compare sampling estimates relative to Monte Carlo uncertainty. The large benchmarks are separate from the unit tests. They allocate several large sparse arrays and include a dense optimizer on 1,023 vertices. See [methods](../benchmarks/METHODS.md).

See [research cases](flagships.md) for seeds, hypotheses, units, matched references and observed errors. The earlier 0.3.0 data files retain their original measurements.

## Installed package check

After installation, `python tests/check_install.py` works from this directory. It runs the command suite from a temporary directory with a copy of the examples, checks command outputs and runs the Python code in the documentation against the installed package. The GitHub workflow builds and installs a wheel and runs the same checks. No workflow publishes files or packages.

## Command examples

```sh
linkage-lab moment_plan examples/schedule.json
linkage-lab channels examples/shift.json | linkage-lab recover_shift
linkage-lab sweep examples/subdivided.json | linkage-lab recover_sweep
linkage-lab certify examples/hidden.json
linkage-lab volume_bounds examples/hub.json
```

Each command accepts a JSON object whose fields match the Python keyword arguments. The procedure `sweep` omits the unknown tree and θ from the returned measurements. Specify θ again at inversion if the physical scale is known. The CLI handles small JSON transfers. Use Python for arrays, streamed workloads, independent random generators, checkpointing and parallel simulation.

## Checks and limits

* Dense matrix powers, direct inverses, independent matching polynomials and full moment comparison test all-order and finite-data conclusions on small models. A changed branch is a negative control. Integer arithmetic determines the verdict.
* Tensor Gauss–Legendre quadrature tests three rods. Enumeration checks both determinant laws and a five-point Fourier product rule tests the first two moments in the plane. Seeded statistical checks allow sampling error. They complement the distributional arguments.
* Direct solves test the oblique projection, the logarithmic determinant and projection back to the physical constraints. A Gram integration checks repeated Cartesian steps including gravity. The upper bounds in the hub experiment are rational. Floating trajectories and estimates are diagnostic.
* A numerical fit may return a tiny residual at a large parameter error. Validate held-out shifts, inspect conditioning and distinguish terminal order from vertex labelling. An interval box is conditional on its topology and stated input errors.

## Response bounds and motion on shared faces

For the recorded output use the recorded benchmark environment above, with the following optional components. The Python-only rational code also works without python-flint. That route can take considerably longer on the high-bit-length cases. The noisy example can verify all stored certificates without the optional packages.

```sh
python -m pip install python-flint==0.9.0 cvxpy==1.8.2 clarabel==0.11.1 scs==3.4.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.noisy --replay
python -m examples.noisy > local-noisy.json
python -m benchmarks.frontier --quick
python -m benchmarks.frontier > local-focused.json
python -m benchmarks.frontier --variant wide > local-wide.json
python -m benchmarks.frontier --variant large > local-large.json
```

Compare the fields in [the report](../benchmarks/FRONTIER.md). Timing and floating outputs depend on the host. Solver searches may return different valid proofs. The saved rational proofs replay without solver tolerances. The optional conic test is skipped if CVXPY is absent. Build and install a wheel outside the source directory before running `python tests/check_install.py` to exercise the installed CLI and every Python block in the guides.

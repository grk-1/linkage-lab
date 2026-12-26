# Linkage Lab

Linkage Lab recovers mechanical trees from boundary data, proves when two models have identical responses and draws independent equilibrium states of rigid rods. It also includes discrete spectra, sensor design, planar rigidity certificates and two formulations of constrained dynamics.

**Eren Ercan · version 0.3.0 · Python ≥ 3.10 · NumPy ≥ 1.23**

## Start here

From the repository root, in a Python environment of your choice, run

```sh
python -m pip install .
linkage-lab sweep examples/subdivided.json | linkage-lab recover_sweep
linkage-lab certify examples/hidden.json
python -m examples.fieldwork
python -m unittest discover -s tests -v
```

With NumPy installed, `python -m linkage_lab` runs from the checkout. Every CLI command accepts a JSON object from a file or standard input. Use integers and quoted fractions for rational data. The full Python interface includes arrays, block operators, repeated sampling and state integration.

| Question | Start with | Assumptions |
|---|---|---|
| Which single-vertex measurements determine an operator? | [moment_plan, recover_diagonal, recover_blocks](docs/inverse.md) | Known rooted shape, fixed signs or symmetric positive definite bonds |
| How many joints lie on the hidden paths? | [sweep, recover_sweep](docs/inverse.md) | Root and all tips, depth-first order, rational transformed data |
| Can two full measurements locate every branch? | [infer_reduced, enclose_shift](docs/inverse.md) | No unobserved degree-two joints, static and one positive shift |
| Do arbitrary sensors distinguish two trees at any frequency? | [certify, response_matrix](docs/inverse.md) | Arbitrary marked lists, rational coefficients for the decision |
| How can I initialize a long rigid chain at equilibrium? | [chain_directions, CartesianTree](docs/mechanics.md) | Pinned or free chain, intrinsic kinetic volume |
| Will whole-tree sampling work on my mass distribution? | [volume_bounds, VolumeSampler](docs/mechanics.md) | Pinned tree, no field, dimension at least two |
| Which other mechanisms and measurements can I study? | [Guide](GUIDE.md), [worked derivations](RESEARCH.md) | Unit spectra, cyclic synthesis, placement, unknown pivot, planar graphs, Gram flow and dimension |

## Identify an operator from diagonal data

```python
import linkage_lab as ll

p = [0, 1, 1, 2, 2, 3, 6, 6]
plan = ll.moment_plan(p)
assert sum(plan["orders"]) == 2*len(p)-1
rows = ll.leaf_moments(p, masses=[1, 2, 3, 4, 5, 6, 7, 8])
fit = ll.recover_diagonal(p, rows)
assert fit["masses"][-1] == "8"
```

For a planted tree the pivot is 0. The first moving mass touches the pivot. Entry `p[v-1]` is the parent of vertex `v`. At the rotating centre let `K` be the grounded stiffness matrix with edge conductances θ divided by squared lengths. The response is the resolvent of `A = M^(-1/2) K M^(-1/2)` with diagonal mass matrix `M`. This is also a model for scalar mass-spring networks. The returned scale fixes the first mass to one.

## Sample and evolve 512 rods

```python
import numpy as np
from linkage_lab import CartesianTree, chain_directions

rng = np.random.default_rng(8)
m = np.linspace(0.7, 1.3, 512)
tree = CartesianTree(list(range(len(m))), m)
directions, work = chain_directions(m, dimension=3, count=4, rng=rng)
x, v = tree.state(directions[0], energy=256, rng=rng)
x, v = tree.step(x, v, 0.001)
assert np.max(np.abs(tree.residual(x, v))) < 1e-9
```

The position density includes the square root of the constraint determinant. Consecutive states in a trajectory are dependent. Use fresh directions and velocities for independent starts.

## Evidence and reproduction

[Comparison methods and results](benchmarks/METHODS.md) give timings, measured errors, failed approaches and cases where another method is faster. The [raw run](benchmarks/results.json) includes input sizes, repeat times and versions. The [matched particle comparison](benchmarks/particles.json) reports twelve repetitions per case. The [end-to-end experiments](examples/fieldwork.py) reconstruct 500 unknown masses, predict a held-out response after sensor shuffling, integrate a sampled chain and prove a bound on trial counts. Their [saved results](examples/fieldwork-results.json) were generated from synthetic inputs.

```sh
python -m pip install ".[bench]"
python -m benchmarks.run --quick
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.run > run.json
```

The comparisons require SciPy. No network is used during execution. See [reproduction and testing](docs/reproduce.md) for the pinned environment, portable installation checks and more examples.

## Citation and terms

Cite Eren Ercan, *Linkage Lab*, version 0.3.0, computer software, 2026. Include the method, input, version and seed used in an experiment. [CITATION.cff](CITATION.cff) contains the machine-readable record. [Provenance](PROVENANCE.md) lists the mathematical sources and dependency terms. No project licence has been selected. No public release identifier has been assigned.

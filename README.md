# Linkage Lab

Linkage Lab recovers mechanical trees from boundary data, proves when two models have identical responses and draws independent equilibrium states of rigid rods. It computes discrete spectra and sensor visibility, transports variations on constrained systems and tests planar rigidity. For signed tensor networks it bounds absolute sums, compares latent models on different trees and samples the original distribution.

**Eren Ercan · version 0.6.0 · Python ≥ 3.10 · NumPy ≥ 1.23 · [MIT licence](LICENSE)**

[Choose the next measurement or predict a whole interval](docs/identification.md) using individual real responses, full matrices, or mixed spectral data. [Certify an estimator under measurement error](docs/recovery.md) with a uniform upper bound and two indistinguishable spectra. The [matched comparisons](benchmarks/PREDICTION.md) include empirical Laplacians, an image Gram matrix, HiGHS, two Loewner fits and state Galerkin. The same release includes spatial inertia tests and degree-bounded certificates for rational first integrals.

For systems with a known spectral band and input Gram matrix, [recover the response or construct the extremal alternatives](docs/ports.md). This works for symmetric operators of unknown size, including systems with no tree structure. [Test the methods](benchmarks/FRONTIER.md) on a 65,536-state model, a 4,612-degree-of-freedom mechanism and conditional sums over signed trees.

The [seven research cases](docs/flagships.md) include the component exception of two coupled four-bars, complex continuation of a spatial hinge, the Lehmer multiplier and an all-frequency identity on 2,193 moving vertices. The [0.4 comparisons](benchmarks/advances.json) include 128 independent configurations of 2,046 rods, a 256-edge inverse problem and a distribution on $2^{160}$ records. These are reproducible mathematical examples, with exact decisions and floating diagnostics identified separately.

## Start here

Install from GitHub in a Python environment of your choice:

```sh
python -m pip install git+https://github.com/grk-1/linkage-lab.git
```

For the supplied examples and tests, clone the repository and run from its root:

```sh
python -m pip install .
linkage-lab sweep examples/subdivided.json | linkage-lab recover_sweep
linkage-lab certify examples/hidden.json
python -m examples.fieldwork
linkage-lab port_bounds examples/ports.json
linkage-lab common_bar examples/loops.json
python -m examples.noisy --replay
python -m unittest discover -s tests -v
```

With NumPy installed, `python -m linkage_lab` runs from the checkout. Every CLI command accepts a JSON object from a file or standard input. Use integers and quoted fractions for rational data. The full Python interface includes arrays, block operators, repeated sampling and state integration.

| Question | Start with | Assumptions |
|---|---|---|
| Can I identify without slopes or a known order? | [AdaptiveReadings](docs/identification.md) | Known input Gram, rational record, distinct shifts |
| What can noisy measurements prove? | [SpectralRecovery](docs/recovery.md) | Positive measure, rational signal and error ratios, known spectral set |
| What should I predict with full or mixed readings? | [MixedBounds, RelativePredictor and SchurSweep](docs/identification.md) | Use the half-line rule when the spectral upper bound is unknown |
| Does a rational field have additional integrals? | [integral_test and rotor_test](docs/recovery.md) | Degree-bounded test or specific inertia criteria |
| Which input should I probe next? | [ProbeBounds, DirectionalReadings, DesignAudit, HermitianProbes and PortRegion](docs/ports.md) | Known band and normalization, directional output with or without slope, full values, upper half-plane probes for Hermitian systems |
| Can I advance a whole branching rotation system in one step? | [HingeTree](docs/extension.md) | Equal charged pair sums per frame for the closed form |
| What does a missing matching change? | [complete_profile, dense_profile and separated_profile](docs/extension.md) | Pinned, zero field, dense graph |
| Can I condition a signed model and draw from its powers? | [PowerLaw](docs/extension.md) | Rational tensor tree, positive integer power |
| How can I sample a branching mechanism with extreme masses? | [BranchSampler](docs/algorithms.md) | Pinned or free, zero field, 2D to 4D |
| Can I count invisible modes or enclose a multiplier? | [TreeModes](docs/algorithms.md) | Rational weights, constant centre tensions |
| Is a hidden longer chain compatible with the same data? | [recover_path, path_readings, longer_path](docs/paths.md) | Either both normalized ends or physical single-tip compliance |
| How do I recover a clamped chain from tip deflection? | [compliance](docs/algorithms.md) | Distinct nonnegative shifts, optional known end mass |
| Can I differentiate a step or continue in complex time? | [Constraints, short_sheet, poisson](docs/algorithms.md) | Regular chart, SciPy for complex integration |
| How does mass affect the Gaussian comparison? | [GramProfile, tree_profile](docs/algorithms.md) | Full-rank pinned section, closed form in zero field on trees |
| Can I compare two latent trees or sample rare disagreements? | [WordLaw, TensorLaw, align_trees](docs/contractions.md) | Finite rational inputs, bounded width for polynomial cost |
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
python -m examples.flagships > flagships.json
python -m benchmarks.advances --quick
python -m benchmarks.topology --quick
python -m benchmarks.paths --quick
python -m benchmarks.run --quick
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.run > run.json
```

The flagship continuation and SciPy comparisons require the optional dependencies. The topology comparison runs with NumPy alone. No network is used during execution. See [reproduction and testing](docs/reproduce.md) for the pinned environment, portable installation checks and more examples.

## Citation and terms

Cite Eren Ercan, *Linkage Lab*, version 0.6.0, computer software, 2026. Include the method, input, version and seed used in an experiment. [CITATION.cff](CITATION.cff) contains the machine-readable record. [Provenance](PROVENANCE.md) lists the mathematical sources and dependency terms. The software, original examples and documentation in this repository are available under the [MIT licence](LICENSE). Dependency and upstream data terms remain separate; see [PROVENANCE.md](PROVENANCE.md). Research results are presented with their stated assumptions and reproducible checks, not as hardware validation.

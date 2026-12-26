# Prediction and identification comparisons

All shifts and sizes are in the scripts. Times are single runs on a shared x86-64 Linux worker with one BLAS thread. Use the raw files for full precision. A finite grid measures performance on those shifts. The continuous mathematical guarantees follow from the proofs. Floating calculations of those guarantees are diagnostics.

## Eight full measurements, four inputs

[conditional.py](conditional.py) uses the weighted Zachary network Laplacian and the Gram matrix of the 64 pixel columns from 1,797 handwritten digits. The matrix is divided by its maximum absolute row sum to put the spectrum in $[0,1]$. Loads are the first three and last vertex in NetworkX order, or pixel sums within each of the first four digit classes. The task is predicting a matrix response. It has no classification or social inference objective.

We solve exactly at eight near-optimal shifts rounded to denominator at most 500,000. Every response-only estimator gets the same matrices. The normalization is available to all. The comparison uses the 401 logarithmic test points in $[10^{-4},2]$ together with design peaks, giving 409 distinct targets. For each prediction and reference $R$ we take the largest absolute generalized eigenvalue of the symmetric error relative to $R$. The columns below maximize this score over the grid. The compatible columns also maximize it over **all** systems consistent with the data at that shift, using both endpoints. Values in the table use floating evaluation of the rational pencils. [The raw output](conditional.json) includes the exact shifts.

| Estimator | Network observed | Network compatible | Digits observed | Digits compatible |
|---|---:|---:|---:|---:|
| Conditional harmonic | 2.6080e-5 | 3.53099e-5 | 3.8276e-5 | 8.42487e-5 |
| Arithmetic midpoint | 2.6079e-5 | 3.53111e-5 | 3.8271e-5 | 8.42558e-5 |
| Interlaced Loewner | 2.7465e-4 | 2.8541e-4 | 1.0844e-4 | 1.6893e-4 |
| Loewner on $M-sR$ | 1.4137e-5 | 7.0622e-5 | 7.2541e-5 | 1.6848e-4 |
| Linear minimax before observing values | 2.5574e-3 | 2.5574e-3 | 2.4447e-3 | 2.4450e-3 |
| Galerkin with state and operator access | 3.8952e-10 | | 8.9100e-9 | |

The arithmetic midpoint was slightly more accurate on both observed systems. The shifted Loewner fit won among the response-only methods on the observed network. The harmonic model minimizes the worst compatible relative error, here improving only slightly over the midpoint. The Loewner pencils use alternating node sets, two SVD truncations at relative threshold $10^{-12}$ and symmetric outputs. The second fits the shifted transfer and reverses the transform. This is a comparison of two concrete fits, without a search over partitions. The Galerkin basis spans the same state solves, with additional access to the operator. It was much more accurate on the observed systems. The [three earlier negative comparisons](FRONTIER.md) remain relevant.

| Fit and sweep stage in seconds | Network | Digits |
|---|---:|---:|
| Rational model fit | 3.079 | 25.776 |
| Compile both endpoint pencils and evaluate | 1.301 | 1.275 |
| Strict floating Schur fit and prediction | 0.00795 | 0.01210 |
| Two floating Loewner fits and predictions together | 0.01175 | 0.01297 |
| Linear weights and prediction | 0.00145 | 0.00518 |
| State projection and evaluation | 0.00315 | 0.01533 |

These times exclude acquiring the data. The pencil compilation time excludes harmonic combination. Schur endpoints differed from the independently compiled endpoints by up to 4.68e-9 and 3.65e-14 respectively. An initial 1e-9 regression threshold failed on the network. The replay uses 1e-7 and records the discrepancy. There is no claim that this tolerance is guaranteed. Use the rational path for equality or order decisions.

## Choosing measurements

[prediction.py](prediction.py) also runs unrounded optimal and geometric designs. Their worst grid radii before observing values were 0.002562 and 0.015436. The geometric design gave better shifted Loewner and state Galerkin errors on the network. The design optimizes the measurement guarantee for arbitrary systems. The [results](prediction.json) include both node schedules and a direct check of the two extremal spectra. The independent half-line case in [recovery.py](recovery.py) combines fractional powers and a constant over twelve decades with 15 readings. The designed and geometric grid errors were 0.03071 and 0.05778.

On the Florentine families and Zachary Laplacians the integer block Krylov ranks were 15 and 34. Individual slope-free recovery used 27 and 65 right hand sides and reproduced two unused shifts rationally. The full-matrix rule takes twice the Krylov depth times four, hence 40 and 72 right hand sides. We ran that rule on the first graph. On the second its count was calculated from the independent depth. On the first graph the fixed generic design of 0.5.0 also succeeded with 27 readings in 1.13 s versus 1.47 s online. The deterministic identification of the larger network took 74 s, of which 0.46 s was spent on the measurements. Repeated rational fits are costly relative to these small forward systems. For three directional readings with slopes plus two, three or four full readings on that network the maximum conditional relative radii over four test shifts were 0.1365, 0.03847 and 0.02254. Each target midpoint was also realized by a separate rational witness.

## An independent noisy recovery comparison

[recovery.json](recovery.json) stores rational certificates alongside an independently formulated HiGHS linear program using two nonnegative discrete spectra with common possible data. For shifts 1, 2, 3, 9 take relative errors 0.0001, 0.02, 0.0002, 0.0001, known mass and target shift 4. The third row estimates total mass from shifts 1, 3, 5 at relative error 0.001. Continuous bounds are rounded out below. The nominal column shows the worst grid error including noise when using the full-band formula for noiseless measurements. The HiGHS value concerns the sampled spectrum only.

| Spectrum | Lower | Upper | HiGHS | Grid points | Nominal |
|---|---:|---:|---:|---:|---:|
| [0,8] | .001013746 | .001014747 | .001013960 | 2,001 | .010617 |
| [0,1] and [5,8] | .000755691 | .000756692 | .000755899 | 4,002 | .010617 |
| [0,10], unknown mass | .113404662 | .113405663 | .113404855 | 2,001 | |

The tests also compare 18 random signed finite-support experiments to that external LP formulation. The exact implementation uses simplex pivots and interval subdivision. The reference uses floating optimization with a fixed discretization. Timings are included in the raw file for reproducibility. The problems have different sizes and no speed ranking is intended.

## Algebra and mechanics

[fields.py](fields.py) derives the Hamiltonian from the inertia tensors and the relative spin, with the angle represented by its half-angle tangent. Both the two-triangle example and the tilted spatial body pair give jet rank 805 and relation rank 482 out of 1,287 columns through degree 8 on the rotation quotient. The Hénon–Heiles example gives 870 and 495 out of 1,365 through degree 11. [The certificates](fields.json) record the point and prime. These finite tests do not imply the all-degree field theorem.

## Reproduction

Run from the source root with the optional environment in [requirements-comparisons.txt](../requirements-comparisons.txt) or install `.[comparisons]`. The first two scripts use the upstream packages' bundled data. The replay is offline once packages are installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.prediction
python -m benchmarks.conditional
python -m benchmarks.recovery
python -m benchmarks.fields
python -m unittest discover -s tests -v
```

Use `python -m benchmarks.prediction --quick` to omit the 34-state exact identification. To compare JSON, ignore timings and environment differences. Require identical rational decisions and check numerical tolerance at the scale of each reported metric. For package sources and dataset references see [provenance](../PROVENANCE.md).

# Reference comparisons

[All timings and measurements](results.json) come from `python -m benchmarks.run`. Inputs are deterministic synthetic models. Timings are seconds in one Linux x86-64 environment with CPython 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. BLAS thread limits were set to one. Times are wall-clock medians of three calls except explicitly single-run observations recorded in the JSON. Repetitions include the first call. Timing ratios depend on hardware and load. Scripts, parameter generation and independent references are in [run.py](run.py) and [reference.py](reference.py).

## Inverse data

| Moving vertices | Scalar moments | Highest order | Rational recovery |
|---:|---:|---:|---:|
| 63 | 125 | 11 | 0.0138 |
| 4,095 | 8,189 | 23 | 0.953 |
| 16,383 | 32,765 | 27 | 3.72 |

The known binary shape uses the minimal diagonal schedule. Exact generation is timed separately. All original masses and squared lengths were recovered. At 63 vertices the earlier boundary Krylov solver used a full symmetric block stream stored as 13,068 entries including order zero. Its 0.496 s also pays for inferring shape and replaying every supplied reading. Direct extraction from the full stream agreed with every diagonal observation. The larger systems use nonsquare mass ratios and the reference stream of ordinary rational cross moments is inapplicable.

For noncommuting 3 by 3 bonds on 4,095 vertices, the largest entry error in the recovered operator was 5.70 × 10⁻⁸, despite a forward residual of 3.97 × 10⁻¹⁵. Small residuals can conceal ill-conditioning. A smaller dense direct-power test is independent of the series recurrence.

| Moving vertices | Direct inversion | Least squares | Direct maximum relative mass error |
|---:|---:|---:|---:|
| 255 | 0.00060 | 0.159 | 6.08 × 10⁻¹² |
| 1,023 | 0.00551 | 2.68 | 1.39 × 10⁻¹¹ |
| 65,535 | 0.422 | outside comparison | 2.03 × 10⁻¹² |

At 255 and 1,023, a sparse SuperLU solve independently generated full responses at zero and 0.03. The root split, known to vanish, was set to zero after compression. The direct method takes the depth-first order and compressed readings, reconstructing shape and parameters. The reference is SciPy Levenberg–Marquardt with the true shape, conductances and observed masses given. It estimates only the hidden log masses from the same nonredundant shifted depths, starting at mass one. It uses dense Cholesky and the analytic derivative ∂G/∂log mᵢ = −s mᵢ G[:,i]G[i,:]. This is an oracle comparison with a generic nonlinear fit. No claim of optimality among sparse optimizers is intended. The 65,535 case uses the package's own forward recurrence and is a scalability round trip.

At 1,023 vertices, independent uniform relative errors bounded by 10⁻⁷ and 10⁻⁵ on nonroot shifted depths gave maximum relative mass errors of 0.0292% and 2.56%, respectively, for both methods. These are particular seeds. Interval radii cover the noise plus rounding slack. The maximum relative interval widths were 0.00717 and 0.716. All generated masses lay inside. A separate [unordered example](../examples/fieldwork.py) perturbs the raw matrices, withholds the response at 0.12 and compares against direct dense inversion.

## Certificates and single evaluations

A spine of c sensors has a different 16-vertex invisible limb at every site in the two candidates. Altering the final mass provides a negative control. The [local reduction](../docs/inverse.md) makes 2c−1 polynomial comparisons of degree at most 66 here. A single large hidden component can increase that degree.

| Masses | Sensors | All shifts, local | All shifts, Cayley–Hamilton | One shift, tree | One shift, SuperLU |
|---:|---:|---:|---:|---:|---:|
| 102 | 6 | 0.00731 | 1.94 | 0.000818 | 0.000364 |
| 8,704 | 512 | 0.922 | | 0.0820 | 0.00812 |
| 69,632 | 4,096 | 8.15 | | 0.692 | 0.0671 |

The original all-moment recurrence tests equality over the rationals. A single shift uses four load columns at s = 0.15. SuperLU uses a preassembled stiffness matrix, and timing includes factorization. Its largest discrepancy from tree substitution was below 2 × 10⁻¹⁵. The compiled sparse solve was faster at each size. It checks specific loads, while the polynomial test proves equality on every load and every shift. Blank cells indicate omitted large dense comparisons.

## Rigid equilibrium

The comparator uses uniform independent directions with the square root of the tridiagonal constraint determinant as an importance weight, as in the configuration weighting discussed by [Waters and Kim](https://doi.org/10.1103/PhysRevE.92.013308). It uses log weights and vectorizes over batches. Observe the mean squared consecutive cosine, computed on each chain. ESS here is the empirical inverse sum of squared normalized weights. It can be highly optimistic under severe weight concentration. It does not certify the variance of a particular observable.

| Rods | Dimension | Independent draws | Join seconds | Weighted proposals | Weighted seconds | Weight ESS |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2 | 512 | 0.120 | 8,192 | 0.0274 | 6,177 |
| 1,024 | 2 | 512 | 0.585 | 8,192 | 0.301 | 143 |
| 4,096 | 2 | 128 | 0.920 | 8,192 | 1.45 | 1.21 |
| 4,096 | 3 | 128 | 0.356 | 8,192 | 0.502 | 11.95 |
| 32,768 | 3 | 16 | 0.546 | 1,024 | 0.479 | 1.03 |

These time only the cosines for independent draws and include the observable for weighted proposals. The weight method can be preferable on short chains. At 48 rods the estimates were 0.47068 (independent standard error 0.00228) and 0.47305. At 4,096 planar rods the independent estimate was 0.47264 (0.000445). Jensen's inequality applied to the independent squared cosines in the tridiagonal determinant recurrence puts whole-chain diagonal rejection below 10⁻¹⁴⁰ in that instance. The join method used 2.94 trials per rod. The direct comparison concerns iid sampling and weighting. No MCMC mixing claims are made.

For 1,024 masses with hub mass 0.0001 and all other masses one, the estimated mean conditional acceptance from 512 mixture proposals was 0.99994 in 2D and 0.99990 in 3D. The [rational second moment calculation](../examples/fieldwork-results.json) bounds the mean trial counts by 1.00025 and 1.00040, respectively. For 255 equal masses on a binary tree in 3D observed acceptance was 0.6664. The star bound is shape-specific.

## Constraint projection

Each case projects a three-dimensional Gaussian velocity field to zero tangency residual using the same random normals and masses. Reference setup provides the sparse Jacobian and metric. Timings include formation of the system and factorization. The package returns the log determinant as well. The KKT solver explicitly orders the child block and its multiplier ahead of the parent, with dynamic pivoting disabled on these regular systems. In a pilot, default SuperLU ordering exhausted a 3.3 GB address-space limit at the largest hub. The tree-aware ordering completed all cases. The explicit sparse Schur matrix on that hub would contain over a billion entries and is omitted.

| Shape | Size | Package | Sparse KKT | Sparse Schur | Banded |
|---|---:|---:|---:|---:|---:|
| Hub | 1,024 | 0.00163 | 0.00354 | 0.109 | |
| Binary | 16,383 | 0.0229 | 0.0691 | 0.0159 | |
| Hub | 32,768 | 0.0427 | 0.110 | | |
| Chain | 16,384 | 0.00202 | 0.0578 | 0.0103 | 0.00151 |

SciPy's specialized banded solve wins on the chain and sparse Schur wins on the binary tree. At high degree the joint blocks avoid a dense constraint clique. The maximum absolute discrepancy over all projections was below 3 × 10⁻¹⁴. The trajectory example separately reports constraint, energy and reversal errors. Projections alone give no stability guarantee over long integrations.

## Adaptive particle comparison

Run `python -m benchmarks.particles` for the [individual replicates](particles.json). A bootstrap particle filter uses the independent cosine law as transition. Its state is the tridiagonal pivot p, initially one. Update p to 1−βt²/p and multiply the weight by √p. Normalize and resample by stratified uniforms whenever ESS falls below half the particle count, except at the last step. This is an application of [adaptive sequential Monte Carlo](https://arxiv.org/abs/1203.0464) with [stratified resampling](https://arxiv.org/abs/cs/0507025). Both follow directly from the factorization of the determinant into pivots.

For each of twelve repetitions the particle count was rounded to match the independent run's number of generated joining cosines, using a separate seed. These power-of-two lengths require no padding. The filter tracks running sums and the surviving first-joint ancestor labels. It only estimates the two statistics, while the join sampler returns whole independent cosine arrays. The timer covers the independent draws before computing statistics and the entire particle estimate. Equal angular work does not mean equal time. Reported standard deviations are across runs, with no claim about true bias.

| Rods and dimension | Method | Median seconds | SD of full-chain mean | SD of first eight joints' mean |
|---|---|---:|---:|---:|
| 128, 2D | Independent, 256 draws | 0.0661 | 0.00203 | 0.00764 |
| 128, 2D | Adaptive particles | 0.00428 | 0.00320 | 0.00712 |
| 4,096, 2D | Independent, 128 draws | 1.11 | 0.000574 | 0.00710 |
| 4,096, 2D | Adaptive particles | 0.107 | 0.00122 | 0.0293 |
| 4,096, 3D | Independent, 128 draws | 0.393 | 0.000373 | 0.00847 |
| 4,096, 3D | Adaptive particles | 0.0684 | 0.000845 | 0.0183 |

For the long planar chains the median final weight ESS was 282 but the median number of distinct first-joint ancestors was 20. The filter was faster for the scalar estimates. Independent draws preserve separate histories for subsequent dynamics and reduce the sensitivity of early-joint statistics to repeated resampling.

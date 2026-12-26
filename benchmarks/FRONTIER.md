# Identification, uncertainty and dynamics

[Reproduction commands](../docs/reproduce.md) cover the three schedules, the solver comparison and a short check. Each run is synthetic. The scripts fix the random seeds and check identities before writing JSON. Times are single runs on a shared x86-64 Linux worker with one BLAS thread. They are indicative costs.

## How much is known after 20 solves?

[The experiment](frontier.py) constructs 65,536 diagonal states and five signed inputs. The first two runs have 64 eigenvalues, each repeated 1,024 times. The third has 256 eigenvalues of multiplicity 256. The residues have full rank five. The observable dimensions are thus 320 and 1,280. Repetitions make it possible to generate measurements rationally by aggregating only equal eigenvalues. The estimators receive no pole list. At each prescribed fresh shift, the largest diagonal uncertainty determines the next channel. The test shifts are 0, 2, 9, 45, 145 and 1,200. We revised the focused schedule after inspecting the wide run. These comparisons are exploratory. Test responses were excluded from the measurement transcripts.

The reference uses QR on the same twenty full solution vectors, projects the original operator and inputs onto the resulting subspace and evaluates the reduced Galerkin model. It has access to the state vectors and operator. Linkage Lab receives the normalization, spectral band, output column and squared state norm for each solve. It computes rational lower and upper matrices compatible with the observations. Each endpoint is realized by one fixed system of order 25 throughout the shift range. The midpoint is optimal in worst-case spectral norm at each test shift since both endpoints are attainable. For each shift divide all norms by the spectral norm of the true response, then take the maximum over the six shifts. The radius is half the norm of the interval width, displayed in floating arithmetic.

| Run | Observable | Relative radius | Midpoint error | Galerkin error |
|---|---:|---:|---:|---:|
| [Focused](frontier.json) | 320 | 0.03949 | 0.02213 | 0.02128 |
| [Wide](wide.json) | 320 | 0.20798 | 0.11945 | 0.10555 |
| [Large](large.json) | 1,280 | 0.26857 | 0.16625 | 0.11150 |

The numerical projection was faster and more accurate on the final twenty-column comparisons. The bounds quantify uncertainty across **all** compatible symmetric models in the given band. The largest remaining relative radius was at zero in every run. The identification theorem optimizes the number of independent solves to full identification for interior spectra. Shift choice still matters for partial data.

| Seconds | Earlier channel choices | Rational fit and six intervals | QR projection and six predictions | Compile soft model | 10,001 compiled predictions |
|---|---:|---:|---:|---:|---:|
| Focused | 3.477 | 1.910 | 0.193 | 0.776 | 0.00182 |
| Wide | 15.885 | 7.599 | 0.069 | 1.182 | 0.00370 |
| Large | 53.437 | 30.814 | 0.126 | 6.069 | 0.00514 |

The timing excludes measurement generation. The adaptive design column counts the successive fits and choices before the final fit. Compilation includes the integer congruence, floating conversion and diagonalization. Validation compares the compiled model with its own rational response at the six test shifts. The JSON also gives checkpoints at 5, 10 and 15 solves, and records a separate identification experiment on a four-input system with 32 distinct active poles. The algorithm stops precisely after 32 probes and reproduces the entire response matrix at shift 421 over the rationals.

## Partial, rounded data

[The experiment](../examples/noisy.py) hides entries and rounds sixteen remaining observations of a two-input, 24-mode system. The target is the difference of two quadratic forms at shifts 1 and 3. Its generating value is 0.1747082995 to ten decimal places. Clarabel gives a rationally verified enclosure inside [0.174099, 0.175256] and SCS gives one inside [0.174098, 0.175256]. These are outer bounds. Both sets of [dual certificates](../examples/noisy-results.json) replay using the core installation. Solver termination tolerances are absent from the verifier.

## Independent Cartesian dynamics

The focused run has 49 degrees of freedom and 131 bar constraints. At time 2 the closed form differed from DOP853 on the Cartesian acceleration equations by $6.74\cdot10^{-13}$ in maximum absolute position or velocity entry. RATTLE errors were 0.000692, 0.000173 and 0.0000432 at 32, 64 and 128 steps. A larger example has 3,585 moving joints and 4,612 degrees of freedom. The free evaluation at time 100 took 0.097 seconds. The round-trip error was $7.13\cdot10^{-14}$. This last check concerns reversibility. Only the smaller example was integrated independently. [Regression tests](../tests/test_hinges.py) also compare anisotropic motion under load and check the frame symmetry.

## Signed records and dense Gram sections

With n=512 binary leaves the amplitude at Hamming weight i is $3^i-2^n$. Each of the powers 2, 4 and 6 is tested against the independent sum $\sum_i\binom ni(3^i-2^n)^p$ and its one-bit conditional version. The normalizers have 1,701, 3,256 and 4,871 bits. The computation returns every marginal and eight independent draws for each power, with eight proposals. The highest symmetric widths here are only 2, 3 and 4. [Small exhaustive tests](../tests/test_powers.py) use nonsymmetric inputs and include odd powers and different hierarchies.

The [finite variance tests](../tests/test_complete.py) compare both coefficients with full normal-space contractions on eight complete geometries. The missing-edge calculation is compared with direct projection onto an explicit tangent matrix. A separate factored classification counts all $3^{100}$ complex components of a family of equal four-bars.

[Hierarchical precision examples](../examples/deletions-results.json) use exact elimination along a column flag with 1, 2, 4, 8 and 16 pairs per group. At 99 vertices, 1,128 missing pairs split into three solves of size 376. The computed squared projection is 95.35% of the available squared norm. This ratio concerns the limiting projection at fixed size. The asymptotic variance statement in the mathematical analysis requires a growing sequence of graphs.

## Right hand sides for a mixed input basis

Run `python -m examples.probes` with the fast dependencies to reproduce [the integer and rational checks](../examples/probes-results.json). A 16-mode operator has one cyclic input supported on 13 modes and three additional one-mode inputs. An invertible mixing hides these axes. The block Krylov index is 13 because its span at depth j has dimension $3+\min(j,13)$ for j positive. Reconstruction from 26 full readings consumes 104 right hand sides. The slope-free directional method uses 29 solves and infers every missing slope exactly. The adaptive real method with one slope per probe uses 16 solves. The Hermitian method uses 16 complex solves on the imaginary axis. These are counts of the respective measurements. They carry different data and computational costs. Each answer is checked against direct evaluation at a new frequency. The example gives the four methods the input Gram and spectral interval only, plus their own readings.

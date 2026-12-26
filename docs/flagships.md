# Reproducing the research cases

Install the comparison dependencies and run from the source directory with one BLAS thread.

```sh
python -m pip install -r requirements-benchmark.txt
python -m pip install .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.flagships > flagships.json
python -m benchmarks.advances > advances.json
python -m benchmarks.paths > paths.json
python -m benchmarks.topology > topology.json
```

The benchmarks also accept `--quick`. The [case script](../examples/flagships.py) gives every initialization, step count, parameter list and tolerance. Compare the [recorded results](../examples/flagships-results.json). Each test checks a stated computation on a mathematical object from the corresponding paper. A finite orbit cannot test the quantifiers in an integrability theorem.

## Seven papers

| Object | Calculation and control |
|---|---|
| 01. Odd planar pendulum | For the negative exponential coefficient with $S(x)=x^2(3+5x)$, the five jet columns give rational pivots $3,6,-2,486,6$. This finite specialization checks the rank calculation. On nine unequal rods with gravity, after 160 steps the Gram and tree states differ in Gram entries by at most $1.55\times 10^{-11}$ and an independent incidence solve agrees in velocity to $1.34\times10^{-15}$. A central difference checks transport of a common rotation. |
| 02. Open rods and arrays | Evolve the coupled pair with diagonal entries 4 and 3 and cross term 1.25 in dimensions 3, 4 and 11. Angular errors stay below $6\times10^{-15}$ after 600 steps. For a ten-axis box the parity mass pattern on 1,024 vertices gives zero off-diagonal edges. Increasing one mass gives all 45. |
| 03. Closed chains | Reverse a five-bar linkage with ground length 2.2 after 240 steps. The return error is below $4.3\times10^{-15}$. For two unit four-bars sharing an edge, masses $(2,1,3,6,5,10)$ give one exception among nine components. Changing 10 to 11 removes it. A trajectory on the parallel component tests both parallelogram identities. |
| 04. Grounded surfaces | Use the four incidence lists on 5, 7, 9 and 8 vertices from the short-bar construction, with two or three pins. Check two-tree witnesses, continue in scaled null coordinates and compare two loop integrals per graph with the predicted first residues. At the three positive parameters 0.02, 0.01 and 0.005 we retain both relative errors. All eight final errors are below 0.000453. Subtract a total derivative analytically before scaling. These are complex chart calculations on the basis constraints. |
| 05. Spatial hinge | Two triangles have unit outer and shared radii with dot products $1/2$ and 0 at the shared direction. Continue around $\pi/6-1$ twice. One circuit exchanges the sign of the transverse position. As hinge mass falls from 0.004 to 0.0005 the two-turn position discrepancy falls from 0.02155 to about 0.00272. For the separate right-angle case the code takes 500 successive Laurent brackets with scalar normalizations. |
| 06. Gram comparison | Compare direct Gaussian fluctuations, a contraction over the normal space and the closed mass formula. For $N=32,k=32768$ the two coefficient calculations give $v=1.3321090769$. The empirical variance of 2,000 Gaussian statistics is 1.27595. The raw file also gives dimension estimates from 96 independent states on each smaller tree. |
| 07. Discrete spectra and inverse data | Compare the nine-vertex isospectral pair. Verify fork periods 12 and 15 and enclose the Lehmer multiplier between 1.17628 and 1.17629 by rational inertia. In two trees of 2,193 moving vertices with 145 marked vertices, 289 polynomial identities of cross degree at most 66 certify equality. A single mass change produces a coefficient witness of inequality. Reconstruct each sixteen-vertex limb from boundary data and certify the marked responses again. Three indices out of $14!$ realizations of a cyclic measure have residuals below $10^{-14}$. |

The 128 attachment sites in the last experiment give $2^{128}$ choices by the substitution argument in paper 07. The experiment compares the two extremes and a changed-mass control. It does not enumerate that family. The step with the slalom polynomial is the unit drift then kick with fixed centre tensions. The other simulations use constrained dynamics. The all-parameter classifications in 01–03, the generic planar result in 04, and the generic mass result at prescribed lengths in 05 have distinct hypotheses.

## Computational comparisons

The [algorithm guide](algorithms.md) and [signed contractions guide](contractions.md) specify what the outputs mean. The [comparison script](../benchmarks/advances.py) and [raw run](../benchmarks/advances.json) include setup, seeds, timing lists, exact checks and tolerances. Timings below are wall seconds on a shared Linux worker, CPython 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Other computations shared the worker. Repeated measurements use medians. Individual draw batches and word calculations are single runs. No timing assertion is in the tests.

| Calculation | Measured result | Reference |
|---|---|---|
| Subdivide a 1,023-edge binary tree with mass $10^{-6}$ on the new vertices | 128 planar configurations of 2,046 rods. Setup 0.71 s, draws 1.42 s, 344,345 local trials. | The determinant mixture has mean trials per configuration above $4.65\times10^{45}$ by the analytic bound below. We ran 64 proposals and recorded the conditional probabilities. Dense elimination and the two local routes agree on the first log determinant within $3.17\times10^{-10}$. |
| Recover all masses and resistances on a clamped path from $2d+1$ readings | 24 edges in 0.00366 s, 256 in 0.453 s. The largest input denominator has 2,877 bits. | The [previous interpolation](../benchmarks/interpolation.py) used repeated rational elimination and took 20.70 s for 24 edges. Both recover the same ordered parameters. The baseline stops at 24. |
| Check the unit spectral threshold of a 65,535-mass weighted binary tree | All 65,535 pairs are elliptic. One rational test took 0.578 s. | ARPACK via SciPy `eigsh` found largest squared frequency 2.4633469534 in 5.08 s. Two extra rational queries on either side bracket it within $10^{-8}$ of the numerical estimate. These tasks have different outputs. |
| Two hidden states, 160 binary observations, common kernels, initial difference $10^{-40}(1,-1)$ | Total variation lies in $[7.5561,8.3004]\times10^{-42}$. At most 61 rows per suffix, 14 proposals for 12 draws. | Direct enumeration at 12 and 18 symbols falls in the certified intervals. The decimal endpoints here are rounded outward. The general different-kernel comparison uses a direct sum. |
| Two initial states of a branching hidden model with correlated sibling transitions | For 128 binary leaves the distance lies in $[0.02906,0.03040]$. At most 49 retained rows, 0.283 s setup and 2.49 s for a draw. | Enumeration through 16 leaves checks the result. It is faster at eight leaves. |
| Latent trees disagreeing on 32 quartet splits | The largest joint rank is four. The distance lies in $[0.95305,0.95997]$. Three samples used four proposals. | A separate symmetry calculation gives 0.9536010943 and takes 0.0022 s against 1.18 s for the general calculation. See [script](../benchmarks/topology.py) and [record](../benchmarks/topology.json). |

For the planar mass experiment let $m$ be the old edge count and $\mu=10^6$ the inverse subdivision mass. Assigning each pair to its new vertex gives $\mathbb E D\ge(\mu^2/2)^m$. The block determinant inequality bounds $D$ above by the product of the pair determinants, each at most $\mu^2\sin^2\theta+2\mu+1$. The independent angles have mean absolute sine $2/\pi$. The global mixture acceptance therefore satisfies

$$\frac{\mathbb E\sqrt D}{\sqrt{\mathbb E D}}\le
 \left[\sqrt 2\left(2/\pi+\sqrt{2/\mu+1/\mu^2}\right)\right]^m.$$

The lower bound on global trials follows by reciprocation. It is neither a measured runtime ratio nor a lower bound on other equilibrium algorithms. For the quartets, the reference uses the fact that the single-quartet log likelihood ratio takes three equally spaced values. Integer convolution gives its law on the product. This shortcut depends on that symmetry. All datasets in these experiments are constructed from the stated mathematical models.

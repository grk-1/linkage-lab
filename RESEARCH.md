# Reproducible experiments and numerical details

From a source checkout run

```sh
python -m examples.study
python -m unittest discover -s tests -v
```

The study writes one JSON record. Compare [the reference run](examples/study-results.json) by tolerances. BLAS implementations, versions and CPUs can change the final digits and the accept/reject path. The tests use independent calculations where feasible.

| Calculation | What to check |
|---|---|
| 48 masses | The same mode list and root weights on a prescribed binary tree and a tree addressed directly by index. The largest eigenvalue-relative or marked-coordinate absolute discrepancy was below 1.3 × 10⁻¹⁴. The specified five sensors leave 263,363,788,800 alternatives for generic weights. The minimum layout uses 13 sensors including the first mass. |
| 64 masses | Replacing one invisible branch preserves every coefficient of the polynomial and all four-sensor responses. Comparison uses 128 rational moment matrices. |
| 100 joints | The verifier accepts a decomposition of 194 independent bars into two trees of 97 edges. The maximum exponent on a squared length is 385. These are symbolic powers. Evaluating all powers at a tiny parameter would underflow. |
| 18 moving masses and 36 bars | The trajectory starts away from a rotating equilibrium. For 2,000 steps of size 0.002, the peak energy and log determinant discrepancies were below 10⁻⁷ and 5 × 10⁻¹³. After 2,000 backward steps the maximum entry error was below 4 × 10⁻¹³. |
| Independent Liouville draws | The star has 12 rods and a light central mass. At each of four dimensions the script takes 500 independent accepted states. The mean of kD/d at k = 10,000,000 was about 0.999. Here d = 299. |

## Reconstruct an experiment

```python
from linkage_lab import moments, reconstruct, terminals, compare

sensor_set = [1,4,5,7,8]
model = dict(parents=[0,1,1,2,2,3,6,6], masses=[1,4,9,16,25,36,49,64],
             sensors=sensor_set)
report = reconstruct(moments(15, **model))
assert report["masses"][:5] == ["1","16","25","49","64"]
only_leaves = dict(model, sensors=sensor_set[1:])
possible = terminals(moments(15, **only_leaves), n=8)
assert all(m["masses"][m["first"]] == "1" for m in possible["solutions"])
assert compare(model, dict(model, masses=[4*m for m in model["masses"]], theta=4))["equal"]
```

Each exact comparison streams sparse products for C = M⁻¹Dᵀ diag(θ/l²)D. The measured entry at order j equals (Cʲ)ₐᵦ times √(mₐ/mᵦ). Its signed square retains the sign and is rational. The unsquared difference between models is a matrix coefficient of powers of their direct sum, so Cayley–Hamilton proves equality for every order once orders 0 through n₁ + n₂ − 1 agree. Computing those products requires O((n₁+n₂)²s) rational operations for s measured vertices. Bit lengths can grow rapidly. Use quoted rational strings.

## Generic inversion from marked spectral rows

```python
import numpy as np
from linkage_lab import synthesize, design

p = [0,1,1,2,2,3,6,6]
D = np.eye(len(p))
for i,j in enumerate(p):
    if j:
        D[i,j-1] = -1
B = D * np.linspace(.75,1.45,8)[:,None] * np.linspace(.9,1.6,8)
lam, rows = np.linalg.eigh(B.T@B)
rows *= np.sign(rows[0])
S = design(p)["minimum_generic_sensors"]
answer = synthesize(lam, rows[0]**2, marked=rows[np.array(S[1:])-1])
assert answer["count"] == 1
```

The eigenbasis uses the positive first-mass row. Compression to its orthogonal complement splits into child spectra. With generic weights the support of each additional marked row after compression is precisely the part containing that mark. Equal supports are treated as one part, disjoint supports as different parts. Untouched poles admit every set partition. A part with b poles admits (b−1)! recursive choices, so assigning a cyclic order to each part gives a permutation. The code uses factorial digits and this bijection to select one solution without traversing the full list. Dense diagonalizations cost at most O(n⁴) arithmetic in the worst chain of recursive calls. Floating point support decisions can fail for small spectral gaps or tiny components. A small round-trip residual certifies numerical agreement at the specified tolerance only. Use the exact moment APIs on rational data.

## Equilibrium and sampling

The full rank centre problem maximizes log det G under linear equalities. In its dual let B be the **vertex by edge** grounded incidence matrix and put D(c) = B diag(c) Bᵀ. This B differs from the weighted incidence matrix in the inverse problem. For t > 0 and D(c) positive definite, the reduced dual objective up to constants is

\[
 c^\top l^2+2tE-\log\det D(c)-N\log t + t^2g^2m^\top D(c)^{-1}m.
\]

This follows by setting the inverse velocity block to tM, the position block of the inverse to D(c), its vertical cross term to tgm and eliminating the vertical diagonal by the unit constraint. Put P = D(c)⁻¹ and w = −tgPm. The gradient in c consists of the squared-length residuals l² − diag(Bᵀ(P+wwᵀ)B), and the last derivative is 2(E−gmᵀw)−N/t. Their vanishing gives a positive definite feasible state satisfying the stationarity equations of the strictly concave primal. The algorithm uses a dense damped Newton iteration, with an edge-count-sized solve. It allows signed tensions. A failed line search or an ill-conditioned solve gives no infeasibility certificate.

For field-free trees the position measure in rod directions is the product of uniform spheres weighted by the square root of the determinant of the constraint-gradient Gram matrix. Its diagonal is constant. Hadamard's inequality therefore gives a rejection sampler. An accepted state receives an independent Gaussian tangent velocity rescaled to the kinetic sphere in the mass metric. Orthogonalizing the independent ambient Gaussian columns as they arrive reduces the computation to 2N+1 rows, with the ambient dimension entering in chi variables. Each proposal uses dense O(N³) work and O(N²) memory. The acceptance probability is at least the product over j = 1,…,N−1 of 1−j/k. At high dimensions the sampler needs close to one proposal per sample. Set a larger attempt limit at smaller k if required. Pass an integer seed once to `np.random.default_rng` and share the resulting generator for a stream. Repeatedly passing the same integer seed to `liouville` regenerates the same draw.


## Certified sensor placement for unit trees

Mark the first mass and all vertices with descendant size above `cutoff`. Cutting the edges between these vertices leaves grounded pieces. A competitor reveals their same adjacency from first moments, the first mass by its inverse diagonal, and the owner of every other mark by distances to the separating set. The difference between the joint operator and the direct sum of piece operators is supported on marked axes. The resolvent identity therefore recovers each local response, while the determinant lemma recovers the product of the piece polynomials. The negative derivative of the local root resolvent at zero is the size of the piece, because the inverse applied to its root is all ones. Every combination of local replacements with the same product and marked responses is feasible.

For each piece within the enumeration bound B, `unit.py` generates rooted shapes by multisets of children. It compares the resolvents of A at the negative integer −s, with s a power of two above 9ᴮ. The coefficients of det(A+sI) are nonnegative and sum to at most 3ᴮ by the arithmetic-geometric mean at one. Off-diagonal adjugate entries are the minors remaining after the unique path has been removed, so their coefficients are nonnegative. The norm of (A+I)⁻¹ is at most one, giving the same bound on the sum. Integer cross products carry no digits, and equality proves the whole rational identity. The root value eliminates most shapes before the recursion matches marks injectively. A 16-mass input enumerates 235,381 rooted shapes of that order.

Let h be the sum of sizes over the distinct shapes in all local comparisons. Use as coordinates the traces of powers 1 through h, recovered by Newton identities. Their changes encode all multiplicity changes on the union of spectra by an invertible Vandermonde submatrix at distinct positive eigenvalues. The code chooses markings for which one common real linear functional is strictly positive on every surviving shape change. It branches over local choices and solves the inequalities by rational Fourier–Motzkin elimination, returning integer coefficients in `score`. This condition rules out any combination preserving the product. Repeated copies of a piece can use the same least expensive marking for a fixed functional. Pieces larger than B use every vertex. The running time is linear in total size for fixed cutoffs, with potentially very large constants. The implementation uses the observed piece counts. The proof of asymptotic optimality for the uniform unlabelled ensemble requires taking sufficiently large cutoffs for the desired error. A fixed small bound gives an identifying layout for every input, with no claim of global minimality.

The study joins 256 pieces along a path of their roots. Each is one of two interchangeable 16-mass trees. There are 2²⁵⁶ possible rooted shapes if only the separating vertices are measured. Each change preserves the marked resolvent and polynomial, and the piece at each successive depth can be read off from the unique child subtree of size at least 16 whenever one exists. The solver places 512 sensors on the 4,096 masses. Given these 256 compulsory roots this is optimal since each piece needs an additional mark to prevent its own substitution.

## Estimation from the velocity block

The trailing Cholesky block computes the Schur complement after removing the vertical and positions. In the Liouville law, given the preceding blocks this complement in mass coordinates is a fixed-trace Gaussian Gram matrix with m = k−N−1 rows. This follows from the power (k−2N−2)/2 of its determinant in the density. After diagonal normalization all mass and energy factors cancel. The correlations are inner products of independent uniform directions in m dimensions. Their squares have mean 1/m and second moment 3/(m(m+2)). Distinct pairs give uncorrelated squares by conditioning on a common direction. The average R over b independent draws and all N(N−1)/2 pairs has relative variance at most 4/(bN(N−1)). The confidence set inverts |mR−1| ≤ √(4/(αbN(N−1))) and intersects with m ≥ N. The study estimated k as 50.29, 498.88, 50,188 and 10,038,025 at the four settings, using 500 independent states each.


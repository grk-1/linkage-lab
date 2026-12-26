# Inverse problems and response certificates

All new scalar inverse routines use one-based moving labels and a zero pivot. A **planted** tree has a single child a at the pivot. A terminal or leaf has no children. The root of the moving tree is a. Incoming edge data for vertex v occupy row v−1. Sensor order is part of the experiment. Array indices in a sensor block start at zero. The earlier `reconstruct` and `terminals` output conventions are described in [the guide](../GUIDE.md).

Let M be the diagonal mass matrix, r the vector of squared lengths divided by θ, D the incidence matrix with the pivot column removed and K = Dᵀ diag(1/r) D. We measure

$$A=M^{-1/2}KM^{-1/2},\qquad R(s)=(A+sI)^{-1}.$$

A positive s is a real resolvent shift. For the equation p″ = −Ap it corresponds to a Laplace parameter √s. To convert a displacement compliance (K+sM)⁻¹ to R, multiply both indices by square roots of the corresponding sensor masses. The model concerns a linear response. Raw readings from nonlinear motion require a separate observation model.

Unless requested otherwise, each scalar inverse returns rational strings. Use integers or strings such as `"7/9"`. Binary floats become their binary rational values. Masses are determined up to common scale. To multiply masses by c at fixed θ divide squared lengths by c. When energy E is given, θ = 2E/n. One can infer n with θ = 1 and multiply the resulting squared lengths by the final θ.

## Known shape, one sensor per reading

`moment_plan(parents)` gives the terminal order and required positive moment orders. For leaf i the row starts with (A)ᵢᵢ and ends at the requested (Aᵈ)ᵢᵢ. Each parent chooses a continuation from its nearest descendant leaf with label order breaking ties. The root requires one moment. The continuing child takes its parent's order plus two and each other child takes two. Thus the row lengths sum to 2n−1. These are all the free scalar parameters. A continuous map into fewer coordinates cannot identify them throughout an open set by invariance of domain.

```python
import linkage_lab as ll

p = [0, 1, 1, 2, 2, 3, 3]
plan = ll.moment_plan(p)
shape = ll.distance_tree(plan["depths"], plan["distances"])
assert len(shape["parents"]) == len(p)
d = ll.leaf_moments(p, squared_lengths=[1, 1, 2, 1, 2, 2, 3])
a = ll.recover_diagonal(p, d, physical=False)
assert a["squared_entries"][0] == "0"
```

For an unknown tree with a depth-first ordering, the first nonzero cross moment gives graph distance. `distance_tree(depths, distances)` uses root-to-tip distances and distances of successive tips. This adds information to the known-shape problem. The order assumption cannot be inferred from just those pairs.

`leaf_moments` computes the measurements directly by subtree series. `recover_diagonal` reads them. At each vertex v write Gᵥ for the diagonal block of (I−zA)⁻¹ and Tᵥ for its inverse **on the descendant subtree** (invert the subtree's diagonal resolvent block). If the parent bond is −Bᵥ then

$$T_v G_v T_v-T_v=z^2B_v G_p B_v.$$

The first moment gives the diagonal. The second minus its square and the squared child bonds gives Bᵥ². Divide out both factors and drop two orders. Scalar inversion uses squared bonds throughout. `physical=False` admits indefinite operators. For a positive operator elimination gives pivots qᵥ. With mₐ = 1, mᵥ = mₚBᵥ²/qᵥ² and the conductance is mᵥqᵥ.

The routines use O(nr²) arithmetic for maximum order r. A long path can be expensive, and rational coefficients can grow. `exact=False` switches to binary64. Moment inversion amplifies high-order errors. Fit residuals alone cannot certify the parameters.

## Anisotropic networks

```python
import numpy as np
import linkage_lab as ll
p = [0, 1, 1, 2, 2]
a = np.tile(np.eye(2), (5, 1, 1))
b = a * .25
b[0] = 0
b[2] = [[.25, .08], [.08, .35]]
data = ll.block_moments(p, a, b)
fit = ll.recover_blocks(p, data)
np.testing.assert_allclose(fit["bonds"], b, atol=1e-10)
```

Arrays have shape (n,b,b). Each diagonal is real symmetric, and each off-diagonal is the negative of a symmetric positive definite matrix in the recorded coordinates. The root bond is a zero placeholder. Leaf rows have shape (orders,b,b). The unique positive square root fixes the matrix on each edge. The number of independent measurements is (2n−1)b(b+1)/2. General changes of sensor frames may violate the bond assumption. `check=True` regenerates the data in floating point. The reported residual is the largest rowwise maximum entry error divided by the larger of one and that row's largest absolute input entry.

## Static data and a second shifted response

Use a **reduced** tree, with at least two masses and at least two children at each hidden vertex. The root may have one child. Give the root first and all terminals after it. At both shifts form

$$z_i=R_{ia}/R_{aa},\quad H_{ij}=R_{ij}/(z_i z_j)-R_{aa}.$$

`channels(parents, shift, ...)` computes Rₐₐ(0), leaf z²(0), the static H diagonal, static and shifted H for adjacent terminal pairs in depth-first order. `compress_response(static, shifted, shift)` extracts the same channels from two dense blocks in that order. The root row alone with the chosen terminal entries suffices. For a known tree one may omit duplicates and root splits mathematically. The implementation accepts all adjacent splits.

```python
import linkage_lab as ll
p = [0, 1, 1, 2, 2, 3, 3]
d = ll.channels(p, "1/4", masses=[1, 3, 4, 1, 2, 2, 1])
fit = ll.recover_shift(**d)
assert fit["masses"][1:3] == ["3", "4"]
u = ll.channels(p, .25, exact=False)
box = ll.enclose_shift(p, **u, atol=1e-8, rtol=1e-7)
assert box["positive_lower_bounds"]
```

Static H gives shared path resistances. At the second shift let y be the root column of (K+sM)⁻¹ scaled to value one at the root. The new edge lengths are rᵥ/(yₚ yᵥ), by diagonal congruence of the pencil. Recover y at branch vertices successively and at each leaf by its known mass. Current balance recovers the hidden masses. Two compressed observations cost linear arithmetic. When supplied, `parents` fixes the shape and vertex order. Equality of repeated depths is enforced. Rounded data may split a repeated branch or put a small nonzero number at the root.

For unordered measurements use `infer_reduced(static, shifted, shift, atol=..., shifted_atol=...)`. Dense Prim search followed by decreasing similarity merges takes O(l²) time and space for l terminals. Tolerances are absolute after normalization. At static error at most ε, every cluster is separated from outside pairs if nonground edge resistances exceed 4ε. Repeated merges at its true height differ by at most 2ε and consecutive true levels on a path by more than 2ε. The procedure contracts the former, averages over pairs and returns sensor labels in the original observation order. A wrong shape is possible when the separation condition fails. The error bounds apply to the transformed data, including measurement and arithmetic error. The routine does not estimate those bounds. See [the shuffled experiment](../examples/fieldwork.py).

`enclose_shift` takes a fixed shape and compressed central readings. Each channel x has radius `atol + rtol * abs(x)`. The shift and θ are known. Binary64 endpoints round outwards after each operation assuming correctly rounded IEEE arithmetic and gradual underflow. Repeated branch intervals are intersected. Nonpositive divisors stop the calculation. A returned interval encloses every compatible solution. It need not contain a jointly feasible point. A wide or negative lower endpoint warns of lost information.

## Hidden paths without a size bound

```python
import linkage_lab as ll
p = [0, 1, 2, 3, 4, 4, 4, 5, 5, 7, 9, 8, 12, 13, 7]
data = ll.sweep(p, range(9))
fit = ll.recover_sweep(**data)
assert sum(fit["path_sizes"]) + 1 == len(p)
```

For a single terminal and the first mass, see [the sharp path count](paths.md). Use distinct nonnegative rational shifts beginning at zero. Each row of `ratios` holds z² at the leaves, `tips` the H diagonal and `joins` consecutive H entries. `root` lists Rₐₐ. Use a depth-first order consistently. `sweep` produces the same format for a known tree. A segment between retained vertices contains d edges, counting subdivisions. For maximum D, 2D+1 shifts suffice without knowing D. If a bound on all alternatives is known, pass `max_edges=D` and use 2D readings. Failure with a short prefix may require more shifts.

At a lower segment end v, ground the upper end u. The diagonal compliance equals yᵥ² times the difference in H depths. Remove the known descendant load from its reciprocal and invert. This is a positive d-pole Stieltjes transform of a clamped chain. Rational interpolation and continued fraction expansion recover it. To exclude larger alternatives use the square of the polynomial vanishing at the fitted poles' positive spectral parameters. Divide by the product of the 2d+1 shifted denominators. Partial fractions make the integral known, and positivity forces its support. The code checks all voltages and regenerates all observations. The implementation uses [paired divided differences](algorithms.md) with rational replay. An unrestricted terminal segment uses its known mass and needs only 2d readings. Treat noisy readings separately.

## Arbitrary marks and hidden modes

`certify(left, right)` eliminates all vertices except marks and branch points on their spanning forest. With P the resulting Schur complement, it compares marked diagonals and Pᵢⱼ²/(PᵢᵢPⱼⱼ) for every reduced edge by polynomial cross multiplication. For a row-scaled pencil the numerator is a directed product. The sign of the coupling is fixed. Correlations of the inverse multiply along paths. Their negative logarithms recover the reduced tree and all edge distances, so equality of the observed responses leaves precisely a diagonal congruence equal to one on marks. This proves necessity and sufficiency. Hidden components with no sensor are invisible. The complete spectrum may differ.

A failed test names the first mismatched shape record or local polynomial identity. Vertices in the record are zero-based in reduced preorder starting at the first mark of each component, siblings sorted by their least sensor index. Hexadecimal integers preserve large coefficients. `verify_certificate` recomputes the tests from both models. It is a deterministic replay. For a first differing time moment use the independent `compare` algorithm. Cost depends on removed components and the number of them touching one vertex. One marked path of great length may produce a single high-degree identity.

`response_matrix(model, shift, loads)` applies a marked resolvent to loads of shape (marks,) or (marks,rhs) using tree elimination in floating point. The same model dictionary accepts parents, sensors, masses, squared_lengths and theta. This solves one numerical experiment and can test a held-out shift.

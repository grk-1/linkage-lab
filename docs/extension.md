# Rotating frames, Gram sections and power sums

## A tree of rotating bodies

`HingeTree` uses local rotations at nested shared faces. Local frame i has size n and a positive radial second moment vector d. Each child rotates in the same last q coordinates, with q strictly smaller than n. Take q=0 at a leaf. The parent owns the first r=n−q directions. Its last q coefficients coincide. Parents are zero based in topological order, starting with −1 at the root. A local body velocity is skew, with its last q by q block zero. The velocity of a joint includes the contributions of all its ancestors.

```python
from linkage_lab import HingeTree
import numpy as np

tree = HingeTree([-1, 0, 0], [[5, 3, 3, 3], [1]*3, [2]*3])
frames = [np.eye(n) for n in tree.sizes]
spins = []
for n in tree.sizes:
    w = np.zeros((n,n))
    w[0,1], w[1,0] = .2, -.2
    spins.append(w)
a = tree.state(frames, spins)
x, v = a.at(30).joints()
assert tree.dimension == 9 and a.at(30).residual() < 1.e-12
model = tree.cartesian()
assert abs(model.energy(x, v) - a.energy()) < 1.e-12
b = a.step(.01, lambda x: -x**3)
assert b.residual() < 1.e-12
```

Each charged pair i,j with i<r contributes $R_{ij}^2/[2(d_i+d_j)]$ to the kinetic energy. Here R is the body angular momentum. The omitted block equals the sum of the spatial momenta of the children expressed in their common parent frame. This is the momentum constraint for changing the unused frame. The contributions of a pair among the first r axes give plane rotations. For each i<r the entire interaction with the last q axes is a difference of two quadratic Casimirs, on i together with the tail and on the tail alone. They commute because the larger Casimir is invariant under the smaller group. Each factor acts by right multiplication of the frame and inverse conjugation of R, preserving the matching equations. When the charged pair sums at each vertex coincide, the same subtraction uses the whole frame. Then `at(t)` evaluates the free flow by at most two skew exponentials per vertex for either sign of t. Numerical errors come from floating arithmetic.

In general `step(h)` composes the pair and block flows in forward and reverse order with half time steps. Symmetry cancels the quadratic term in the logarithm of the map, giving a second-order method. `step(h, forces)` encloses this drift by two half kicks. The callback returns the negative gradient of a potential on the rows of x. The reverse tree traversal differentiates the frame product to pull the forces back to momenta. This is a cotangent translation by an exact one-form. Arbitrary nonconservative user forces lose the symplectic guarantee. `residual()` monitors matching, skew symmetry and orthogonality. Dense Cartesian RATTLE via `cartesian()` is available for the unit-column realization with isotropic nonroot subtrees and additive tail coefficients. See [tests](../tests/test_hinges.py) for frame changes and a projected force comparison.

## Count the shape components of planar loops

```python
from linkage_lab import common_bar
loops = common_bar(1, [[1, 1, 1]]*100, [2, 1], [[5, 2]]*100)
assert loops["component_count"] == 3**100
assert not loops["any_integrable"]
```

All lengths in this call are **squared**. Enter the common AB first, then the paths AF, FE, EB. Endpoint masses follow the order A,B and internal masses F,E. The output factors the complex shapes by loop. Use `fourbars` for explicit pairs. A component count includes algebraic shapes with no regular real representative. Classification concerns the thrown zero-field motion. Additional potentials can destroy the exceptional integrability.

## Complete and nearly complete sections

```python
import numpy as np
from fractions import Fraction
from linkage_lab import complete_profile, dense_profile
answer = complete_profile([1, 2, 3, 4], 50, rational=True)
assert Fraction(answer["variance"]) > 0
dense = dense_profile(np.eye(4), [(0, 1)], 50)
assert dense["projection_squared"] == 0
```

Use the positive eigenvalues of $M^{1/2}XM^{1/2}$, with X the Gram matrix of positions about the pin and M the diagonal masses. Given these eigenvalues the complete calculation costs quadratic time and linear storage. The rational option returns strings for rational eigenvalues. Ambient dimension must be at least 2N+1. The functions here are for zero field. For a dense graph with every pin edge, give X at the determinant maximum, missing moving pairs (zero based) and optional masses. The inverse Gram must vanish on the missing pairs. The routine checks this numerically. Its extra term projects onto symmetric products of dual positions using a dense solve of order equal to the number of holes. `leading_variance` is asymptotic for $o(N^2)$ holes. For the finite contraction use [GramProfile](algorithms.md).

## Conditional power sums on signed trees

```python
from linkage_lab import PowerLaw
leaves = [[[1, 0], [1, 2]], [[1, -2], [1, 1]]]
join = [(0, 1, [[[1, 0], [0, 0]], [[0, 0], [0, 1]]])]
f = PowerLaw(leaves, join, [1, -1], 4, evidence={0: 1})
assert f.lower == f.upper == 5**4 + 1
draws, proposals = f.sample(100, seed=33)
assert proposals == 100 and all(x[0] == 1 for x in draws)
assert f.marginals()[1][0] == 625*f.marginals()[1][1]
```

The [tensor format](contractions.md) specifies a rational amplitude f. The weight of a record is $|f|^p$ on the specified evidence and zero elsewhere. Evidence masks disallowed rows before contraction. Use `align_trees(..., power=p, evidence=...)` to compare models on different trees.

To raise f to degree d, store each degree-d monomial of the message once. Expand the product of the d bilinear forms at a join and collect equal monomials on each child. This gives a new bilinear join by the multinomial theorem. For odd p take d=p and pass the result to the signed absolute-sum algorithm for two-sided bounds and independent exact draws. For p=2d the sum of squares uses the Gram matrix of each subtree. At a join T it is $T(G_1\otimes G_2)T^T$, by independence of the two label sets under counting measure. Pairing with a quadratic form at the parent and summing the sibling Gram gives each child's quadratic form. Thus every marginal follows by one reverse traversal. To draw a word, sample the left subtree this way and substitute its realized vector before drawing the right subtree. The conditional law is proportional to the remaining squared amplitude, so each draw has the desired distribution without rejection.

The width becomes $\binom{w+d-1}{d}$ on an edge of width w. Cost also depends on coefficient bit lengths. The materialization limit for d is 128, with `max_width=64` by default when d>1. Odd powers have the additional `max_rows` budget. A zero normalizer precludes sampling. A budget exception makes no assertion about feasibility.


## Extreme ratios without small floating numbers

```python
from fractions import Fraction as Q
from linkage_lab import separated_profile
H = [[1, 1, 1], [1, 2, 0], [1, 0, 3]]
v = separated_profile(H, [(1, 2)])
assert v["projection_squared"] == Q(1, 3)
assert v["correction"] == Q(1, 6)
```

Use rational positive definite precision H with zeros on the missing moving pairs. All pin edges are required. For each r starting at zero scale row and column `order[r]` by $\epsilon^r$. The default order is the input order. The inverse of the scaled H is the position Gram at the determinant maximum for the retained distances. The function gives the exact limit of the squared projection as $\epsilon$ tends to zero. The correction is half that number in **dimension times variance**. The contribution of the remaining contractions at finite N still has an error term. Run `python -m examples.deletions` for [a family with a shared extra direction](../examples/deletions.py). The 376-dimensional rational solves in the largest example benefit from the optional fast dependencies.

To see the calculation write $H=W^TW$. Each successive leading spectral subspace of the scaled $WW^T$ tends to the span of the first corresponding columns in the chosen order. Indeed in its rth exterior power the term of lowest degree is the outer square of their wedge. Successive eigenvalue ratios separate, so the centred score in dimension N along the tth orthogonalized column is $(N-1)/2-t$ starting at zero. If R is the residual column Gram after preceding projections, the update $R_{:i}R_{i:}/R_{ii}$ gives precisely the pairings with this normalized column. Thus Schur elimination gives all score pairings with missing pairs, without extracting square roots. The tangent generators are the symmetrized products of the corresponding columns, whose span is unchanged by scaling. Twice their Gram has entries $H_{ia}H_{jb}+H_{ib}H_{ja}$ for pairs ij and ab. Solve against the score pairings separately on its connected components and multiply the resulting quadratic form by two. Components with zero right side require no work. Storage includes the N by N precision and a dense system on the largest active component. Exact arithmetic costs depend on bit lengths.

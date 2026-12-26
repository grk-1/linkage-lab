# Sampling and dynamics

The rigid model has positive masses, fixed positive lengths and the intrinsic kinetic volume on a fixed positive energy shell in zero field. Let B be the edge-by-vertex incidence matrix, omitting the pin, and M the mass diagonal. With unit directions u, the equilibrium position density relative to independent uniform rods is proportional to

$$\sqrt{D},\qquad D=\det C,\quad C_{ef}=(u_e\cdot u_f)(B M^{-1} B^T)_{ef}.$$

This is the normal Jacobian in coarea. The velocity sphere has constant intrinsic volume. In particular a stiff-spring limit or a compensated model with independent uniform bonds can give a different law. The samplers implement the continuous distributions using pseudorandom binary64 calculations. The independence claims concern the algorithms with ideal independent randomness and real arithmetic.

## Chains

`chain_cosines(masses, dimension, count=1, rng=None, free=False)` returns the consecutive cosines with shape (count,n−1) and a work record. `chain_directions` returns directions (count,n,k) and the same record. n is the rod count and k the dimension. Pass n masses for a pinned chain and n+1 for a free chain, in order. Lengths affect positions and disappear from this directional distribution. For large runs generate batches using one persistent NumPy Generator.

Split the tridiagonal unit-diagonal constraint matrix in halves. Each half keeps its original principal diagonal, including its share of the common mass. Draw from the two half laws independently. A new cosine t has the uniform-direction dot-product law. Let q be its squared normalized matrix entry. Let v and x be the facing inverse diagonal entries of the two halves. The joint determinant divided by the product of the two half determinants is 1−qvx. Accept with its square root, regenerating both halves on failure. The angle can always be set to zero while retaining each half's internal geometry. Positive definiteness then bounds the acceptance factor below by √(1−t²). With c the mean of this lower bound the expected work is O(n^(1+log₂(1/c))) at fixed dimension, with c = 2/π in the plane and π/4 in space.

Only endpoint inverse entries and a squared corner entry are propagated. The code pads to a power of two with uncoupled rows and regenerates rejected segments in batches. The reported trial counts are by increasing segment size, excluding empty joins. In the plane angular increments carry independent signs. In higher dimensions the conditional transverse direction is uniform. For extreme mass ratios a positive pivot can be unresolved, in which case the calculation may stop. Check stability by varying scale, precision and independent controls.

## Arbitrary pinned trees

For indefinite rejection costs on the global proposal, use the [local sampler](algorithms.md) in dimensions two through four. This also supports a finite root mass. The global and second-moment methods below retain their higher-dimensional scope.

```python
from fractions import Fraction
import numpy as np
from linkage_lab import CartesianTree, VolumeSampler, volume_bounds

p = [0] + [1]*63
m = [1.e-4] + [1.]*63
bound = volume_bounds(p, 3, ["1/10000"]+[1]*63)
assert Fraction(bound["expected_trials_squared_upper"]) < 2
model = CartesianTree(p, m)
sampler = VolumeSampler(model, 3)
rng = np.random.default_rng(570)
x, v, attempts = sampler.draw(32., rng)
assert abs(model.energy(x, v)-32.) < 1e-10
```

Assign each edge to one moving endpoint. Each assignment contributes to D a product of local squared volumes of the assigned directions times inverse masses raised to the local counts. In the Cauchy–Binet formula the column count per vertex forces this assignment, since two distinct assignments would differ on a cycle. The expected local squared volume at j directions is the product of 1−i/k for 0 ≤ i < j. A tree recursion therefore computes Z = E D. Use `VolumeSampler.log_mean_det` for its logarithm.

`tilted(rng)` samples D/Z by choosing an assignment by these weights and then sampling the directions at each owner. Successive squared residuals against the preceding span have beta parameters ((k−i)/2+1,i/2) for i predecessors, i>0. The assignment changes the first shape parameter by one. `propose(rng)` mixes this law equally with uniform independent directions and reports the acceptance probability 2√Q/(1+Q), Q = D/Z. Its accepted density is proportional to √D. `draw(energy,rng,attempts=10000)` completes the velocity sample, returning x, v and the proposal count. Exhaustion raises an exception.

For rational masses `volume_bounds` computes E D and E D². The two assignments in the second moment contribute a local factor depending on the overlap count. Rotation invariance makes the integral over a descendant subtree independent of the direction of its incoming rod. Thus the recursion needs only three local counts. Hölder gives (E √Q)⁻² ≤ E Q², bounding the **square of the expected trial count**. The second moment of the trial count is a different quantity. `hadamard_acceptance_squared_upper` bounds squared mean acceptance for whole-tree uniform proposal using the diagonal product. `log_acceptance_bound` uses a separate concavity bound for the new method. The two-copy method is intended for small k. Although the arithmetic operation count is linear at fixed k, large rational values can exceed the interpreter's integer-to-decimal limit.

In either sampler, treat a tree used to precompute probabilities as immutable. Use `chain_directions` on long paths. The general tree correction can remain costly at large n. For k ≥ 2n+1 use the ambient-dimension independent Gram sampler in [the guide](../GUIDE.md).

## Dynamics in physical coordinates

`CartesianTree(parents, masses=None, lengths=None, gravity=0)` uses unit defaults. Give **lengths**, as distinct from squared lengths in the spectral problem. Positive gravity accelerates in the negative last coordinate. Moving positions and velocities have shape (n,k), the origin is fixed. Parents can occur later in the list, and several rods can meet the pin.

* `positions(u)` integrates unit edge directions. `differences(x)` applies the incidence matrix.
* `state(u, energy, rng)` adds a uniform tangent velocity at the available kinetic energy. In a field it is conditional on u. The field-free direction algorithms do not generate the gravitational marginal.
* `project(x, normals, target=None, along=None)` corrects vertex vectors x so that the dot products of edge differences with the normals equal the target. Default target is zero. Impulses follow `along`, defaulting to the same normals. The second output is the log determinant of the normal system.
* `step(x,v,h)` uses RATTLE. Check initial data with `residual`, which returns relative squared-length errors and half their time derivatives. Check energy and step halving over the whole run. Oblique correction can fail outside the local chart. Reduce the step and check scaled data in that case.
* `gram(x,v)` builds the matrix ordered as the vertical, positions and velocities for the separate `Pinned` formulation. This conversion costs quadratic storage.

The projection eliminates k by k blocks at vertices from the leaves inward and uses a descending substitution. It never forms the clique of constraints incident at a hub. On an ordered path the code eliminates alternate indices recursively in the tridiagonal system. Projection in fixed dimension takes linear arithmetic and storage. For loops and high ambient dimension use [Gram RATTLE](../GUIDE.md).

A time step here approximates constrained motion. The unit spectral routines instead form a fixed-tension drift followed by a kick at the specified rotating centre. Only that discrete map has the stated slalom monodromy interpretation, up to integral conjugacy and inversion.

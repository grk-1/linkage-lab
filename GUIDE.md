# Linkage Lab

Given a set of resonances and a response at one mass, build a mechanical tree that realizes them. Locate a hidden pivot, find indistinguishable models or choose a smallest sensor set for a known topology with generic weights. Simulate constrained motion and sample the field-free Liouville law using matrices whose size is independent of the ambient dimension.

| Task | Commands | Arithmetic |
|---|---|---|
| Design an experiment or recover a cyclic tree | `design`, `synthesize` | Integer counts and floating point synthesis |
| Generate data, recover every compatible model or prove equal responses | `moments`, `compare`, `inverse`, `terminals`, `operators` | Rational |
| Unit spectra and interchangeable branches | `tree`, `mate`, `unit_design`, `unit_choices` | Integer |
| Classify graphs and replay proofs | `planar`, `verify`, `surfaces`, `verify_surfaces` | Integer |
| Special lengths or mass laws | `fourbars`, `box` | Rational |
| Maximum determinant, trajectories and statistical mechanics | `flow`, `sample`, `dimension` | Floating point |

See [worked experiments and derivations](RESEARCH.md) and [method provenance and dependency terms](PROVENANCE.md). Linkage Lab is available under the [MIT licence](LICENSE).

## From frequencies to a mechanical tree

```python
from linkage_lab import design, synthesize

tree = [0,1,1,2,2,3,6,6]
plan = design(tree, sensors=[4])
assert plan["cyclic_count"] == 5040
assert plan["cyclic_fixed_shape"] == 35
assert plan["minimum_generic_sensors"] == [1,4,7]
data = dict(eigenvalues=[1,1.9,2,3,5,7,11,14], weights=[.05,.1,.1,.15,.25,.1,.05,.2])
same_shape = synthesize(**data, parents=tree)
different = synthesize(**data, index=321)
print(different["parents"], different["masses"], different["squared_lengths"])
```

Every parent list names the parent of vertices 1 through n. The pivot is 0. For cyclic inversion exactly one mass a touches the pivot. The input eigenvalues are the **squares** of the positive frequencies, in strictly increasing order. The weights are the positive squared coordinates at a of the normalized eigenvectors in that order, summing to one. A prescribed tree gives one representative and the number of compatible models of that shape. Omit the tree for direct indexing of every compatible shape and parameter set together, starting at zero. Fixing the first mass to one removes the common scale. Pass θ = 2E/n as `theta`, default one.

The first mass is implicit in `design`. Counts with additional sensors assume generic positive weights. The hidden sizes count all vertices outside the marked paths hanging at each path vertex. The product of their factorials is the generic ambiguity. See [the marked example](RESEARCH.md) for inversion with additional normalized spectral rows. The support cutoff `tol` defaults to 10⁻⁹. These routines assume resolved modes. For repeated eigenvalues or tuned masses use the all-weights boundary algorithms below whenever the required sensors are available.


## Run the examples

Use Python 3.10 or later with NumPy. From the directory containing this file run

```sh
python -m pip install .
linkage-lab design examples/design.json
linkage-lab unit_choices examples/unit_choices.json
linkage-lab unit_design examples/unit_design.json
linkage-lab synthesize examples/synthesize.json
linkage-lab moments examples/moments.json
linkage-lab compare examples/compare.json
linkage-lab surfaces examples/pentagon.json
linkage-lab fourbars examples/fourbars.json
linkage-lab sample examples/sample.json
linkage-lab terminals examples/terminals.json
linkage-lab operators examples/operators.json
linkage-lab planar examples/pentagon.json
linkage-lab tree examples/tree.json
linkage-lab mate examples/mate.json
linkage-lab inverse examples/inverse.json
linkage-lab box examples/box.json
linkage-lab flow examples/orbit.json > orbit.jsonl
linkage-lab flow examples/center.json > center.jsonl
python -m unittest discover -s tests -v
```

With NumPy already installed, `python -m linkage_lab` works directly from this checkout. Omit the JSON filename to read standard input. Use decimal-free integers or quoted fractions such as `"2/3"` for the rational algorithms. A JSON float is converted to its binary rational value. Arrays and output keys are illustrated in `examples/`. All commands except the trajectory and sampling commands write one JSON value.

## Which pivot locations give the same data?

A planted tree has one edge meeting its fixed pivot. In the field-free rotation of largest Gram determinant, write D for the edge-by-vertex incidence matrix oriented towards the children, omitting the pivot column. Let L and M have the positive lengths and moving masses on their diagonals. At energy E and n masses set

```text
theta = 2 E / n
B = sqrt(theta) L^(-1) D M^(-1/2)
A = B^T B
p'' = -A p
```

The matrix of responses for initial velocities in mass-normalized coordinates p with p'(0)=0 has even derivatives (-1)^j (A^j)[S,S] at zero. The same operator occurs in the normal variation in an unused ambient direction. Use these signed-back moments, starting with the identity. These data concern this linear equation. For a general nonlinear trajectory the measured derivatives need a separate model.

* `reconstruct(moments, theta=1)` takes the pivot neighbour first and all terminals (vertices without children) after it, once each. The routine determines n from the sensor distances. Orders through 2n−1 suffice and shorter series often work.
* `terminals(moments, n=None, theta=1)` takes just the terminals. With n given, provide orders 0 through 2n−1. Omit n to infer the size from the first repeated block Hankel rank. It returns the complete list of candidates with the given observations. In `examples/terminals.json` the two terminal sensors see the same responses for three different attachments, at indices 2, 4 and 6. The example uses a six-edge path, a one-vertex stem at distance one from an end, and a matrix A with diagonal 8 and edge entries −1.
* Returned vertices are numbered from 0, with sensors first in input order and pivot −1. Edges and squared lengths correspond in order. The mass adjacent to the pivot is fixed to 1. To change this mass to c multiply every mass by c and divide every squared length by c. With energy unknown one must also choose theta. The terminal routine numbers the stem after the subtree spanned by the marks. Its `attachment` is where that stem meets the subtree and `first` denotes the moving neighbour of the pivot.

The first nonzero off-diagonal moment gives the distance between its indices. The computed tree is filled in by extending measured coordinate vectors to a basis by repeated applications of A. Eliminating the known neighbours at each step leaves the only unknown neighbour. Keeping the basis orthogonal without normalizing it avoids square roots. A solve against the coordinate vector of the first mass determines the masses and edge weights. Every candidate is tested by regenerating the whole moment sequence. Inconsistent data raise `ValueError`. The algorithm handles rational moments without tolerances. Finite precision observations with noise need a different inference procedure.

## A symmetric matrix with a tree graph

Use `operators(moments)` with no energy or dimension input. Mark at least two leaves and omit at most one leaf. The unknown real symmetric matrix may have arbitrary diagonal and must have negative entries on every edge. The output gives every consistent tree operator up to relabelling of hidden vertices. For each solution, place the entries of `diagonal` on the diagonal and the negative square roots of `squared_entries` at the corresponding symmetric edge positions. Other entries vanish.

The sequence must run at least until the rank of the block Hankel matrix stops increasing. With moments through 2j, its blocks have indices a+b for 0 ≤ a,b ≤ j. The implementation uses rational LDLᵀ elimination. These ranks count the dimension of the span of the measured vectors and their images under powers of the matrix. The first plateau gives an invariant space, and colouring guarantees it contains every vertex. Orders through 2n always suffice. A finite prefix that stops too early raises an exception. The example reconstructs three eight-vertex operators from the same data without specifying their size.

## Spectra and invisible changes to a tree

For `tree_spectrum(parents)` and `mate(parents,sensors=())`, pivot 0 has no entry. List the parent of each mass 1 through n in that order. Masses may be permuted. The drift followed by kick uses unit masses, lengths, theta and step. On (q,p) it sends q to q+Bp, then p to p−Bᵀq with the updated q. It is distinct from the constrained simulator below.

```python
from linkage_lab import tree_spectrum
s = tree_spectrum([0, 1, 1, 3, 4])
assert s["step_ascending"] == [1,-1,0,1,-1,1,-1,1,0,-1,1]
assert s["parts"][0]["type"] == "Lehmer"
```

The j-th matching count is the coefficient of z^(2n−2j) in det(z²I+A). To compute it the algorithm inserts a midpoint on each edge and deletes the pivot, then counts matchings with each subtree root free or unrestricted. `step_ascending` gives coefficients of det(tI−U) in increasing degree. `period` is the least common multiple across branches, or null when the iterates are unbounded.

For a planted tree `mate` scans the descendant subtrees for either member of the interchangeable pair on 16 masses. It protects the pivot neighbour and every listed sensor (1-based). A hit changes the rooted isomorphism type, keeps the unit spectrum, and preserves all responses between the protected masses, even under a common symmetric perturbation on those indices. The returned `replaced` list specifies the modified vertices. A null result only rules out this substitution. Explore other sizes with

```sh
python -m examples.census 10
python -m examples.limbs
```

The latter enumerates unlabelled rooted trees until it finds equal matching polynomials before and after deleting the attachment vertex of the subdivided branch. Enumeration has exponential memory cost.

## Planar graphs and weighted cells

```python
from linkage_lab import planar, verify_planar
import json
with open("examples/pentagon.json") as f:
    g = json.load(f)
report = planar(**g)
assert verify_planar(**g, result=report)
assert report["parts"][0]["dof"] == 2
assert not report["complete_meromorphic"]
with open("replay.json", "w") as f:
    json.dump(dict(**g, result=report), f)
```

Run `linkage-lab verify replay.json` to replay. Vertices run from 0 through n−1. Pass unordered pairs in `edges` and a list of prescribed pins in `fixed`. Repeated edges are coalesced. Loops are rejected. The (2,3) pebble game computes generic planar ranks. For two or more pins, a rigid fan fixes their relative positions. Probing distances to the first two pins detects every additional stationary vertex. The remaining connected parts have their own incident pins. For a thrown part two translations are removed and rotations count. A stationary part is trivial.

Each rank record gives paths to reverse and optionally a tight vertex set. The verifier checks each reversal, then either four free pebbles at the two endpoints or 2|S|−3 accepted edges on a set S containing them. The former certifies independence by the outgoing-edge bound on every set containing the endpoints. In a failed search the reachable set has no outgoing edge and at most three free pebbles. Sparsity forces equality. The verifier recomputes the reported parts and verdict from these checks.

The transcript certifies the combinatorial calculation. The integrability verdict applies the classification of free motion for algebraically independent initial coordinates and masses, with completeness meaning isotropic common levels. Up to one incident pin the threshold is two degrees of freedom. With more pins it is one. Special lengths, mass choices, components and forces require their own analysis.

`box(shape,masses)` implements the separate all-weight covariance test on the parallelogram component of a thrown rectangular array. Each shape entry counts cells. Order vertex masses lexicographically, last axis fastest. A rod is an axis (zero-based) and a threshold (one-based). The off-diagonal entries are total mass times covariance of threshold indicators, before length factors. A planar block may have at most two rods, whereas a spatial block must be a singleton. The cube example has pairwise independent coordinates with nonproduct joint law.

## Reduced RATTLE

```python
from linkage_lab import chain, center
import numpy as np
model = chain([1, 2, 3], [1, 1, 2], gravity=.5)
G = center(model, 6)
G1, T = model.step(G, .005, transport=True)
assert np.allclose(G1, T.T @ G @ T)
assert np.allclose(model.step(G1, -.005), G)
print(model.energy(G1), model.tensions(G1))
```

Use `Pinned(masses, edges, lengths, gravity=0)` for any connected simple graph on pivot 0 and masses 1 through N. Order the lengths like the edges. The Gram state G is formed from columns of F = [e, X, V] with upward unit vector e, positions relative to the pivot and vertex velocities. Include e even at zero gravity. Use `model.validate(F.T @ F)` once at startup. A rank-deficient state is allowed if the constraint gradients are independent. Use `residual` for the length and tangency errors, `tensions` for forces divided by lengths and `derivative` for the continuous equation. `flow` takes an initial G or a maximum determinant state specified by energy, a signed step h, steps and optional sampling interval every. Output includes the initial and final states.

The position projection solves the squared-length constraints by Newton iteration along the old normals. A second impulse along the new normals restores tangency. The matrix T is the product of two velocity shears around one drift shear, including gravity as a multiple of e. Its determinant is one in arithmetic without roundoff, so the congruence preserves determinant and rank. For Cartesian reconstruction update F to F @ T. Dense solves scale with the number of edges and Gram operations with the number of masses, independently of ambient dimension. Projection failure or leaving the local chart raises an exception. Reduce |h|, check conditioning and compare against a half-step run. Energy is a diagnostic and roundoff can move small eigenvalues. The log determinant is reported only for initially full-rank states with positive computed determinant.

## Comparing physical models

For a planted tree use `moments(orders, parents=..., sensors=..., masses=..., squared_lengths=..., theta=...)` with positive rational data and 1-based sensor labels. Missing masses, squared lengths and θ default to one. Orders start at zero and include the specified maximum. A non-rational entry raises an error unless `signed_squares=True`, which yields h|h| for each entry h. The inverse routines take the ordinary moments. `compare(left, right)` accepts two model dictionaries and compares their marked responses in sensor list order even when individual entries are irrational. It gives either the first differing order, sensor indices (zero-based in the list) and signed squares or an all-orders certificate. [See the finite recurrence proof](RESEARCH.md).

## Special geometry and certificates

The command `surfaces` takes the same input as `planar`. Each multiply pinned moving part with two degrees of freedom receives a witness. The basis lists the independent bars. Color 0 gives a tree of moving joints, color 1 gives a tree reaching the contracted ground after omitting the chosen root. Bars incident with either root come first. The remaining order uses the path in the other tree whenever both endpoints have the same limiting coordinate. For each bar the exponent on its squared length is its 1-based position plus the earliest position on that path, using zero for a regular bar. All indices in `order` refer to the zero-based basis. Replay with `verify_surfaces(n, edges, fixed, result)`. Verification checks the rank transcript, both spanning trees and the order without searching for another partition.

`fourbars(squared_lengths, masses)` concerns two thrown planar four-bar loops sharing AB. Give squared lengths in order AB, AD, DC, CB, AF, FE, EB and masses in order A, B, C, D, E, F. A line labelled j cancels the common bar with step j along ADCB or AFEB. The routine reports each pair of irreducible shape factors. The only integrable case is two parallelograms (line 2 in both factors) with equal A/B, D/C and F/E mass ratios. This statement concerns the regular complex problem without forces. The routine does not test existence of a particular real assembly.

## Independent high-dimensional samples

```python
import numpy as np
from linkage_lab import Pinned, equilibrium, liouville, deficit

model = Pinned([1,2,3,4], [(0,1),(1,2),(1,3),(2,4)], [1,2,1,1])
ref = equilibrium(model, energy=2)
rng = np.random.default_rng(21)
G, attempts = liouville(model, 2, 10**6, rng)
print(deficit(G, ref), attempts)
G1 = model.step(G, .002)
print(model.energy(G1), model.residual(G1))
```

`equilibrium` works on connected pinned graphs with strictly feasible full-rank data, including gravity and cycles. `center` is a separate scalar solver for a chain. The independent rejection sampler `liouville` uses a zero-field tree at positive energy with k ≥ 2N+1. The command `sample` writes one JSON line per sample with proposal count and determinant deficit. Add `"states": true` to include the Gram matrices. The command `flow` takes one initial matrix or an energy that selects the equilibrium. See [numerical scope and validation](RESEARCH.md).


## Sensors on a unit tree

For unit masses and lengths with θ = 1, `unit_choices(parents, sensors=())` adds the first mass and lists **every other rooted shape** admitting the same joint response. Each record includes one matching placement and indicates whether the entire frequency list agrees. The example has 16 masses. Its first mass is consistent with precisely two shapes. Adding mass 2 distinguishes them.

```python
from linkage_lab import unit_choices, unit_design

p = [0,1,2,3,3,1,6,7,8,6,10,11,12,13,12,15]
rivals = unit_choices(p)["alternatives"]
assert len(rivals) == 1 and rivals[0]["same_spectrum"]
plan = unit_design(p, cutoff=16, bound=16)
assert plan["sensors"] == [1, 2]
assert not unit_choices(p, plan["sensors"])["alternatives"]
```

Enumeration grows exponentially in piece size. For large trees use `unit_design(parents, cutoff=6, bound=10)`. This marks a connected set of vertices and chooses additional sensors in the remaining pieces. It guarantees identification by the spectrum and joint responses. The optimizer minimizes the additional cost among plans using a common strictly increasing spectral score, for that fixed decomposition, with pieces above the enumeration bound marked in full. The total is an upper bound on the unrestricted minimum. See [the calculation](RESEARCH.md). Increase `bound` to cover larger pieces at extra cost. A larger `cutoff` leaves fewer compulsory marks but can create bigger pieces. Values near 16 already require hundreds of thousands of rooted shapes. The unit commands are separate from generic positive-weight design. Mixed or uncertain weights need their own analysis.

## Infer ambient dimension

Pass `dimension(G, alpha=0.05)` a full positive definite Gram state or a stack of independent states, ordered as for `flow`. On the command line use `linkage-lab dimension` and JSON with a `G` field. Assume normalized Liouville sampling, k ≥ 2N+1, N ≥ 2 and the same k and N throughout. This works on graphs with cycles and in gravity whenever the full rank shell exists. The sampler in this package generates the field-free tree case.

```python
import numpy as np
from linkage_lab import chain, liouville, dimension

rng = np.random.default_rng(19)
model = chain([1.]*10, [1.]*10)
batch = [liouville(model, 5., 1000, rng)[0] for _ in range(80)]
print(dimension(batch))
```

The field `reciprocal_residual` estimates 1/(k−N−1) without bias. Its reciprocal gives the reported estimate after adding N+1. The interval `confidence` is a conservative continuous confidence set with coverage at least 1−α. A null interval means the inverted set is empty. The proof uses independent observations. Consecutive states on one orbit can be dependent. The calculation assumes negligible measurement and floating-point errors. Degenerate input and vanishing residual correlations give an exception.


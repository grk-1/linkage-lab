# Reconstruction, spectral counts, constrained motion and volume

Numbers for proof decisions should be integers, rational strings or `Fraction` objects. A float passed to a rational routine specifies its binary value. Trajectories, continuous samples and numerical matrix operations use floating point.

## Strip a path from measured compliance

```python
from fractions import Fraction as Q
import linkage_lab as ll
s = [0, 3, 2, 1]
def read(t):
    inner = 1 / (3*t + Q(1, 4))
    return 1 / (2*t + 1/(1 + inner))
fit = ll.compliance(s, [read(t) for t in s], end_mass=2)
assert fit["masses"] == ["2", "3"]
assert fit["resistances"] == ["1", "4"] and fit["unconditional"]
```

The returned pairs run from the measured mass to the clamp. The compliance recursion is $Z^{-1}=sm+(r+Z_{\rm inner})^{-1}$. Mechanical squared lengths are $\theta r$ for a known tension $\theta$. A path with $d$ edges has

$$Z(s)=\sum_{i=1}^d c_i/(s+\lambda_i),\qquad c_i,\lambda_i>0.$$

Indeed the mass-normalized clamped operator is positive definite, tridiagonal with nonzero neighbouring entries. An eigenvector is determined by its end entry, giving simple poles with nonzero end weights, and $\sum c_i=1/m$. All shifts must be distinct and nonnegative.

**Reduction by two readings.** Choose a first shift $x$ and put $F(s)=(Z(x)-Z(s))/(s-x)$. This is a Stieltjes sum with weights $c_i/(x+\lambda_i)$. It decreases strictly between its negative poles with opposite infinite limits, so it has exactly $d-1$ simple interlacing zeros. The ratio $G=Z/F$ is bounded at infinity. At each zero $a$ of $F$, $Z(a)=Z(x)$, so the residue of $G$ is $Z(x)/F'(a)<0$. Subtract $G(y)$ for the next shift $y$ and divide by $s-y$. Each residue becomes positive since $a-y<0$. The result is strictly proper and has $d-1$ poles. At $d=1$ it vanishes identically. Reversing uses $G=G(y)+(s-y)H$ and $Z=Z(x)G/(G+s-x)$.

**Known terminal mass.** The first step can use $G=1/Z-ms$, which is bounded at infinity. Its residues $1/Z'(a)$ at the interlacing zeros of $Z$ are negative. One finite reading now suffices to form $H$ and the inverse is $Z=1/(G+ms)$.

After $d$ steps a competing path of greater length would have a strictly positive remaining Stieltjes sum, so a single additional zero reading certifies completion without an order bound. This requires $2d+1$ shifts or $2d$ with the end mass known. With a common bound `max_edges=D`, $2D$ or $2D-1$ respectively suffice since any remaining tail must vanish by the bound. If a smaller path ends first, the same test applies there. On recovery take the leading slope $m$ of $1/Z$ at infinity, then the limit $r$ of $1/(1/Z-ms)$, and subtract $r$ to expose the next compliance. This proves uniqueness among positive clamped paths. `unconditional` reports whether enough readings were present to exclude longer paths without a prior bound.

The procedure takes $O(td)$ field operations for $t$ shifts including recovery and replay. Bit growth can dominate. For long paths the fast route proposes parameters by performing the same reductions with bounded modular coefficients. Every returned proposal must have positive rational parameters, the required order, the given mass if specified, and reproduce every rational reading. If all divisions have invertible denominators, a remaining nonzero residue after the last permitted step excludes a rational zero tail. A smaller true path would already have given a zero tail and stopped. Unusable divisions or failed lifts trigger another modulus or rational reduction. No inference is based on probabilistic identity testing.

In [whole-tree reconstruction](inverse.md), the static tip ratios give the terminal masses. Thus a segment ending in a leaf saves one reading. A segment between hidden branch points can still require the general bound for this procedure. Distinguish this input from full two-port measurements, and from reconstruction using noisy measurements.

## Count modes and decide which are visible

```python
from linkage_lab import TreeModes
m = TreeModes([0, 1, 1, 1])
assert m.count(1, sensors=[1])["invisible"] == 2
assert m.count(1, sensors=[2])["visible"] == 1
lo, hi = m.bracket(4, bits=25)
assert lo > 4 and hi >= lo
assert m.stability()["hyperbolic"] == 1
```

The parent of vertex $v$ is `parents[v-1]`. Vertex zero is fixed. Each edge has stiffness $\theta/\ell^2$. At squared frequency $s$, eliminate leaves in $K-sM$ by congruence. A nonzero diagonal $h$ contributes its sign and subtracts $c^2/h$ from the parent through edge strength $c$. A zero pairs with its unremoved moving parent. The block with diagonal entries zero and $a$, off-diagonal $-c$, has inertia $(1,1)$ and inverse zero at the parent diagonal. Thus it leaves no correction through the parent. Further zero children contribute zero modes, as does an unpaired zero at ground. This proves the three counts, including ties. Bisection starts at $0$ and $2\max_v K_{vv}/m_v$ by the edge square inequality. `bits` gives the number of bisections.

To count invisible modes impose zero at every sensor while keeping every equation. At an edge the solution relation between parent $p$ and child $x$ is $x=bp$, $p=0$ with $x$ free, or $p=x=0$. Track the nullity with the two values held fixed. Ordinary children substitute directly. A free or doubly fixed child forces $x=0$, as does a sensor. With $h>0$ free children, the one remaining equation fixes a nontrivial weighted sum, giving $h-1$ additional free variables and leaving $p$ unrestricted. Without them, a forced $x$ also forces $p=0$. Otherwise the scalar equation gives the first or second relation. At ground count any free top variable. This proves the recurrence by induction. Subtracting the resulting dimension from the full multiplicity gives the rank of the sensor evaluation on the eigenspace and hence of the resolvent residue. Both counts use linear arithmetic work.

For drift followed by kick at **fixed centre tensions**, a mode at $\lambda$ has determinant one and trace $2-h^2\lambda$. At $4/h^2$ there is a nontrivial Jordan block at $-1$. For $R\ge1$, spectral radius greater than $R$ is equivalent to $\lambda>(R+1)^2/(Rh^2)$. Counts refer to reciprocal pairs. The integral slalom identification uses the unit parameters and prescribed step of the original discrete problem. `Constraints.step` advances a different, nonlinear constrained system.

## Tangent transport and complex time

```python
import numpy as np
from linkage_lab import Constraints
m = Constraints.graph([2, 1], [(-1, 0), (0, 1), (1, -2)], [1]*3,
                      fixed={-1: [0, 0], -2: [1, 0]})
x = np.array([[0., 1.], [1., 1.]])
v = m.velocity(x, 1., rng=13)
dx, dv = np.zeros_like(x), v.copy()
y, w, (dy, dw) = m.step(x, v, .001, tangent=(dx, dv))
assert max(np.max(abs(z)) for z in m.residual(y, w)) < 1.e-9
```

`Constraints.graph` numbers moving vertices **0 through N−1** and uses other integer labels as pins with coordinates. For coupled generalized coordinates use `Constraints(M,B,lengths,offsets=...,acceleration=...)`. The kinetic matrix $M$ is symmetric positive definite. The incidence rows may be any fixed linear combinations. The length constraints on $r=Bx+o$ must be independent. For a free framework, `centred=True` removes translation velocity when the equations are translation invariant. Initial positions and velocities must satisfy constraints and tangent data their linearizations. The caller sets tolerances and time steps to stay on a regular chart.

Write $W=M^{-1}B^T$, $C=BW$ and $G(s,r)=C\odot(sr^T)$ for entrywise multiplication. The first velocity $a=v+hg/2-W\operatorname{diag}(\mu)r$ gives $y=x+ha$, $s=By+o$ and $|s_i|^2=\ell_i^2$. Newton corrections use $G(s,r)$ because the multiplier derivative is $-2hG(s,r)$. With $\delta r=B\delta x$, first vary $a$ holding $\mu$ fixed to get $a_0'$. Solve

$$G(s,r)\delta\mu=\operatorname{diag}\big(s(Ba_0'+\delta r/h)^T\big).$$

Subtract $W\operatorname{diag}(\delta\mu)r$ to obtain the variation of $a$. The final correction $w=a+hg/2-W\operatorname{diag}(\nu)s$ enforces $s_i\cdot(Bw)_i=0$. Vary first at fixed $\nu$ to give $w_0'$. The right side of the second solve with $G(s,s)$ is the diagonal of $s(Bw_0')^T+\delta s(Bw)^T$. These are derivatives of the converged equations. Supply a single pair of arrays or a batch with a leading direction index.

`continue_path(x,v,times,tangent=...)` integrates the continuous equation along a polygon of complex times with SciPy DOP853. All dot products are bilinear. With $u=Bv$, solve $G(r,r)z=(u_i\cdot u_i+r_i\cdot (Bg)_i)_i$ and set $\dot v=g-W\operatorname{diag}(z)r$. This follows by twice differentiating the length constraints. Vary the same solve by subtracting $\delta G\,z$ from the differentiated right side. Residuals and energy errors in the return refer to path vertices. Small values do not certify avoidance of singularities along arcs.

For grounded mechanisms, `short_sheet` uses the oriented trees of a verified `surfaces` witness. Supply complex null coordinates at the pins, the two root coordinates and nonzero squared-length coefficients in witness order. `derivative_correction` retains small terms lost by subtracting two rounded base positions. `poisson` evaluates sparse Laurent sums in paired coordinates, with optional monomial factors multiplying each canonical bracket. See the [worked cases](../examples/flagships.py).


## Independent equilibrium states on branching trees

```python
import numpy as np
from linkage_lab import BranchSampler, CartesianTree, Constraints

p = [i//2 for i in range(1, 128)]
tree = CartesianTree(p, np.geomspace(.1, 10, len(p)))
rng = np.random.default_rng(51)
pinned = BranchSampler(tree, 3)
u, effort = pinned.independent(8, rng)
x, v = tree.state(u[0], energy=4, rng=rng)
assert abs(tree.energy(x, v)-4) < 1.e-9
free = BranchSampler(tree, 2, root_mass=2)
z, work = free.draw(32, rng, limit=None)
q = np.vstack((np.zeros(2), tree.positions(z[0])))
model = Constraints.graph(np.r_[2, tree.m], [(j, i) for i, j in enumerate(p, 1)], [1]*len(p))
w = model.velocity(q, 4., rng, centred=True)
assert np.linalg.norm(model.momentum(q, w)[1]) < 1.e-10
```

The target is $D^p$ against independent uniform unit directions in zero field with $D$ from [the constraint determinant](mechanics.md). Directions are in child order. The default `power=.5` gives intrinsic volume. `root_mass=None` pins vertex zero, and a positive root mass divides out translations. A free tree still uses its ordinary parent list. Choose any origin for the first free position. The local exterior tables support dimensions 2, 3 and 4. In higher dimensions use the chain or whole-tree routes in [mechanics](mechanics.md). A large mass range can exceed floating precision. The uniform cost result assumes arithmetic with real numbers.

Cauchy–Binet assigns every edge to one endpoint. With prescribed column counts the assignment is unique, since two would differ by a balanced orientation on a nonempty forest. Each assignment contributes inverse masses times squared local volumes. A connected cluster stores the exterior products at at most two open vertices, grouped by the number of rods assigned there. On joining, wedge the two factors at the common vertex. The squared projection for a pair of counts $i,j$ is at most one and has relative rotation mean $\binom{k-i}{j}/\binom{k}{j}$. This follows by summing the squared minors of a random orthonormal frame. It gives deterministic first moments in every state.

If $P_{ij}$ is the joined contribution and $X_i,Y_j$ the child contributions, $P_{ij}\le X_iY_j$. For target weights $M_{ij}$ choose $a_i b_j\ge M_{ij}$. Draw both children with the corresponding weighted sums raised to power $p$. Accept with probability $(\sum M_{ij}P_{ij}/((a^TX)(b^TY)))^p$. Multiplication gives the desired density. A failed trial regenerates both inputs. Only surplus successes of the identical distribution can be reused.

* `draw(count,rng,limit=...)` uses first moments to choose weights. A budget overrun raises an exception. With `limit=None` and at least three outputs, `exp(work["log_estimate"])` estimates $\mathbb E D^p$ without bias in the ideal model. The logarithm itself is biased. Multiply the estimate by the coarea constant in the sampling paper to obtain kinetic volume for $p=1/2$.
* For $m$ requested samples let $T$ be the trial of success $m$ at a join. Summing the negative binomial probabilities gives $\mathbb E[(m-1)/(T-1)]=q$ and $\mathbb E[(m-1)(m-2)/((T-1)(T-2))]=q^2$, where $q$ is the local acceptance. A stream's successes have the target law independently of its indicator pattern. Induction gives independence of the patterns at different joins. Thus acceptance estimates multiply with the leaf normalizations, and the relative second moment is bounded by $(1+1/(m-2))^{n-1}$. This can be large even when draws are inexpensive. Never infer unbiased volume from completed runs selected by a cap.
* `independent` tries the cheap weights, then uses fresh median estimates of partial power integrals and doubled budgets on failure. It returns a bound on charged join trials and the restart count. Completion depends only on preliminary data and indicator patterns, preserving the sample law. The separate polynomial cost proof uses a balanced decomposition, estimates of partial integrals and this restart rule. It does not guarantee that a chosen finite budget suffices.

## A variance on Gram sections

```python
from linkage_lab import Pinned, GramProfile, tree_profile
p = [0, 1, 1]
g = Pinned([1, 1, 1], [(a, i) for i, a in enumerate(p, 1)], [1, 1, 1])
out = GramProfile(g, 1).profile(100)
fast = tree_profile(p, 100, rational=True)
from fractions import Fraction
assert abs(out["variance"] - float(Fraction(fast["variance"]))) < 1.e-12
assert fast["overlap"] == "5/4" and fast["overlap_supremum"] == 3
```

`GramProfile` requires a full-rank positive definite section, including the distinguished unit vector. It computes first and third Gaussian chaos variances in whitened coordinates by projecting onto the complement of the affine normals. `statistic` acts on symmetric Gaussian fluctuations in that section. For a zero-field pinned tree the same coefficient is

$$v=\frac2k\left(\frac{2n^3}3-n-1+\frac4{3n}+B\right),
\qquad B=\sum_v\sum_{e<f\text{ incident at }v}r_{ve}r_{vf}.$$

Here $r_{ve}$ is the share of inverse mass at the endpoint, with zero inverse mass at the pin. Randomly assign edges to endpoints with these probabilities. The expected count of colliding unordered pairs is $B$. Ratios on moving edges can vary independently, so the range closure has minimum zero and maximum the optimal deterministic assignment. At each vertex, given ownership of the incoming edge, sort the changes in child scores and test each count of retained outgoing edges. This gives the supremum in $O(n\log(n+1))$ work. When positive it can be approached but is never attained. `rational=True` preserves the finite variance and sharp interval endpoints as rational strings. The Gaussian total variation field `prediction` is asymptotic. It is not a certified finite-dimensional distance.

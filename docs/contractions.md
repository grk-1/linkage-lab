# Absolute sums on sequences and trees

For a signed rational amplitude $f$ on a finite product, the target is
$Z=\sum_w |f(w)|$. Each class gives rational bounds `lower` and `upper` with ratio at most $1+\varepsilon$ when $Z>0$. Both are zero if every amplitude vanishes. For positive $Z$, `sample` draws independent label tuples from $|f|/Z$ by rejection and reports the number of complete proposals. The proof assumes independent uniform bits. The implementation uses Python's seeded random generator and integer interval draws. Pass a `random.Random` object to continue a stream. Reusing an integer seed replays a stream.

## A signed sum over a long record

```python
from fractions import Fraction as Q
from linkage_lab import WordLaw

M = [[[Q(x, 100) for x in row] for row in a]
     for a in ([[38, 7], [10, 42]], [[49, 6], [13, 35]])]
d = Q(1, 10**40)
law = WordLaw([d, -d], [M]*40, [1, 1], epsilon="1/5")
assert 0 < law.lower <= law.upper <= Q(6, 5)*law.lower
pair, = law.disagreement(1, seed=32)
assert law.amplitude(pair[0]) > 0 > law.amplitude(pair[1])
```

A layer holds one matrix per symbol. Entry $(i,j)$ gives the probability of that symbol and the transition to $j$ from $i$. The row sums over symbols and successor states must equal one for a stochastic interpretation. The class permits arbitrary signed rectangular matrices, with successive dimensions matched. Here the two initial distributions differ by $(d,-d)$ and share all transitions. For distinct models concatenate their initial rows with the second negated, use block diagonal matrices and stack the terminal columns. Divide both bounds by two for total variation. For a general absolute sum use the two endpoints as returned.

For a nonzero difference of probability distributions, `disagreement` samples independent positive and negative residuals. This is the conditional disagreement of a maximal coupling. Draw a word from the first model and keep it in both coordinates with probability $\min(1,Q(w)/P(w))$. Otherwise draw an independent negative residual for the second coordinate. The probability of agreeing is $\sum_w\min(P(w),Q(w))$. The function checks zero signed sum. Validation of the probabilistic interpretation belongs to the caller.

## Bilinear maps and different hierarchies

```python
from fractions import Fraction as Q
from linkage_lab import TensorLaw, align_trees

leaf = [[Q(7, 8), Q(1, 8)], [Q(1, 8), Q(7, 8)]]
copy = [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
prior = [[[Q(3, 8), Q(1, 8)], [Q(1, 8), Q(3, 8)]]]
a = ([leaf]*4, [(0, 1, copy), (2, 3, copy), (4, 5, prior)], [1])
b = ([leaf]*4, [(0, 2, copy), (1, 3, copy), (4, 5, prior)], [1])
law = align_trees([a, b], max_rank=4)
assert law.lower/2 == law.upper/2 == Q(9, 64)
assert max(law.ranks) == 4
samples, attempts = law.sample(5, seed=500)
P, R = TensorLaw(*a), TensorLaw(*b)
assert all(law.amplitude(w) == P.amplitude(w)-R.amplitude(w) for w in samples)
for query in law.readouts:
    lo, hi = law.bounds(query)
    assert lo <= 1 <= hi
```

A leaf lists one vector per observed label. Join $j$ creates vertex $n+j$ from two distinct unused vertices. The third entry in a join is indexed by output, left input and right input. It sends $(x,y)$ to $(x^T T_i y)_i$. The last argument is the linear readout. Use integers, fractions or rational strings. Floating inputs stand for their binary values. Leaf weights may be incorporated by multiplying the corresponding leaf vectors. A single model with an arbitrary readout can be passed directly to `TensorLaw`. Call `bounds(query)` to reuse all internal calculations for other readouts.

`align_trees(models, hierarchy=None, coefficients=None, max_rank=16, ...)` accepts a list of such triples with common labelled leaves. By default it forms the difference of two trees on the first tree's hierarchy. Alternatively, give a list of child pairs and one rational coefficient per model. The construction computes simultaneous row ranks in node order and returns one readout per model. The sum of the individual Gram matrices corresponds to concatenating the rows of all outputs, so positive rescaling of the separate inner products does not affect the coefficients. Exceeding the chosen rank cap raises an exception for that hierarchy. It makes no claim about a different hierarchy.

At each node, try the original leaf labels or pairs of child basis assignments. A linear dependence at a child holds for every exterior assignment, including every assignment at its sibling. Consequently these candidate rows span all rows. Compute a dot product of two rows by fixing the two candidate assignments and summing over common exterior labels in the doubled original tree. Off the cluster each leaf contributes a sum of outer products. Each join in the doubled tree applies the tensor product of the two copies of its map. Elimination on this small Gram matrix gives coefficients for the new bilinear map. This avoids expanding a probability table or contracting one topology against a different one. Any other common representation has dimension at least the row rank at that cut because each outside assignment is a linear query. The zero space uses one dummy zero coordinate in code.

## Why compression preserves the law

Each stored list replaces an absolute sum $A(z)=\sum_i|z x_i|$ by $H(z)=\sum_G|z\sum_{i\in G}\pm x_i|$, with $H\le A\le K H$ for every query. Choose basis columns from signed sums of the originals by taking signs of a nonzero residual coordinate, eliminating that coordinate and repeating. If $v_i$ are oriented coordinates in this basis, bound the relative loss by

$$\rho=\sum_G\sum_{i\in G}\left\|v_i-\lambda_i\sum_{j\in G}v_j\right\|_1,\qquad
\lambda_i=\|v_i\|_\infty/\sum_{j\in G}\|v_j\|_\infty.$$

Indeed the absolute value of any basis query is at most $A(z)$. The triangle inequality gives $A-H\le \rho A$. For rank above two the code rounds each group's loss upward in a common integer unit before using $K=1/(1-\rho)$. Refinement decreases the possible within-cell spread to zero. In rank two each cell occupies a contiguous arc. At the normal to its vector sum all other arcs have constant sign. Two determinants and a prefix sum give the denominator, and summing absolute determinants within this cell gives the loss. The maximum occurs on such a normal by linearity of the denominator and subadditivity of the numerator on each intervening cone. Only failing cells are bisected. The sharp worst-case list size in rank two is of order $1/\sqrt{K-1}$ for a prescribed factor $K>1$ close to one.

On a word, suffix support functions evaluated at each prefix specify the proposal. The local factors telescope. On a tree the downward traversal carries a list $C$ of functionals. To propose the left subtree compress all $x\mapsto cB(x,y)$ with $c\in C$ and stored right values $y$. For the right subtree substitute the sampled original $x$ into $B$. If $W$ is the stored absolute sum at this node and $V$ the sum after compressing the left queries, then $V\le K_{\rm up}W$. On the sampled left input the right total is at most $K_{\rm down}$ times its compressed left weight. Multiplying the child bounds cancels the latter weight. Induction bounds $|f(w)|/q(w)$ by the stored root sum times the product of the factors, where $q$ is the proposal probability. Zero queries remain zero. Rejection using this bound and the uncompressed amplitude gives the required distribution. The implementation uses the certified upward factors and a common bound for each downward factor.

All lists are finite. The polynomial complexity theorem fixes width and permits polynomially many rows. `max_rows` is a practical ceiling on combinations at a contraction. A smaller tolerance or larger rank may require an increase. These classes implement the rational absolute first power. The general integration proof for other fixed powers and sphere inputs is separate. See [comparisons](flagships.md) for the gains and limits on structured instances.

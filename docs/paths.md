# Sharp sampling thresholds on a path

Use `path_readings` for the two-end resolvent. The wall is joined to vertex 1 through the first resistance. Resistance is the reciprocal of conductance. In the pendulum parametrization it is squared length divided by tension. Inputs run from vertex 1 to the far end. With $M$ the mass diagonal and $K$ the grounded stiffness, set $A=M^{-1/2} K M^{-1/2}$. Restrict $(A+sI)^{-1}$ to both ends. Each reading stores its two diagonal entries $a,b$ and **the square** of its positive off-diagonal entry $c$. This keeps rational mechanical inputs rational.

```python
from fractions import Fraction as Q
from linkage_lab import path_readings, recover_path
m = [1, 5, 3, 2, 4, 3]
r = [2, 1, 6, 2, 5, 1]
s = [Q(j, 7) for j in (5, 4, 1, 8, 12)]
readings = path_readings(m, r, s)
fit = recover_path(s, readings)
assert fit["masses"] == list(map(str, m))
assert fit["squared_lengths"] == list(map(str, r))
```

For $D$ edges between sensors any $\max(2,D)$ distinct nonnegative shifts suffice, with no length bound on competing paths. Some paths require this many. The inverse normalizes the first mass to one, so a common change of mass and stiffness leaves the readings unchanged. The raw function accepts shifts in any order. `recover_sweep` also uses this inverse when there is a single distinct terminal, in its own channel format starting at zero.

By the determinant formulas, $P=1/c$, $Q=a/c$, $T=b/c$, $U=(ab-c^2)/c$ are determinants of the path, two end deletions and the interior, with a common normalization. Interpolate $U,Q-sU,T-sU$ of degree at most $D-1$, then recover $P=(QT-1)/U$. A common multiplication by $c(s_1)$ gives rational coefficients and replaces 1 by $c(s_1)^2$ in the numerator. The ratio $T/P$ yields a continued fraction. Reject inconsistent data by checking divisibility, positivity and every reading. Failure can indicate an insufficient number of shifts.

For exclusion of longer orders put $W(x)=\prod_j(x+s_j)$. In the inner product with matrix $W(A)^{-1}$ the moments between the two end vectors are known through degree $D$ by partial fractions. For $D\ge2$ the cross moment of degree $D+1$ is also known because the ends are nonadjacent. At even $D$ a rank test distinguishes the two orders. At odd $D=2k-1\ge3$, project $A^k e_1,A^k e_n$ off the end powers of orders below $k$. Their residual inner product is zero at order $2k$ and strictly positive on longer paths. There it is a positive multiple of the inverse corner of the middle principal block of $W(A)$. Conjugating by alternating signs gives a product of tridiagonal matrices with nonnegative minors. Cauchy–Binet gives a strictly positive shifted minor, and the signs cancel in the inverse corner. At $D=1$ two readings distinguish the constant $U$ from every strictly increasing interior determinant. See *Sharp numbers of resolvent shifts for chains of unknown length* for the proof and reversal construction at one fewer shift.

## A longer chain with the same tip data

One-end compliance is a different input. Use the **opposite order**, measured tip to clamp. See [reduction and recovery](algorithms.md). With $n$ masses, $2n+1$ scalar readings are sharp, or $2n$ if the tip mass is given. A common upper bound $n$ saves another reading. At the last insufficient count, the following construction works for every path.

```python
from fractions import Fraction as Q
from linkage_lab import longer_path

def value(m, r, s):
    z = Q(0)
    for a, b in zip(reversed(m), reversed(r)):
        z = 1/(s*a+1/(b+z))
    return z

m, r = [1, 2, 3], [1, 2, 1]
a, b = longer_path(m, r, range(5), keep_end_mass=True)
assert a[0] == 1 and len(a) == 4
assert all(value(m, r, s) == value(a, b, s) for s in range(5))
assert value(m, r, 5) != value(a, b, 5)
```

For $Z=N/H$, write $P(s)=\prod_j(s_j-s)$ and solve $UH-NV=P$ with $\deg V<n$. The two columns of the continued fraction matrix have determinant one and give the needed polynomial inverse. Replace $Z$ by $((s+a)N+tU)/((s+a)H+tV)$ for $a>0$ with $H(-a)\ne0$. The new pole near $-a$ has residue $tP(-a)/H(-a)^2+O(t^2)>0$ for sufficiently small positive $t$. Old poles remain simple with positive residues. With at most $2n-1$ shifts the leading term at infinity is preserved. Halving terminates by positivity of the Stieltjes continued fraction. `longer_path` returns fractions and replays all values. Witness coefficients can grow large. Use bit lengths or rational arithmetic for inspection if decimal conversion hits a Python digit limit.

See [the path comparison](../benchmarks/paths.py) and [raw readings summary](../benchmarks/paths.json). At 129 masses an independent subtree-current computation matched every two-end value at 128 shifts. Median inverse time was 0.609 s over three trials. The 24-mass tip calculation constructed a 25-mass competitor at 48 shifts and another at 47 with the tip mass preserved. The largest denominator in the first construction used 35,943 bits. Both competitors differed at the next integer shift. These counts concern paths. For branching trees the [segment procedure](inverse.md) still gives a sufficient count.

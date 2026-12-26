# Certified recovery with measurement error

Let a positive scalar or matrix measure live on a union of closed intervals. You want its integral against a positive function $f$. For each reading the true integral against $k_i$ may have any symmetric additive error between plus and minus the integral against a nonnegative $e_i$, in positive semidefinite order. For positive measurements, relative budgets mean $e_i=\epsilon_i k_i$. The common measure couples all readings.

The minimax relative error among **all** estimators of this target from this fixed experiment is the minimum over real coefficients of

$$\max_x \left(\left|1-\sum_i c_i k_i(x)/f(x)\right|+\sum_i |c_i| e_i(x)/f(x)\right).$$

A minimizing linear combination attains the bound. Integration gives the upper estimate. For the reverse, split each coefficient into positive and negative parts and take both residual signs. A convex combination of active signed constraints at an optimum has zero directional derivative on positive variables and nonnegative derivative on zero variables. Otherwise separation gives a feasible descent direction. At most $2m+1$ constraints suffice for $m$ measurements. Their weights give the lower witness described below.

## A noisy spectral gap problem

```python
from fractions import Fraction as Q
from linkage_lab import SpectralRecovery

p = SpectralRecovery.resolvent([(0,1),(5,8)], shifts=[1,2,3,9], target=4,
    relative=[".0001",".02",".0002",".0001"], mass=True)
c = p.solve("1e-6")
assert p.verify(c)
assert c.upper < Q(757,1000000)
# With mass=True the normalization goes first. Here the measure is a unit atom at 6.
answer = c.apply([1, Q(1,7), Q(1,8), Q(1,9), Q(1,15)])
assert abs(10*answer-1) <= c.upper
```

Use `target=None, mass=False` to estimate the unknown total mass. With `mass=True` the normalization is a noiseless observation. For exact recovery at the measurement nodes the returned upper bound may still be positive by the requested tolerance. A matrix input to `apply` should be a NumPy array. Use object arrays of fractions for rational arithmetic.

## General spectral functions

Supply the ratios $k_i/f$ and $e_i/f$ using a common strictly positive polynomial denominator. Coefficients start with the constant term. Here the target is $1+x^2$, and the readings are the mass and the first moment. The latter has error at most one per cent of that moment.

```python
from linkage_lab import SpectralRecovery
p = SpectralRecovery([(0,2)], [[1],[0,1]], [1,0,1], errors=[[0],[0,".01"]])
c = p.solve("1e-5")
print(float(c.lower), float(c.upper), c.weights)
assert p.verify(c)
```

This representation allows signed or repeated kernels, multiple bands and isolated spectral points. It also covers polynomial moments, known linear combinations and real and imaginary parts of complex frequency readings. For $\int (x+a+ib)^{-1}$ use numerators $x+a$ and $-b$ over $(x+a)^2+b^2$, with the target also divided out. A full complex observation in this use gives separate real scalar kernels. Arbitrary complex noise correlations require separate analysis.

## Replay a proof

From the source root run `python -m examples.verify_recovery` to check both bounds in all three saved experiments with the core installation. Pass a replacement JSON file as an argument to validate its certificates against the same fixed specifications. The checker ignores any experiment changes in the replacement file.

The solver maximizes one minus the predicted error on a finite spectral support by rational simplex pivots, then checks both polynomial inequalities over every interval by Bernstein subdivision. A violating point adds constraints using dual simplex. The output contains coefficients and an upper bound for the continuous problem. The lower bound uses atoms `(x, sign, weight)`. Divide the weight by $f(x)$ to form the system with that sign. The two measures have target sum one and target difference equal to the lower bound. For every reading the difference of integrals is at most the sum of permitted errors, so they can give identical data. An error-free mass reading makes their masses equal. Rescale both together to any desired nonzero normalization.

`verify` checks these inequalities without trusting the optimizer. A rational certificate may be stored as integer and fraction strings.

```python
from linkage_lab import RecoveryCertificate, SpectralRecovery
p = SpectralRecovery([(1,3)], [[2]], errors=[["1/5"]])
c = p.solve()
proof = RecoveryCertificate(tuple(map(str,c.weights)), str(c.lower), str(c.upper),
                            tuple(tuple(map(str,t)) for t in c.atoms))
assert p.verify(proof)
```

If a pivot, subdivision or exchange budget is exhausted, the call raises `ArithmeticError`. Polynomials with an interior zero at a point never reached by subdivision may resist a nonnegativity check. Split the interval there if rational. For high degrees, large coefficient heights or many measurements, exact pivots can be expensive. The algorithm certifies a fixed experiment. For measurement-specific matrix intervals see [mixed records](identification.md) or [affine constraints](ports.md).

## Mechanical and algebraic checks

`rotor_test` takes body inertias about the pin in frames with axis 3 along a common bar. The separate end inertia is end mass times squared bar length. Use the free, three-dimensional model of independently turning marked rigid bodies.

```python
from linkage_lab import rotor_test
a = [[3,0,0],[0,4,0],[0,0,5]]
b = [[4,0,0],[0,4,0],[0,0,5]]
assert rotor_test([a,b,b],1).verdict == "integrable"
assert rotor_test([a,b,a],1).verdict == "nonintegrable"
```

Axial symmetry of all but one tensor suffices. Two anisotropic tensors among principal-axis bodies obstruct rational completeness. The two-plate test permits mixed moments, and the quartic resultant for positive definite oblique pairs uses SymPy. A failed sufficient test is inconclusive. Negative decisions also exclude rational completeness after adding a rational potential and a closed rational magnetic form.

For affine rational vector fields over the rationals install `.[algebra]`. Build SymPy expressions directly. Keep untrusted strings out of the expression builder.

```python
from importlib.util import find_spec
if find_spec("sympy") and find_spec("flint"):
    import sympy as sp
    from linkage_lab import integral_test
    x,y = sp.symbols("x y")
    r = integral_test([x,y],[x,y],5,[3,2],integrals=[x/y])
    assert r.certified
    assert r.jet_rank+r.relation_rank == r.columns
```

The library checks the proposed generators by symbolic differentiation. A full rank sum certifies that every rational integral with numerator and denominator within the specified total degree belongs to their field, even with complex coefficients. The modular calculation proves nonvanishing of minors. A deficit is inconclusive. Try another regular point or prime. For $N$ monomials it stores dense matrices with at least $N^2$ entries. The default cap is 2,500 monomials. The [field examples](../benchmarks/fields.py) include the reduced hinge equations and Hénon–Heiles flow.

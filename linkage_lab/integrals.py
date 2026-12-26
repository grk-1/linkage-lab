"""Bounded-degree rational first integrals by certified modular jet ranks.

Optional dependencies: sympy and python-flint. Expressions are constructed
by the caller using SymPy's API. Never parse untrusted symbolic input.
"""
from dataclasses import dataclass
from math import comb
from itertools import combinations_with_replacement
from numbers import Integral
import numpy as np


@dataclass(frozen=True)
class IntegralTest:
    dimension: int
    degree: int
    columns: int
    jet_rank: int
    relation_rank: int
    prime: int
    point: tuple

    @property
    def certified(self):
        """All rational integrals of this degree belong to the given field."""
        return self.jet_rank+self.relation_rank == self.columns


def _powers(n, d):
    for k in range(d+1):
        for ix in combinations_with_replacement(range(n), k):
            yield tuple(ix.count(i) for i in range(n))


def _polynomials(variables, field, integrals):
    import sympy as sp
    x = tuple(variables)
    if len(set(x)) != len(x) or any(not isinstance(t, sp.Symbol) for t in x):
        raise ValueError("Use distinct SymPy coordinate symbols")
    if not x or len(field) != len(x):
        raise ValueError("One velocity per coordinate required")

    def split(f):
        if not isinstance(f, (sp.Expr, Integral)):
            raise TypeError("Build expressions from symbols and integers")
        if isinstance(f, sp.Expr) and f.has(sp.Float):
            raise ValueError("Floating coefficients cannot certify a field")
        return tuple(sp.Poly(h, *x, domain=sp.QQ) for h in sp.fraction(sp.cancel(f)))

    pairs = [split(f) for f in field]
    common = sp.Poly(1, *x, domain=sp.QQ)
    for _, b in pairs:
        common = common.lcm(b)
    flow = [u*common.exquo(v) for u, v in pairs]
    candidates = [split(f) for f in integrals]
    for a, b in candidates:
        diff = sum(v*(a.diff(u)*b-a*b.diff(u)) for u, v in zip(x, flow))
        if not diff.is_zero:
            raise ValueError("Proposed generator is not a first integral")
    return flow, candidates


def _mod(q, prime):
    return int(q.p)*pow(int(q.q), -1, prime) % prime


def _eval(poly, point, prime):
    result = 0
    for power, c in poly.terms():
        z = _mod(c, prime)
        for x, e in zip(point, power):
            z = z*pow(x, e, prime) % prime
        result += z
    return result % prime


def _jet(flow, powers, point, p):
    """Normalized derivatives of monomials by convolution in F_p[[t]]."""
    n, m = len(point), len(powers)
    zero = (0,)*n
    coords = [tuple(int(i == j) for i in range(n)) for j in range(n)]
    needed = {zero, *coords}
    polys = []
    for poly in flow:
        row = []
        for e, coeff in poly.terms():
            row.append((e, _mod(coeff, p)))
            while e not in needed:
                needed.add(e)
                i = next(i for i, a in enumerate(e) if a)
                e = e[:i]+(e[i]-1,)+e[i+1:]
        polys.append(row)
    arr = {e: np.zeros(m, dtype=np.int64) for e in needed}
    arr[zero][0] = 1
    for x, e in zip(point, coords):
        arr[e][0] = x % p
    def factors(e):
        i = next(j for j, a in enumerate(e) if a)
        return arr[coords[i]], arr[e[:i]+(e[i]-1,)+e[i+1:]]
    pairs = [(arr[e], *factors(e)) for e in sorted(needed, key=sum) if sum(e) > 1]
    for k in range(m):
        for result, left, right in pairs:
            result[k] = (left[:k+1] @ right[k::-1]) % p
        if k+1 < m:
            inv = pow(k+1, -1, p)
            for x, poly in zip(coords, polys):
                arr[x][k+1] = sum(c*int(arr[e][k]) for e, c in poly)*inv % p
    rows = []
    for e in powers:
        if e not in arr:
            a, b = factors(e)
            arr[e] = np.convolve(a, b)[:m] % p
        rows.append(arr[e].tolist())
    return rows


def integral_test(variables, field, degree, point, *, integrals=(), prime=1000003,
                  max_columns=2500):
    """Verify that a proposed subfield contains all degree-bounded ratios.

    Use rational vector fields over Q in affine coordinates. The numerator
    and denominator of the tested integrals may have arbitrary complex
    coefficients. The bound applies to each total degree separately.
    Failure to saturate is inconclusive. Every candidate is differentiated
    symbolically before a single finite-field rank calculation is trusted.
    """
    import sympy as sp
    from flint import nmod_mat
    x = tuple(variables)
    if type(degree) is not int or degree < 0:
        raise ValueError("Use a nonnegative integer degree")
    m = comb(len(x)+degree, degree)
    if m > max_columns:
        raise ValueError(f"Need {m} jet columns. Check memory before raising max_columns")
    if type(prime) is not int or prime <= m or prime >= 2**63 or not sp.isprime(prime):
        raise ValueError("Use a machine word prime greater than the jet length")
    if m*(prime-1)**2 >= 2**63:
        raise ValueError("Use a smaller prime to avoid convolution overflow")
    point = tuple(point)
    if len(point) != len(x) or any(type(t) is not int for t in point):
        raise ValueError("Use one Python integer per coordinate")
    point = tuple(t % prime for t in point)
    flow, candidates = _polynomials(x, tuple(field), integrals)
    powers = list(_powers(len(x), degree))
    index = {e: j for j, e in enumerate(powers)}
    relations = []
    for a, b in candidates:
        av, bv = _eval(a, point, prime), _eval(b, point, prime)
        for e in _powers(len(x), degree-int(max(a.total_degree(), b.total_degree()))):
            row = [0]*m
            for f, v in [(a, bv), (b, -av)]:
                for power, c in f.terms():
                    j = index[tuple(r+s for r, s in zip(power, e))]
                    row[j] = (row[j]+_mod(c, prime)*v) % prime
            relations.append(row)
    relation_rank = nmod_mat(relations, prime).rank() if relations else 0
    jet_rank = nmod_mat(_jet(flow, powers, point, prime), prime).rank()
    if jet_rank+relation_rank > m:
        raise ArithmeticError("Inconsistent rank bounds")
    return IntegralTest(len(x), degree, m, jet_rank, relation_rank, prime, point)

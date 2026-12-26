"""Rational minimax recovery of a positive spectral observable.

Only k_i/f and e_i/f enter. Supply polynomial numerators and one common
positive denominator, in ascending powers. No floating optimizer is used.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb
from .ports import _q


def _value(a, x):
    y = Q(0)
    for k in reversed(a):
        y = x*y+k
    return y


def _mul(a, b):
    c = [Q(0)]*(len(a)+len(b)-1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            c[i+j] += u*v
    return c


def _bernstein(p, a, b):
    """Power basis in x to Bernstein basis on [a,b]."""
    n = len(p)-1
    v = [sum(p[j]*comb(j, i)*a**(j-i) for j in range(i, n+1))
         *(b-a)**i/comb(n, i) for i in range(n+1)]
    return tuple(sum(v[i]*comb(j, i) for i in range(j+1)) for j in range(n+1))


def _check(p, intervals, depth, strict=False):
    """None proves positivity. Otherwise return a violating rational point."""
    def segment(a, b, v, budget):
        if min(v) > 0 or (not strict and min(v) == 0):
            return
        if v[0] < 0 or (strict and not v[0]):
            return a
        if v[-1] < 0 or (strict and not v[-1]):
            return b
        if not budget:
            raise ArithmeticError("Bernstein subdivision unresolved. Increase depth or relax tolerance.")
        mid = (a+b)/2
        left, right = [v[0]], [v[-1]]
        while len(v) > 1:
            v = [(x+y)/2 for x, y in zip(v, v[1:])]
            left.append(v[0])
            right.append(v[-1])
        if v[0] < 0 or (strict and not v[0]):
            return mid
        first = segment(a, mid, left, budget-1)
        if first is not None:
            return first
        return segment(mid, b, right[::-1], budget-1)

    for a, b in intervals:
        x = segment(a, b, _bernstein(p, a, b), depth)
        if x is not None:
            return x


class _Tableau:
    """Bland's rule on a rational dictionary, adding cuts by dual simplex."""

    def __init__(self, n, limit):
        self.nonbasic = list(range(n))
        self.basic, self.rows, self.rhs = [], [], []
        self.cost = [Q(1)]+[Q(0)]*(n-1)
        self.value, self.limit = Q(0), limit

    def add(self, row, bound):
        n = len(self.cost)
        a = [row[j] if j < n else Q(0) for j in self.nonbasic]
        for b, z, w in zip(self.basic, self.rows, self.rhs):
            if b < n and row[b]:
                a = [u-row[b]*v for u, v in zip(a, z)]
                bound -= row[b]*w
        self.rows.append(a)
        self.rhs.append(bound)
        self.basic.append(n+len(self.basic))

    def pivot(self, i, j):
        if not self.limit:
            raise ArithmeticError("Pivot budget exhausted")
        self.limit -= 1
        line = self.rows[i]
        a, line[j] = line[j], Q(1)
        line = self.rows[i] = [u/a for u in line]
        t = self.rhs[i] = self.rhs[i]/a
        for h, row in enumerate(self.rows):
            if h == i or not row[j]:
                continue
            v, row[j] = row[j], Q(0)
            self.rhs[h] -= t*v
            self.rows[h] = [x-v*y for x, y in zip(row, line)]
        v, self.cost[j] = self.cost[j], Q(0)
        self.cost = [x-v*y for x, y in zip(self.cost, line)]
        self.value += v*t
        self.nonbasic[j], self.basic[i] = self.basic[i], self.nonbasic[j]

    def optimize(self):
        while min(self.rhs) < 0:
            i = min((i for i, w in enumerate(self.rhs) if w < 0), key=self.basic.__getitem__)
            j = min((self.cost[j]/u, self.nonbasic[j], j)
                    for j, u in enumerate(self.rows[i]) if u < 0)[2]
            self.pivot(i, j)
        while max(self.cost) > 0:
            j = min((j for j, w in enumerate(self.cost) if w > 0), key=self.nonbasic.__getitem__)
            i = min((self.rhs[i]/row[j], self.basic[i], i)
                    for i, row in enumerate(self.rows) if row[j] > 0)[2]
            self.pivot(i, j)
        n = len(self.cost)
        primal = [Q(0)]*n
        for b, x in zip(self.basic, self.rhs):
            if b < n:
                primal[b] = x
        dual = [(j-n, -v) for j, v in zip(self.nonbasic, self.cost) if j >= n and v]
        return primal, dual


@dataclass(frozen=True)
class RecoveryCertificate:
    """Rational weights, worst-error bracket and signed lower witnesses.

    atoms holds (spectral point, sign, positive weight). Divide each weight
    by the target kernel at that point to form the two scalar measures.
    """
    weights: tuple
    lower: Q
    upper: Q
    atoms: tuple

    def apply(self, values):
        """Combine scalar observations or arrays in their original order."""
        values = list(values)
        if len(values) != len(self.weights):
            raise ValueError("Provide one observation per weight")
        return sum(c*y for c, y in zip(self.weights, values))


class SpectralRecovery:
    """Certified worst-case relative recovery for fixed noisy spectral data.

    On each closed interval use k_i/f = numerators[i]/denominator
    and e_i/f = errors[i]/denominator with the same polynomials.
    The target f must be positive. All coefficients and endpoints must
    be rational. A one-point interval represents an isolated spectral value.
    """

    def __init__(self, intervals, numerators, denominator=(1,), errors=None, *, depth=48):
        self.intervals = tuple((_q(a), _q(b)) for a, b in intervals)
        if (not self.intervals or any(a > b for a, b in self.intervals)
                or type(depth) is not int or not 1 <= depth <= 256):
            raise ValueError("Use closed intervals and a subdivision depth from 1 to 256")
        self.depth = depth
        nums = list(numerators)
        errors = [(0,)]*len(nums) if errors is None else list(errors)
        if not nums or len(errors) != len(nums):
            raise ValueError("Use one error polynomial per reading")
        polys = [tuple(map(_q, p)) for p in [denominator, *nums, *errors]]
        if not all(polys):
            raise ValueError("Empty coefficient list")
        n = max(map(len, polys))
        D, *data = (p+(Q(0),)*(n-len(p)) for p in polys)
        self.D, self.k, self.e = D, tuple(data[:len(nums)]), tuple(data[len(nums):])
        if (_check(D, self.intervals, depth, True) is not None
                or any(_check(p, self.intervals, depth) is not None for p in self.e)):
            raise ValueError("Denominator must be positive and errors nonnegative")

    @classmethod
    def resolvent(cls, intervals, shifts, target, *, relative=None, mass=True, depth=48):
        """Responses at shifts with relative error budgets. None targets total mass.

        When mass=True the first input is the error-free normalization,
        followed by readings in shift order. Use mass=False for mass recovery.
        """
        intervals = [(_q(a), _q(b)) for a, b in intervals]
        shifts = list(map(_q, shifts))
        err = [Q(0)]*len(shifts) if relative is None else list(map(_q, relative))
        if (not intervals or len(err) != len(shifts) or any(e < 0 for e in err)
                or type(mass) is not bool):
            raise ValueError("Check intervals, error count and relative budgets")
        f = [Q(1)] if target is None else [_q(target), Q(1)]
        if any(a+s <= 0 for a, b in intervals for s in shifts+f[:-1]):
            raise ValueError("Use admissible shifts and target")
        def product(skip):
            poly = [Q(1)]
            for j, s in enumerate(shifts):
                if j != skip:
                    poly = _mul(poly, [s, Q(1)])
            return poly
        D = product(-1)
        nums = [_mul(f, product(i)) for i in range(len(shifts))]
        errors = [[e*v for v in u] for u, e in zip(nums, err)]
        if mass:
            nums.insert(0, _mul(f, D))
            errors.insert(0, [Q(0)])
        return cls(intervals, nums, D, errors, depth=depth)

    def _ratios(self, x):
        d = _value(self.D, x)
        return tuple((_value(k, x)/d, _value(e, x)/d) for k, e in zip(self.k, self.e))

    def _violations(self, coeffs, upper):
        for sign in (-1, 1):
            p = [(upper-sign)*d+sum(c*(sign*a)-abs(c)*b
                 for c, a, b in zip(coeffs, u, v))
                 for d, u, v in zip(self.D, zip(*self.k), zip(*self.e))]
            yield _check(p, self.intervals, self.depth)

    def verify(self, certificate):
        """Replay both bounds over the stated spectrum without optimization."""
        w = tuple(map(_q, certificate.weights))
        l, u = _q(certificate.lower), _q(certificate.upper)
        if len(w) != len(self.k) or not 0 <= l <= u <= 1:
            return False
        total = Q(0)
        defect = [Q(0)]*len(w)
        budget = [Q(0)]*len(w)
        gap = Q(0)
        for x, sign, z in certificate.atoms:
            x, sign, z = map(_q, (x, sign, z))
            if z <= 0 or sign not in (-1, 1) or not any(a <= x <= b for a, b in self.intervals):
                return False
            total += z
            gap += z*sign
            for j, (r, d) in enumerate(self._ratios(x)):
                defect[j] += z*sign*r
                budget[j] += z*d
        if total != 1 or gap != l or any(abs(x) > y for x, y in zip(defect, budget)):
            return False
        return all(x is None for x in self._violations(w, u))

    def solve(self, tolerance="1e-6", *, rounds=200, pivots=5000):
        """An exact LP on a growing rational support and continuous sign tests.

        A successful call always checks its certificate. An unresolved sign
        or exhausted budget raises ArithmeticError. Tight tolerances and
        high degrees can require substantial big-integer work.
        """
        tol = _q(tolerance)
        if tol <= 0 or any(type(v) is not int or v < 1 for v in (rounds, pivots)):
            raise ValueError("Use positive tolerance and budgets")
        m = len(self.k)
        tab = _Tableau(2*m+1, pivots)
        points = []
        pending = {a+(b-a)*i/(m+1) for a, b in self.intervals for i in range(m+2)}
        for _ in range(rounds):
            for x in sorted(pending):
                r, e = zip(*self._ratios(x))
                for s in (1, -1):
                    row = [Q(1)] + [v-j*s*u for j in (1, -1) for u, v in zip(r, e)]
                    tab.add(row, Q(1-s))
                    points.append((x, s))
            sol, dual = tab.optimize()
            lower = 1-sol[0]
            upper = min(Q(1), lower+tol)
            w = tuple(sol[j+1]-sol[j+1+m] for j in range(m)) if upper < 1 else (Q(0),)*m
            pending = set(self._violations(w, upper))-{None}
            if pending:
                continue
            scale = sum(v for _, v in dual)
            cert = RecoveryCertificate(w, lower, upper, tuple((*points[i], v/scale) for i, v in dual))
            if not self.verify(cert):
                raise ArithmeticError("Failed rational replay")
            return cert
        raise ArithmeticError("Exchange budget exhausted")

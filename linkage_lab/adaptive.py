"""Deterministic continuation from individual real responses over the rationals."""
from fractions import Fraction as Q
from dataclasses import dataclass
import numpy as np

from .ports import _q, _arr, _solve, _eye, _pivots, ProbeBounds


def _null(A):
    """A rational basis of ker A. No numerical rank decision."""
    m, n = A.shape
    if not m or not n:
        return _eye(n)
    try:
        from flint import fmpq, fmpq_mat
    except ImportError:
        gram = A.T @ A
        ix = _pivots(gram, "Column Gram")
        other = [j for j in range(n) if j not in ix]
        out = _eye(n)[:, other]
        if other and ix:
            out[ix] = -_solve(gram[np.ix_(ix, ix)], gram[np.ix_(ix, other)])
        return out
    mat = fmpq_mat([[fmpq(x.numerator, x.denominator) for x in row] for row in A])
    rref, rank = mat.rref()
    ix = []
    j = 0
    for i in range(rank):
        while not rref[i, j]:
            j += 1
        ix.append(j)
        j += 1
    other = [i for i in range(n) if i not in ix]
    out = _eye(n)[:, other]
    for i, pivot in enumerate(ix):
        for j, col in enumerate(other):
            x = rref[i, col]
            out[pivot, j] = Q(-int(x.numerator), int(x.denominator))
    return out


@dataclass(frozen=True)
class Reading:
    """Send direction to the physical system at shift. Retain root to replay."""
    root: Q
    shift: Q
    direction: tuple
    reason: str

    def record(self, output):
        return self.root, self.direction, tuple(output)


class AdaptiveReadings:
    """Plan the next rational solve. Each record is (t, v, R(t*t-a)@v).

    Pass a finite physical band [a,b]. The upper bound is used for final
    validation. Can restart with dependent channels and redundant history.
    Partial histories must be consistent, and are not a feasibility oracle.
    identified means certified by this rank rule. A False result leaves
    open other certificates, e.g. extremal band data.
    """

    def __init__(self, normalization, band, readings=()):
        base = ProbeBounds(normalization, band)
        a, _ = self.band = base.band
        self._M = M = _arr(normalization)
        self.active = ix = _pivots(M, "Input Gram")
        self.input_rank = len(ix)
        self._size = p = len(M)
        cols = M[np.ix_(ix, ix)]
        self._roots = []
        self._records = []
        for t, v, y in readings:
            t = _q(t)
            if t <= 0 or t in self._roots:
                raise ValueError("Distinct positive roots required")
            self._roots.append(t)
            self._records.append((t, _arr(v, (p,)), _arr(y, (p,))))
        self.fit = None
        self.slopes = None
        self.identified = False
        m = len(self._roots)
        V, Y = (np.array([r[j] for r in self._records], dtype=object).reshape(m, p).T
                for j in (1, 2))
        # Express old directions (including dependent columns) in the active basis.
        if m and ix:
            inverse = _solve(cols, _eye(len(ix)))
            coord = inverse @ Y[ix]
            reduced = inverse @ M[ix] @ V
        else:
            coord = reduced = np.empty((len(ix), m), dtype=object)
        if np.any(M[:, ix] @ coord != Y):
            raise ValueError("Inconsistent output on redundant channels")
        if not ix:
            self.rank, self.identified, self.fit = 0, True, base
            self.slopes = (Q(0),)*m
            return
        T = np.array(self._roots, dtype=object)
        C, R = Y[ix].T @ coord, Y.T @ V
        H = np.full((m, m), Q(0), dtype=object)
        for i, u in enumerate(T):
            for j in range(i+1):
                t = T[j]
                if i != j:
                    H[i, j] = H[j, i] = (R[j, i]-R[i, j])/(u*u-t*t)
        # ker P = ker L intersect ker Y by the positive identity.
        # This avoids constructing and factoring a second dense matrix.
        L = (T[:, None]-T[None, :])*(H-C)
        N = _null(L)
        K = N @ _null(Y[ix] @ N)
        self.rank = k = m-K.shape[1]
        keep = list(range(m))
        if k < m:
            for j in range(K.shape[1]):
                i = next(i for i in keep if K[i, j])
                keep.remove(i)
                if j+1 < K.shape[1]:
                    K[:, j+1:] -= K[:, j:j+1]*(K[i, j+1:]/K[i, j])
            N = _null(L[np.ix_(keep, keep)])
            rhs = -(H @ K)
            if np.all(np.any(K != 0, axis=1)):
                indices = [np.flatnonzero(row)[0] for row in K]
                slopes = tuple(rhs[i, j]/K[i, j] for i, j in enumerate(indices))
                if np.any(K*np.array(slopes)[:, None] != rhs):
                    raise ValueError("Inconsistent slopes in a dependence")
                fit = ProbeBounds(M, self.band, [(t*t-a, v, y, h)
                                  for (t, v, y), h in zip(self._records, slopes)])
                self.fit, self.slopes = fit, slopes
                self.identified = fit.identified
                if self.identified:
                    return
        self._V, self._U = reduced[:, keep], coord[:, keep]
        self._N = N
        self._T = T[keep]
        self._G = (H-C)[np.ix_(keep, keep)]
        np.fill_diagonal(self._G, Q(0))

    def next(self, root):
        """Return a Reading, or None if already certified."""
        if self.identified:
            return None
        t = _q(root)
        if t <= 0 or t in self._roots:
            raise ValueError("Need a fresh positive root")
        T, G, p = self._T, self._G, self.input_rank
        N = self._N
        F = (self._V/(T-t)-self._U*(T+t)) @ N
        def plan(v, reason):
            out = [Q(0)] * self._size
            scale = max(abs(c) for c in v)
            for i, x in zip(self.active, v):
                out[i] = x/scale
            return Reading(t, t*t-self.band[0], tuple(out), reason)

        outside = _null(F.T)
        if outside.shape[1]:
            j = np.flatnonzero(outside[:, 0])[0]
            return plan(_eye(p)[j], "outside")
        if N.shape[1] != p:
            raise ValueError("Excess nullity. Check data consistency.")
        for r, s in zip(N, G @ N):
            nz = np.flatnonzero(r)
            if not len(nz):
                raise ValueError("Inconsistent support")
            j = nz[0]
            bad = np.flatnonzero(s*r[j] != r*s[j])
            if len(bad):
                i = bad[0]
                return plan(F[:, i]*r[j]-F[:, j]*r[i], "exclude")
        # Search in the physical input basis to keep the final reading short.
        back = N @ _solve(F, _eye(p))
        for h in range(1, self.rank*(p-1)+2):
            z = np.array([Q(h)**i for i in range(p)], dtype=object)
            if np.all(back @ z != 0):
                return plan(z, "full support")
        raise ArithmeticError("Could not construct full support")

    def extend(self, reading, output):
        """Return a new state after one measurement, preserving this state."""
        if reading.shift != reading.root**2-self.band[0]:
            raise ValueError("Shift and root disagree")
        return type(self)(self._M, self.band, self._records+[reading.record(output)])

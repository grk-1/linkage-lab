"""Individual real directional readings without derivatives."""
from fractions import Fraction as Q
import numpy as np
from .ports import ProbeBounds, _arr, _q, _pivots, _solve, _eye


class DirectionalReadings:
    """Recover missing slopes using a rational parametrization of shifts.

    Input (t, v, y) means y = R(t*t - offset) v with t positive. The
    offset must lie strictly below the lower band edge. A partial result
    is a stopping test, not a feasibility decision. If all slopes can be
    recovered, fit is a ProbeBounds and provides a full decision.
    """
    def __init__(self, normalization, band, readings=(), *, offset=-1):
        self.offset = alpha = _q(offset)
        base = ProbeBounds(normalization, band)
        a, b = base.band
        if alpha >= a:
            raise ValueError("Offset must be strictly below the band")
        M = _arr(normalization)
        cols = _pivots(M, "Normalization")
        self.input_rank = len(cols)
        p = len(M)
        records = list(readings)
        m = len(records)
        roots = []
        V = np.empty((p, m), dtype=object)
        Y = V.copy()
        for i, (value, v, y) in enumerate(records):
            t = _q(value)
            if t <= 0 or t in roots:
                raise ValueError("Use distinct positive shift parameters")
            roots.append(t)
            V[:, i], Y[:, i] = _arr(v, (p,)), _arr(y, (p,))
        self.shifts = tuple(t*t-alpha for t in roots)
        if not m:
            self.fit = base
            self.identified = base.identified
            self.kernel = np.empty((0, 0), dtype=object)
            self.slopes = ()
            return
        coordinates = _solve(M[np.ix_(cols, cols)], Y[cols])
        if np.any(M[:, cols]@coordinates != Y):
            raise ValueError("Output outside the input Gram range")
        C = Y[cols].T@coordinates
        R = Y.T@V
        W = np.empty((m, m), dtype=object)
        H = np.full((m, m), Q(0), dtype=object)
        for i, u in enumerate(roots):
            for j, v in enumerate(roots):
                W[i, j] = (u*R[i, j]+v*R[j, i])/(u+v)-u*v*C[i, j]
                if i != j:
                    H[i, j] = (R[j, i]-R[i, j])/(u*u-v*v)
        ix = _pivots(W, "Slope elimination")
        other = [i for i in range(m) if i not in ix]
        K = _eye(m)[:, other]
        if other:
            K[ix] = -_solve(W[np.ix_(ix, ix)], W[np.ix_(ix, other)])
        self.kernel = K
        rhs = -(H@K)
        slopes = []
        for i in range(m):
            nz = np.flatnonzero(K[i])
            h = rhs[i, nz[0]]/K[i, nz[0]] if len(nz) else None
            if (h is not None and h < 0) or np.any(K[i]*(h or 0) != rhs[i]):
                raise ValueError("Inconsistent directional data")
            slopes.append(h)
        self.slopes = tuple(slopes)
        self.fit = None
        if None not in slopes:
            self.fit = ProbeBounds(M, (a, b), [
                (s, V[:, i], Y[:, i], slopes[i]) for i, s in enumerate(self.shifts)])
        self.identified = self.fit is not None and self.fit.identified



def _kernel(G):
    ix = _pivots(G, "Gram matrix")
    rest = [i for i in range(len(G)) if i not in ix]
    K = _eye(len(G))[:, rest]
    if rest:
        K[ix] = -_solve(G[np.ix_(ix, ix)], G[np.ix_(ix, rest)])
    return K


def _polygon(squares):
    """Compare radicals exactly, including equality and zero sides."""
    from math import isqrt
    values = list(squares)
    longest = max(values)
    if not longest:
        return True
    values.remove(longest)
    ratios = [v/longest for v in values if v]
    # A sum of positive square roots of rationals is rational only
    # when each square root is rational (group by square-free part).
    exact = []
    for z in ratios:
        u, v = isqrt(z.numerator), isqrt(z.denominator)
        if u*u != z.numerator or v*v != z.denominator:
            break
        exact.append(Q(u, v))
    else:
        return sum(exact) >= 1
    bits = 32
    while True:
        h = 1 << bits
        low = sum(isqrt(z.numerator*h*h//z.denominator) for z in ratios)
        if low >= h:
            return True
        if low+len(ratios) <= h:
            return False
        bits *= 2


class DesignAudit:
    """Test whether directional values suffice at a proposed interior system.

    Supply the *candidate's* full probes (s, v, y, squared norm). All
    comparisons then concern competitors seeing only s, v and y.
    Requires that the solved vectors already span the observable system.
    """
    def __init__(self, normalization, band, probes):
        f = ProbeBounds(normalization, band, probes)
        a, b = f.band
        if not f.order or f.solved_rank != f.order:
            raise ValueError("Candidate solves must span the nonzero observable system")
        G, J = f.soft.metric, f.soft.stiffness
        if any(len(_pivots(P, "Band margin")) != f.order for P in (J-a*G, b*G-J)):
            raise ValueError("Candidate spectrum must be interior")
        self.order = f.order
        m = len(f.shifts)
        g = f._record_gram
        M, H, Y = g[m:, m:], g[:m, :m], g[m:, :m]
        cols = _pivots(M, "Port Gram")
        residual = H-Y[cols].T@_solve(M[np.ix_(cols, cols)], Y[cols])
        self.dependencies = _kernel(H)
        self.input_dependencies = _kernel(residual)
        self.band_weights = np.array([(a+s)*(b+s) for s in f.shifts], dtype=object)
        self._squares = residual.diagonal()

    def certifies_ambiguity(self, diagonal):
        """Check a signed diagonal witness. False rejects this witness only."""
        d = _arr(diagonal, self.band_weights.shape)
        active = np.flatnonzero(d)
        if not len(active):
            return False
        for vectors, weight in ((self.input_dependencies, d),
                                (self.dependencies, -d*self.band_weights)):
            U = vectors[active]
            # Take a column basis after restriction to the witness support.
            ix = _pivots(U.T@U, "Projected subspace")
            U = U[:, ix]
            g = U.T@(weight[active, None]*U)
            try:
                if len(_pivots(g, "Separation")) != len(ix):
                    return False
            except ValueError:
                return False
        return True

    def polygon_identifies(self):
        """Exact yes/no at m=n+1 when only one dimension is outside ran B."""
        m = len(self.band_weights)
        if m != self.order+1 or self.input_dependencies.shape[1] != m-1:
            raise ValueError("Need n+1 solves with input rank n-1")
        c = self.dependencies[:, 0]
        if any(t == 0 for t in c):
            return False
        return _polygon(self.band_weights*c*c*self._squares)

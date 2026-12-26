"""Rational extremal realizations from mixed spectral information."""
from fractions import Fraction as Q
from math import prod
from types import SimpleNamespace
import numpy as np

from .adaptive import _null
from .ports import _arr, _eye, _pivots, _q, _solve, PortModel, ProbeBounds


def _principal(a, ix):
    return a[np.ix_(ix, ix)]


def _margin(a, L):
    i = _pivots(a, "Band margin")
    return L[i].T @ _solve(_principal(a, i), L[i])


class MixedBounds:
    """Condition on any number of full values, moments and directional solves.

    full holds pairs (s,R(s)), probes holds (s,v,R(s)v,-v.T R'(s)v).
    moments, if present, start at B.T A B (normalization is moment zero).
    All shifts must be distinct. Values are integers, Fractions or strings.
    first and second attain both endpoints jointly across all shifts. The
    ordering can reverse at each full reading. Use bounds(s) for sorted
    outputs. witness(s, target) realizes a matrix at a new shift.
    """
    def __init__(self, normalization, band, *, full=(), probes=(), moments=()):
        owner = ProbeBounds(normalization, band)
        owner.shifts = []
        a, b = self.band = owner.band
        M = _arr(normalization)
        p = self.channels = len(M)
        full = list(full)
        ss, values = [], []
        for s, f in full:
            s = _q(s)
            owner._shift(s)
            ss.append(s)
            values.append(_arr(f, M.shape))
        self.full_shifts = tuple(ss)
        self._weight = tuple(ss)
        polynomials = [M]+[_arr(x, M.shape) for x in moments]
        if any(np.any(h.T != h) for h in polynomials+values):
            raise ValueError("Full values and moments must be symmetric")
        # Divide the measure by each x+s in sequence. Update every remaining
        # value by a divided difference, and moments by x=(x+s)-s.
        for j, u in enumerate(ss):
            new = [values[j]]
            for moment in polynomials:
                new.append(moment-u*new[-1])
            polynomials = new
            for k in range(j+1, len(ss)):
                values[k] = (values[k]-values[j])/(u-ss[k])
        self._moments = tuple(reversed(values))
        self._weight = tuple(reversed(ss))
        d = self.degree = len(polynomials)-1
        r, odd = divmod(d, 2)
        data = []
        for s, v, y, h in probes:
            s, h = _q(s), _q(h)
            owner._shift(s)
            v, y = _arr(v, (p,)), _arr(y, (p,))
            for u, g in zip(ss, values):
                y = (y-g @ v)/(u-s)
                h = (h-v @ y)/(u-s)
            data.append((s, v, y, h))
        self.shifts = tuple(owner.shifts)
        m = len(data)
        # Solves first, then consecutive powers of the input block.
        n = m+(r+1)*p
        fixed = n-p
        G = np.empty((n, n), dtype=object)
        G[m:, m:] = np.block([[polynomials[i+j] for j in range(r+1)] for i in range(r+1)])
        for i, (s, v, y, h) in enumerate(data):
            G[i, i] = h
            for j, (t, u, w, _) in enumerate(data[:i]):
                G[i, j] = G[j, i] = (v@w-u@y)/(s-t)
            entry = y
            for j in range(r+1):
                sl = slice(m+p*j, m+p*(j+1))
                G[sl, i] = G[i, sl] = entry
                entry = polynomials[j]@v-s*entry
        J = np.empty((n, n), dtype=object)
        for i, (s, v, _, _) in enumerate(data):
            J[:, i] = G[:, m:m+p]@v-s*G[:, i]
        J[:, m:fixed] = G[:, m+p:]
        J[:fixed, fixed:] = J[fixed:, :fixed].T
        ix = _pivots(G, "Mixed moment Gram")
        self.order = len(ix)
        self._metric = _principal(G, ix)
        self._loads = G[ix, m:m+p]
        if not odd:
            owner._weight, owner._moments = self._weight, self._moments
            owner._finish(G, J[:, :fixed])
            owner._loads = self._loads
            owner.soft, owner.stiff = PortModel(owner, owner._base), PortModel(owner, owner._top)
            self._even = owner
            self.width_rank = owner.width_rank
            self.first, self.second = owner.soft, owner.stiff
        else:
            J[fixed:, fixed:] = polynomials[d]
            low, high = J-a*G, b*G-J
            _pivots(low, "Lower margin")
            _pivots(high, "Upper margin")
            self._base = _principal(J, ix)
            A, C = _principal(low, ix), _principal(high, ix)
            k = sum(i < fixed for i in ix)
            # Allowed cross columns annihilate the fixed subspace and the
            # kernels of both margins, including spectral edge degeneracies.
            L = _null(np.column_stack((_eye(len(ix))[:, :k], _null(A), _null(C))).T)
            self._L = L
            self.width_rank = w = L.shape[1]
            self._U = _margin(A, L) if w else _eye(0)
            cap = (b-a)*_solve(self._U+_margin(C, L), _eye(w)) if w else _eye(0)
            self.first = PortModel(self, self._base)
            self.second = self._dilate(cap)
        self.identified = self.width_rank == 0
        # Also check input data against a concrete realizing model.
        for s, f in full:
            if np.any(self.first(s) != _arr(f)):
                raise ValueError("Inconsistent original reading")

    def _dilate(self, K):
        a = self.band[0]
        i = _pivots(K, "Extension Gram")
        if not i:
            return PortModel(self, self._base)
        U, G = K[:, i], _principal(K, i)
        Z = self._L@U
        J = np.block([[self._base, Z], [Z.T, a*G+U.T@self._U@U]])
        g = np.full(J.shape, Q(0), dtype=object)
        g[:self.order, :self.order], g[self.order:, self.order:] = self._metric, G
        w = np.zeros((len(i), self.channels), dtype=object)*Q(1)
        params = SimpleNamespace(band=self.band, _metric=g,
                                 _loads=np.vstack((self._loads, w)),
                                 _weight=self._weight, _moments=self._moments)
        return PortModel(params, J)

    def bounds(self, shift):
        s = _q(shift)
        x, y = self.first(s), self.second(s)
        sign = (-1 if self.degree % 2 else 1)*prod(u-s for u in self._weight)
        return (y, x) if sign >= 0 else (x, y)

    def witness(self, shift, target):
        s = _q(shift)
        if s in self.shifts:
            raise ValueError("Choose a fresh shift")
        if self.degree % 2 == 0:
            return self._even.witness(s, target)
        low, high = self.bounds(s)
        x = _arr(target, low.shape)
        _pivots(x-low, "Target above lower endpoint")
        _pivots(high-x, "Target below upper endpoint")
        if self.identified:
            return PortModel(self, self._base)
        P = _solve(self._base+s*self._metric, self._L)
        N, C = self._loads.T @ P, self._L.T @ P
        left = _solve(N.T@N, N.T)
        W = left@((x-self.first(s))/prod(t-s for t in self._weight))@left.T
        K = (s+self.band[0])*_solve(_eye(len(W))+W@(C-self._U), W)
        return self._dilate(K)


    def minimax_model(self):
        """One physical realization attaining the relative optimum everywhere.

        Order is a size bound. The constrained realization may be nonminimal.
        """
        return harmonic_model(self.first, self.second)

    def relative_radius(self, shift):
        """Smallest relative error as a floating generalized eigenvalue."""
        lo, hi = self.bounds(shift)
        ix = _pivots(lo, "Lower response")
        if not ix:
            return 0.
        C = np.linalg.cholesky(np.array(_principal(lo, ix), dtype=float))
        W = np.linalg.solve(C, np.array(_principal(hi, ix), dtype=float))
        k = max(1., np.linalg.eigvalsh(np.linalg.solve(C, W.T))[-1])
        return float((k-1)/(k+1))


def _physical(m):
    if not m.shifts:
        return m.metric, m.stiffness, m.loads
    g = m.metric
    u = _solve(g, m.loads)
    t = _solve(g, m.stiffness)
    for s in m.shifts:
        g = g @ (t+s*_eye(m.order))
    return g, g@t, g@u


def harmonic_model(first, second):
    """Harmonic mean of responses with common band and normalization.

    Accepts PortModels, including those based on spectral reweighting.
    The two models may have different orders. The common normalization
    need not be invertible. Uses the physical equality of outputs as a
    linear constraint in a direct sum with half weights.
    """
    if first.band != second.band:
        raise ValueError("Models must have the same spectral band")
    G, J, L = _physical(first)
    H, K, B = _physical(second)
    if L.shape[1] != B.shape[1] or np.any(L.T@_solve(G, L) != B.T@_solve(H, B)):
        raise ValueError("Models must have the same normalization")
    U = _null(np.column_stack([L.T, -B.T]))
    X, Y = U[:len(G)], U[len(G):]
    g = (X.T@G@X+Y.T@H@Y)*Q(1, 2)
    j = (X.T@J@X+Y.T@K@Y)*Q(1, 2)
    params = SimpleNamespace(band=first.band, _metric=g, _loads=X.T@L,
                             _weight=(), _moments=())
    return PortModel(params, j)

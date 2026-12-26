"""Slope-free directional identification at nonreal frequencies.

Rational real and imaginary parts are stored separately throughout.
"""
import numpy as np
from .ports import ProbeBounds, _arr, _eye, _q, _pivots, _solve


def _block(r, i):
    return np.block([[r, -i], [i, r]])


def _parts(values, shape):
    a, b = values
    return _arr(a, shape), _arr(b, shape)


def _shift(value):
    a, b = map(_q, value)
    if b <= 0:
        raise ValueError("Frequency must be in the open upper half-plane")
    return a, b


class HermitianProbes:
    """Hermitian system with known B*B, using complex directional observations.

    normalization and optional imaginary give the parts of B*B.
    Each record is ((real, imag), (vr, vi), (yr, yi)). Parts of v and
    y are vectors. Coordinates, orders and ranks refer to complex spaces.
    """
    def __init__(self, normalization, band, probes=(), *, imaginary=None):
        mr = _arr(normalization)
        if mr.ndim != 2 or not len(mr) or mr.shape[0] != mr.shape[1]:
            raise ValueError("Expected a square port Gram matrix")
        mi = mr*0 if imaginary is None else _arr(imaginary, mr.shape)
        p = self.channels = len(mr)
        data = list(probes)
        m = len(data)
        M = _block(mr, mi)
        owner = ProbeBounds.__new__(ProbeBounds)
        owner._start(M, band)
        self.band = owner.band
        shifts = []
        vr, vi, yr, yi = (np.empty((p, m), dtype=object) for _ in range(4))
        for k, (freq, direction, output) in enumerate(data):
            z = _shift(freq)
            if z in shifts:
                raise ValueError("Use distinct frequencies")
            shifts.append(z)
            vr[:, k], vi[:, k] = _parts(direction, (p,))
            yr[:, k], yi[:, k] = _parts(output, (p,))
        self.shifts = tuple(shifts)
        # Complex Gram of X. The diagonal follows from the imaginary part.
        dr = vr.T@yr+vi.T@yi
        di = vr.T@yi-vi.T@yr
        hr, hi = (np.empty((m, m), dtype=object) for _ in range(2))
        for i, (a, b) in enumerate(shifts):
            for j, (c, d) in enumerate(shifts):
                r, u = dr[i, j]-dr[j, i], di[i, j]+di[j, i]
                x, y = a-c, -b-d
                hr[i, j] = (r*x+u*y)/(x*x+y*y)
                hi[i, j] = (u*x-r*y)/(x*x+y*y)
        Y = _block(yr, yi)
        G = np.block([[_block(hr, hi), Y.T], [Y, M]])
        sr, si = _eye(m)*0, _eye(m)*0
        for i, (a, b) in enumerate(shifts):
            sr[i, i], si[i, i] = a, b
        J = G[:, 2*m:]@_block(vr, vi)-G[:, :2*m]@_block(sr, si)
        owner._finish(G, J)
        # Matrix of the form (x, i y)_R in the independent real basis.
        perm = [*range(m, 2*m), *range(m), *range(2*m+p, 2*m+2*p), *range(2*m, 2*m+p)]
        signs = np.array([1]*m+[-1]*m+[1]*p+[-1]*p, dtype=object)
        ix = _pivots(G, "Gram matrix")
        self._rotation = (G[:, perm]*signs)[np.ix_(ix, ix)]
        self._base = owner.soft
        self._delta = owner._top-owner._base
        self.identified = owner.identified
        self.order = owner.order//2
        self.width_rank = owner.width_rank//2
        self.solved_rank = owner.solved_rank//2

    def _columns(self, shift, high):
        t, u = _shift(shift)
        g = self._base
        a = g.stiffness+t*g.metric+u*self._rotation
        if high:
            a = a+self._delta
        return _solve(a, g.loads[:, :self.channels])

    def response(self, shift, *, high_stiffness=False):
        """Return real and imaginary parts of a compatible model response.

        The two extremal stiffness models are feasible at every frequency.
        No Loewner ordering of nonreal responses is implied.
        """
        z = self._base.loads.T@self._columns(shift, high_stiffness)
        return z[:self.channels], z[self.channels:]

    def next_channel(self, shift):
        """Pick an input direction that increases the solved dimension."""
        z = _shift(shift)
        if z in self.shifts:
            raise ValueError("Choose a fresh frequency")
        if self.identified:
            return None
        x = self._columns(z, False)
        scores = (x*(self._delta@x)).sum(axis=0)
        if max(scores) <= 0:
            raise ArithmeticError("No channel detected despite positive slack")
        return int(np.argmax(scores))

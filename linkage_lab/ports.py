"""Sharp finite-order response bounds, using rational symmetric pencils.

All matrix entries are Fractions. Pass integers, fractions or decimal strings.
A record (s,v,y,h) means R(s)v=y and -v.T R'(s) v=h. The Hermite
constructor needs distinct shifts. Full readings do not need slopes.
"""
from fractions import Fraction as Q
from math import gcd, lcm, prod
import numpy as np


def _q(x):
    if isinstance(x, (float, np.floating, bool, np.bool_)):
        raise ValueError("Use integers, fractions or decimal strings, not floats")
    if isinstance(x, np.integer):
        x = int(x)
    try:
        r = Q(x)
        return Q(int(r.numerator), int(r.denominator))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Expected a rational number") from exc


def _arr(x, shape=None):
    a = np.asarray(x, dtype=object)
    if shape is not None and a.shape != shape:
        raise ValueError(f"Expected shape {shape}")
    return np.array([_q(u) for u in a.flat], dtype=object).reshape(a.shape)


def _eye(n):
    return np.eye(n, dtype=object)*Q(1)


def _pivots(a, name):
    """Principal basis and PSD check. Zero pivots require zero residual rows."""
    n = len(a)
    if a.shape != (n, n) or np.any(a != a.T):
        raise ValueError(f"{name} must be symmetric")
    # A long denominator confined to one reading should not inflate all
    # previous minors. Clear by positive diagonal congruence, in order.
    common = lcm(*(x.denominator for x in a.flat))
    if common.bit_length() > 768:
        try:
            from flint import fmpq
        except ImportError:
            pass
        else:
            # Entrywise cancellation avoids powers of the global denominator
            # for long transcripts with unrelated, high-degree poles.
            c = [[fmpq(x.numerator, x.denominator) for x in row] for row in a]
            basis = []
            for i in range(n):
                t = c[i][i]
                if t < 0 or (not t and any(c[i][i:])):
                    raise ValueError(f"{name} fails positive semidefiniteness")
                if t:
                    basis.append(i)
                    for j in range(i+1, n):
                        if c[i][j]:
                            f = c[i][j]/t
                            for k in range(j, n):
                                c[j][k] -= f*c[i][k]
            return basis
    if common.bit_length() > 384:
        scales = []
        for i, row in enumerate(a):
            d = row[i].denominator
            for x, u in zip(row, scales):
                d = lcm(d, x.denominator//gcd(x.denominator, u))
            scales.append(d)
        c = [[x.numerator*(scales[i]*scales[j]//x.denominator)
              for j, x in enumerate(row)] for i, row in enumerate(a)]
    else:
        c = [[x.numerator*(common//x.denominator) for x in row] for row in a]
    basis, prev = [], 1
    for i in range(n):
        t = c[i][i]
        if t < 0 or (not t and any(c[i][i:])):
            raise ValueError(f"{name} fails positive semidefiniteness")
        if not t:
            continue
        basis.append(i)
        for j in range(i+1, n):
            x = c[i][j]
            for k in range(j, n):
                c[j][k] = (t*c[j][k]-x*c[i][k])//prev
        prev = t
    return basis


def _solve(a, b):
    """Nonsingular square solve, clearing denominators separately per row."""
    n = len(a)
    if not n:
        return b.copy()
    if n >= 5:
        try:
            from flint import fmpq, fmpq_mat
        except ImportError:
            pass
        else:
            def matrix(x):
                return fmpq_mat([[fmpq(t.numerator, t.denominator) for t in row] for row in x])
            result = matrix(a).solve(matrix(b)).tolist()
            return np.array([[Q(int(t.numerator), int(t.denominator)) for t in row]
                             for row in result], dtype=object)
    c = []
    for row in np.column_stack((a, b)):
        d = lcm(*(t.denominator for t in row))
        c.append([t.numerator*(d//t.denominator) for t in row])
    prev, end = 1, len(c[0])
    for i in range(n):
        j = next((j for j in range(i, n) if c[j][i]), None)
        if j is None:
            raise ValueError("Singular linear system")
        c[i], c[j] = c[j], c[i]
        t = c[i][i]
        for j in range(i+1, n):
            x = c[j][i]
            for k in range(i+1, end):
                c[j][k] = (t*c[j][k]-x*c[i][k])//prev
        prev = t
    out = np.empty(b.shape, dtype=object)
    for i in reversed(range(n)):
        for h in range(b.shape[1]):
            out[i, h] = (Q(c[i][n+h])-sum(c[i][j]*out[j, h]
                                         for j in range(i+1, n)))/c[i][i]
    return out


def _short(a, m, label):
    """Smallest last block of a PSD completion of a given first block column."""
    ix = _pivots(a[:m], label)
    if not ix:
        if a[m:].any():
            raise ValueError(f"Inconsistent nullspace at {label}")
        return _eye(len(a)-m)*0
    x = _solve(a[np.ix_(ix, ix)], a[m:, ix].T)
    if len(ix) < m and np.any(a[:m, ix]@x != a[m:].T):
        raise ValueError(f"Inconsistent nullspace at {label}")
    return a[m:, ix]@x


class PortModel:
    """Minimum-order witness. Call model(s) for the physical response.

    metric, stiffness and loads are a symmetric pencil and its input
    covectors. For full readings the physical spectral weight is multiplied
    by prod(x+t for t in shifts), evaluated by polynomial division.
    """
    def __init__(self, owner, form):
        self.band = owner.band
        self.metric = owner._metric.copy()
        self.stiffness = form.copy()
        self.loads = owner._loads.copy()
        self.shifts = owner._weight
        self.order = len(form)
        self._moments = owner._moments

    def __call__(self, shift):
        s = _q(shift)
        if s <= -self.band[0]:
            raise ValueError("Shift must be greater than the negative lower bound")
        y = self.loads.T@_solve(self.stiffness+s*self.metric, self.loads)
        # After multiplying by x+t, R_new(s) = M_old + (t-s)R_old(s).
        for t, moment in zip(self.shifts, self._moments):
            y = moment + (t-s)*y
        return y

    def matrices(self):
        """Return floating A,B in orthonormal coordinates.

        Orthogonalize over the rationals before conversion. This avoids
        Cholesky breakdown on nearly dependent rational Krylov columns.
        The resulting floating model is for repeated numerical predictions.
        """
        G, J, L = self.metric, self.stiffness, self.loads
        if not self.order:
            return np.zeros(G.shape), np.zeros(L.shape)
        if self.shifts:
            # Change the inner product by W(T) to undo spectral reweighting.
            T, U = _solve(G, J), _solve(G, L)
            for t in self.shifts:
                G = G@(T+t*_eye(self.order))
            J, L = G@T, G@U
        # Row i of [G | I] becomes [u_i G | u_i] with i leading
        # zeroes. Cancel the content after each elimination to avoid
        # multiplying many unrelated denominators from the transcript.
        from math import gcd, sqrt, ldexp
        n = len(G)
        pivots, basis, norms = [], [], []
        for i, row in enumerate(G):
            den = lcm(*(x.denominator for x in row))
            a = [x.numerator*(den//x.denominator) for x in row] + [0]*n
            a[n+i] = den
            for j, b in enumerate(pivots):
                if a[j]:
                    common = gcd(a[j], b[j])
                    u, v = b[j]//common, a[j]//common
                    a = [x*u-y*v for x, y in zip(a, b)]
                    g = gcd(*a)
                    a = [x//g for x in a]
            pivots.append(a)
            basis.append(a[n:])
            norms.append(a[i]*a[n+i])

        def integer_matrix(x):
            den = lcm(*(t.denominator for t in x.flat))
            return den, [[t.numerator*(den//t.denominator) for t in row] for row in x]

        jden, jnum = integer_matrix(J)
        lden, lnum = integer_matrix(L)
        try:
            from flint import fmpz_mat
        except ImportError:
            U = np.array(basis, dtype=object)
            ja = U@np.array(jnum, dtype=object)@U.T
            lb = U@np.array(lnum, dtype=object)
        else:
            U = fmpz_mat(basis)
            ja = (U*fmpz_mat(jnum)*U.transpose()).tolist()
            lb = (U*fmpz_mat(lnum)).tolist()

        def scaled(x, den, square):
            # x/(den*sqrt(square)). Scale into the float range only at
            # the final step, including when x or square has many bits.
            x, square = int(x), int(square)
            if not x:
                return 0.
            e = square.bit_length()//2
            h = (abs(x).bit_length()-den.bit_length())
            unit = (x << max(0, -h))/(den << max(0, h))
            return ldexp(unit/sqrt(square/(1 << (2*e))), h-e)
        A = np.array([[scaled(x, jden, u*v) for x, v in zip(row, norms)]
                      for row, u in zip(ja, norms)])
        B = np.array([[scaled(x, lden, u) for x in row] for row, u in zip(lb, norms)])
        return A, B

    def compile(self):
        """Compile once for repeated floating sweeps, including derivatives."""
        return PortSweep(*self.matrices(), float(self.band[0]))

    def evaluate(self, shifts, *, batch_size=2048):
        """Floating response batch of shape (number of shifts, p, p)."""
        return self.compile()(shifts, batch_size=batch_size)


class PortSweep:
    """Numerical evaluation of a compiled model on vectors of shifts."""
    def __init__(self, A, B, lower):
        self.lower = lower
        self.p = B.shape[1]
        self.poles, u = np.linalg.eigh(A)
        v = u.T@B
        self.rows = (v[:, :, None]*v[:, None, :]).reshape(len(v), self.p**2)

    def __call__(self, shifts, *, batch_size=2048, derivative=0):
        """Evaluate R or the ordinary derivative of order 1 or 2."""
        s = np.asarray(shifts, float)
        if (s.ndim != 1 or not np.isfinite(s).all() or np.any(s <= -self.lower)
                or type(batch_size) is not int or batch_size <= 0
                or type(derivative) is not int or not 0 <= derivative <= 2):
            raise ValueError("Check admissible shifts, batch size and derivative order")
        p = self.p
        out = np.empty((len(s), p*p))
        for j in range(0, len(s), batch_size):
            denom = s[j:j+batch_size, None]+self.poles
            if np.any(denom <= 0):
                raise ArithmeticError("Near a pole. Use the rational evaluator.")
            inv = 1/denom
            if derivative:
                inv = (-inv*inv if derivative == 1 else 2*inv*inv*inv)
            out[j:j+batch_size] = inv@self.rows
        return out.reshape(len(s), p, p)



class ProbeBounds:
    """Real symmetric models with known B.T@B, finite spectral band and data.

    bounds(s) gives the Loewner interval. witness(s,target) realizes any
    matrix in it. The higher and lower stiffness models are reusable across
    shifts. For full response readings their response ordering can switch.
    """
    def __init__(self, normalization, band, probes=()):
        M = self._start(normalization, band)
        data = list(probes)
        m, p = len(data), len(M)
        G = np.empty((m+p, m+p), dtype=object)
        G[m:, m:] = M
        V = np.empty((p, m), dtype=object)
        for i, (s, v, y, h) in enumerate(data):
            self._shift(s)
            V[:, i], G[m:, i], G[i, i] = _arr(v, (p,)), _arr(y, (p,)), _q(h)
        G[:m, m:] = G[m:, :m].T
        Y = G[m:, :m]
        for i, s in enumerate(self.shifts):
            for j in range(i):
                G[i, j] = G[j, i] = (V[:, i]@Y[:, j]-V[:, j]@Y[:, i])/(s-self.shifts[j])
        self._record_gram = G
        self._finish(G, G[:, m:]@V-G[:, :m]*np.array(self.shifts, dtype=object))

    def _start(self, normalization, band):
        M = _arr(normalization)
        if M.ndim != 2 or not len(M):
            raise ValueError("Expected a nonempty square port Gram matrix")
        _pivots(M, "Normalization")
        a, b = map(_q, band)
        if not 0 <= a < b:
            raise ValueError("Use a nonnegative lower bound and a larger upper bound")
        self.band = (a, b)
        self.channels = len(M)
        self.shifts = []
        self._moments = self._weight = ()
        return M

    def _shift(self, s):
        s = _q(s)
        if s <= -self.band[0] or s in self.shifts:
            raise ValueError("Use distinct admissible shifts")
        self.shifts.append(s)

    @classmethod
    def from_values(cls, normalization, band, shifts, values):
        """Full response matrices, one per distinct shift, even count."""
        owner = cls.__new__(cls)
        M = owner._start(normalization, band)
        for t in shifts:
            owner._shift(t)
        S = owner.shifts
        r, p = len(S)//2, len(M)
        observations = list(values)
        if 2*r != len(S) or len(observations) != len(S):
            raise ValueError("Need one matrix per shift and an even number of shifts")
        if not r:
            return cls(M, owner.band)
        terms = [_arr(x, M.shape)/prod(u-t for u in S if u != t)
                 for x, t in zip(observations, S)]
        H = [sum((-s)**i*x for s, x in zip(S, terms)) for i in range(2*r+1)]
        H[-1] += M
        G = np.block([[H[i+j] for j in range(r+1)] for i in range(r+1)])
        # Recover the polynomial parts with successive factors reinstated.
        moments = []
        for t in S:
            moments.append(H[0])
            H = [y+t*x for x, y in zip(H, H[1:])]
        owner._weight, owner._moments = tuple(S), tuple(moments)
        owner._finish(G, G[:, p:])
        return owner

    def _finish(self, G, J):
        a, b = self.band
        m = J.shape[1]
        self.shifts = tuple(self.shifts)
        ix = _pivots(G, "Gram matrix")
        self.order = len(ix)
        self.solved_rank = sum(i < m for i in ix)
        lo = a*G[m:, m:]+_short(J-a*G[:, :m], m, "Lower band")
        hi = b*G[m:, m:]-_short(b*G[:, :m]-J, m, "Upper band")
        self.width_rank = len(_pivots(hi-lo, "Band slack"))
        self.identified = not self.width_rank
        self._metric = G[np.ix_(ix, ix)]
        self._loads = G[ix, :self.channels] if self._weight else G[ix, m:]
        self._loads = self._loads.copy()
        base = np.column_stack([J, np.vstack([J[m:].T, lo])])
        self._base = base[np.ix_(ix, ix)]
        base[m:, m:] = hi
        self._top = base[np.ix_(ix, ix)]
        self.soft, self.stiff = PortModel(self, self._base), PortModel(self, self._top)

    def bounds(self, shift):
        """Sharp lower and upper responses at a single shift."""
        s = _q(shift)
        high = self.soft(s)
        if self.identified or s in self._weight:
            return high.copy(), high
        low = self.stiff(s)
        return (low, high) if prod(t-s for t in self._weight) > 0 else (high, low)

    def next_channel(self, shift):
        """Zero-based index with largest diagonal uncertainty, or None at completion."""
        if self._weight:
            raise ValueError("Use a directional record for adaptive identification")
        if _q(shift) in self.shifts:
            raise ValueError("Choose a fresh shift")
        lo, hi = self.bounds(shift)
        if self.identified:
            return None
        return int(np.argmax((hi-lo).diagonal()))

    def witness(self, shift, target):
        """Realize a requested matrix at a fresh shift, preserving every datum."""
        s = _q(shift)
        if s in self.shifts:
            raise ValueError("Choose a fresh shift")
        lo, hi = self.bounds(s)
        y = _arr(target, lo.shape)
        _pivots(y-lo, "Target minus lower limit")
        _pivots(hi-y, "Upper limit minus target")
        if self.identified:
            return PortModel(self, self._base)
        D = self._top-self._base
        k = _pivots(D, "Slack")
        L = D[:, k]
        P = _solve(self._base+s*self._metric, L)
        N, C = self._loads.T@P, L.T@P
        left = _solve(N.T@N, N.T)
        W = left@((self.soft(s)-y)/prod(t-s for t in self._weight))@left.T
        Z = _solve(_eye(len(k))-W@C, W)
        return PortModel(self, self._base+L@Z@L.T)


def port_bounds(normalization, band, probes, shift, target=None):
    """JSON record of the bounds and, optionally, a realizing pencil."""
    model = ProbeBounds(normalization, band, probes)
    lo, hi = model.bounds(shift)

    def encode(a):
        return [list(map(str, row)) for row in a]
    result = dict(order=model.order, solved_rank=model.solved_rank,
                  width_rank=model.width_rank, identified=model.identified,
                  lower=encode(lo), upper=encode(hi))
    if _q(shift) not in model.shifts:
        result["next_channel"] = model.next_channel(shift)
    if target is not None:
        pencil = model.witness(shift, target)
        result.update(metric=encode(pencil.metric), stiffness=encode(pencil.stiffness),
                      loads=encode(pencil.loads))
    return result

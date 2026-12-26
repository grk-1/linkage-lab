"""Critical Gaussian profile of a full-rank Gram section, by Wick contraction."""
from math import erf, sqrt
import numpy as np
from .equilibrium import equilibrium


class GramProfile:
    """Use the affine section for a Pinned graph with vertical column.

    gamma = L L^T is the kinetic-volume centre. The fluctuation coordinate
    is H=L^{-1} Delta L^{-T}. All projections use the Frobenius norm.
    """
    def __init__(self, model, energy):
        self.centre = equilibrium(model, energy)
        self.L = np.linalg.cholesky(self.centre)
        e, X, V = (self.L.T@a for a in (model.e, model.x, model.v))
        r, w = X@model.B, V@model.B
        force = (X@model.m)[:, None]@e.T
        normals = [e@e.T, (V*model.m)@V.T+model.g*(force+force.T)]
        for a, b in zip(r.T, w.T):
            mix = np.outer(a, b)
            normals.extend([np.outer(a, a), mix+mix.T])
        p = self.p = len(e)
        R = np.asarray(normals).reshape(-1, p*p)
        Q, T = np.linalg.qr((R/np.linalg.norm(R, axis=1)[:, None]).T, mode="reduced")
        if np.min(np.abs(np.diag(T))) < 1e-11:
            raise ArithmeticError("Unresolved normal space")
        self.complement = Q.T.reshape(-1, p, p)
        self.d = p*(p+1)//2-len(self.complement)
        C = (r.T@r)*model.J
        self.linear = r@(np.linalg.solve(C, np.eye(len(C)))*model.J)@r.T
        if np.linalg.norm(self.project(np.eye(p))) > 1.e-7:
            raise ArithmeticError("Unresolved stationarity")

    def project(self, a):
        """Orthogonal projection of symmetric input, including batches."""
        a = np.asarray(a, float)
        if a.shape[-2:] != (self.p, self.p) or not np.isfinite(a).all():
            raise ValueError("Check matrix dimensions")
        a = .5*(a+a.swapaxes(-1, -2))
        Q = self.complement.reshape(len(self.complement), -1)
        y = a.reshape(-1, self.p**2)
        return (y-(y@Q.T)@Q).reshape(a.shape)

    def gaussian(self, count, rng=None):
        """Standard Gaussian in the linear section."""
        return self.project(np.random.default_rng(rng).normal(size=(count, self.p, self.p)))

    def statistic(self, G, dimension):
        """Cubic plus linear log-density term in Gaussian coordinates."""
        if not np.isfinite(dimension) or dimension <= 0:
            raise ValueError("Positive dimension required")
        G = np.asarray(G, float)
        return np.sum((G@G/3+self.linear)*G, axis=(-1, -2))/sqrt(dimension/2)

    def coefficients(self):
        """First and third Gaussian chaos variances before division by k/2."""
        p, N = self.p, self.complement
        # Inclusion-exclusion in the three slots of the trace tensor.
        full = ((p+2)*(p*(p+1)//2)+p)/4
        one = ((p+2)*len(N)+sum(np.trace(N, axis1=1, axis2=2)**2))/4
        two = three = 0.
        Q = N.reshape(len(N), -1)
        for a in N:
            X = a@N
            Y = ((X+X.swapaxes(1, 2))*.5).reshape(len(N), -1)
            two += np.sum(Y*Y)
            three += np.sum((Y@Q.T)**2)
        cubic = (full-3*one+3*two-three)*2/3
        A = self.project(self.linear-(N@N).sum(0))
        return float(np.sum(A*A)), float(cubic)

    def profile(self, dimension):
        """Finite variance and asymptotic TV prediction, not a finite error bar."""
        if type(dimension) is not int or dimension < self.p:
            raise ValueError("Use full-rank dimensions")
        first, third = self.coefficients()
        v = (first+third)*2/dimension
        return dict(d=self.d, linear=first, cubic=third, variance=v,
                    prediction=erf(sqrt(max(0., v)/8)))


def tree_profile(parents, dimension, masses=None, *, rational=False):
    """Finite critical variance and sharp mass range for a zero-field pinned tree.

    The dimension includes the distinguished unit vector. With rational=True
    return rational strings for the overlap and variance. The mass upper bound
    is a supremum. The TV value is an asymptotic prediction.
    """
    from fractions import Fraction
    from .spectra import _children
    ch, order = _children(parents)
    n = len(parents)
    cast = Fraction if rational else float
    m = [cast(0)]+[cast(x) for x in ([1]*n if masses is None else masses)]
    if (len(m) != n+1 or min(m[1:]) <= 0 or type(dimension) is not int
            or dimension < 2*n+1 or not rational and not np.isfinite(m).all()):
        raise ValueError("Check positive masses and full-rank dimension")
    def share(a, b):
        if rational:
            return a/(a+b)
        r = min(a, b)/max(a, b)
        return (1 if a >= b else r)/(1+r)
    overlap = cast(0)
    opt = {}
    for v in order[:0:-1]:
        p = parents[v-1]
        partial = cast(1) if not p else share(m[p], m[v])
        base, delta = 0, []
        for w in ch[v]:
            a = share(m[w], m[v])
            overlap += partial*a
            partial += a
            skip, own = opt.pop(w)
            base += own
            delta.append(skip-own)
        row = [base, base]
        for j, diff in enumerate(sorted(delta, reverse=True), 1):
            base += diff
            row[0] = max(row[0], base+j*(j-1)//2)
            row[1] = max(row[1], base+j*(j+1)//2)
        opt[v] = row
    top = sum(opt[w][1] for w in ch[0])
    constant = cast(2*n**4-3*n*n-3*n+4)/(3*n)
    v = (constant+overlap)*2/dimension
    if not rational and not np.isfinite(v):
        raise ArithmeticError("Check floating point mass range")
    show = str if rational else float
    return dict(overlap=show(overlap), overlap_supremum=top, variance=show(v),
                infimum=show(2*constant/dimension), supremum=show(2*(constant+top)/dimension),
                prediction=erf(sqrt(max(0., float(v))/8)))

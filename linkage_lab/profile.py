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


def complete_profile(inertias, dimension, *, rational=False):
    """Finite zero-field complete pinned graph, quadratic time and linear storage.

    The N positive eigenvalues are those of M^(1/2) X M^(1/2) where X
    is the Gram matrix of the N positions relative to the pin. Their
    order and common scale do not matter. Includes the vertical vector.
    """
    from fractions import Fraction as Q
    v = [Q(x) if rational else float(x) for x in inertias]
    n = len(v)
    if (not n or min(v) <= 0 or (not rational and not np.isfinite(v).all())
            or type(dimension) is not int or dimension < 2*n+1):
        raise ValueError("Use positive inertias and full rank dimension")
    one = Q(1) if rational else 1.
    t = [0]*n
    overlap = one*0
    if rational:
        for i in range(n):
            for j in range(i):
                u = v[j]/(v[j]+v[i])
                t[i] += u
                t[j] += 1-u
                overlap += u*(1-u)
    else:
        # Bound working memory by a fixed number of rows. Normalize each
        # pair before adding, to avoid overflow on very large inertias.
        x = np.array(v)
        for i in range(0, n, 64):
            y = x[i:i+64, None]
            with np.errstate(under="ignore"):
                r = np.minimum(x, y)/np.maximum(x, y)
                w = np.where(x < y, r, 1.)/(1+r)
                t[i:i+len(y)] = (w.sum(axis=1)-.5).tolist()
                overlap += (r/(1+r)**2).sum()
        overlap = (overlap-n/4)*.5
    pairs = n*(n-1)//2
    spread = sum((x-one*(n-1)/2)**2 for x in t)
    triangles = n*(n-1)*(n-2)//6 + (sum(x*x for x in t)-pairs+2*overlap)/2
    vertical = 2*pairs
    repeated = (n-1)+pairs*(3-5*one/n)-2*overlap
    pure = 4*one/3*(n-3+2*one/n)
    third = (triangles+vertical+repeated+pure)/2
    first = spread/4
    variance = 2*(first+third)/dimension
    if rational:
        return dict(linear=str(first), cubic=str(third), variance=str(variance))
    return dict(linear=float(first), cubic=float(third), variance=float(variance),
                prediction=erf(sqrt(max(0., variance)/8)))


def dense_profile(position_gram, missing, dimension, masses=None, *, tol=1.e-10):
    """Leading variance for a pinned graph missing moving pairs in zero field.

    All pin edges must be present. Input the maximizing position Gram
    matrix, use zero-based moving indices for missing pairs. The returned
    approximation is asymptotic when the number of holes is o(n^2).
    """
    C = np.asarray(position_gram, float)
    if C.ndim != 2 or not len(C) or C.shape != (len(C),)*2 or not 0 < tol < .01:
        raise ValueError("Check square matrix and tolerance")
    n = len(C)
    m = np.ones(n) if masses is None else np.asarray(masses, float)
    if (m.shape != (n,) or not np.isfinite(m).all() or not np.isfinite(C).all()
            or np.any(m <= 0) or not np.allclose(C, C.T, atol=0., rtol=tol)):
        raise ValueError("Expected finite positive masses and symmetric position Gram")
    pairs = list(missing)
    if (any(type(x) is not int or type(y) is not int or x == y or
            not (0 <= x < n and 0 <= y < n) for x, y in pairs)
            or len({tuple(sorted(p)) for p in pairs}) != len(pairs)):
        raise ValueError("Use distinct missing pairs on moving joints")
    # Work in the eigenbasis of the mass-scaled Gram. The tangent columns
    # are symmetrized outer products of inverse position columns.
    eig, U = np.linalg.eigh(C*np.sqrt(m[:, None])*np.sqrt(m))
    if eig[0] <= 0:
        raise ValueError("Expected a resolved positive definite matrix")
    base = complete_profile(eig, dimension)
    extra = 0.
    if pairs:
        W = U.T/np.sqrt(eig[:, None])
        W /= np.linalg.norm(W, axis=0)
        H = W.T@W
        i, j = np.array(pairs).T
        if np.max(np.abs(H[i, j])) > tol:
            raise ValueError("Input fails the determinant stationarity test at missing edges")
        K = H[np.ix_(i, i)]*H[np.ix_(j, j)]+H[np.ix_(i, j)]*H[np.ix_(j, i)]
        # Diagonal of t minus its mean. The self term equals one half.
        score = (eig[None, :]/(eig[:, None]+eig[None, :])).sum(axis=1)-n/2
        overlap = (W[:, i]*W[:, j]).T@score
        extra = float(overlap@np.linalg.solve(K, overlap))
    return dict(complete=base["variance"], projection_squared=2*extra,
                leading_variance=base["variance"]+extra/dimension,
                missing_count=len(pairs))


def separated_profile(precision, missing, order=None):
    """Exact projection for hierarchically scaled inverse position Grams.

    Given rational H, scale row and column order[r] of H by epsilon**r.
    All pin edges are present. Return the limit of the projection term
    as epsilon tends to zero, and its leading contribution to k*variance.
    A finite-N variance on the graph with holes still has a remainder.
    """
    from fractions import Fraction as Q
    from .ports import _arr, _solve
    H = _arr(precision)
    n = len(H)
    if not n or H.shape != (n, n) or np.any(H != H.T):
        raise ValueError("Expected a symmetric positive definite precision")
    indices = list(range(n)) if order is None else list(order)
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(n)):
        raise ValueError("Order must be a permutation of the moving vertices")
    pairs = list(missing)
    if (any(type(i) is not int or type(j) is not int or i == j or not
            (0 <= i < n and 0 <= j < n) or H[i, j] for i, j in pairs)
            or len({tuple(sorted(p)) for p in pairs}) != len(pairs)):
        raise ValueError("Use distinct missing pairs with zero precision entry")
    # Project onto each successive direction in the column flag without
    # computing a square root. R is the Gram of the remaining residuals.
    R = H.copy()
    rhs = np.full(len(pairs), Q(0), dtype=object)
    for t, i in enumerate(indices):
        pivot = R[i, i]
        if pivot <= 0:
            raise ValueError("Precision must be positive definite")
        active = np.flatnonzero(R[i])
        delta = np.outer(R[i, active], R[i, active])/pivot
        score = Q(n-1-2*t, 2)
        for k, (a, b) in enumerate(pairs):
            if R[i, a] and R[i, b]:
                rhs[k] += score*R[i, a]*R[i, b]/pivot
        R[np.ix_(active, active)] -= delta

    # Construct the sparsity graph of the Gram of the pair products.
    # Only blocks with a nonzero projection need a dense solve.
    lookup = {tuple(sorted(pair)): k for k, pair in enumerate(pairs)}
    nbr = [np.flatnonzero(row).tolist() for row in H]
    def gram(k, l):
        i, j = pairs[k]
        a, b = pairs[l]
        return H[i, a]*H[j, b]+H[i, b]*H[j, a]

    seen, sizes, total = set(), [], Q(0)
    for first in range(len(pairs)):
        if not rhs[first] or first in seen:
            continue
        stack, block = [first], []
        seen.add(first)
        while stack:
            k = stack.pop()
            block.append(k)
            i, j = pairs[k]
            for a in nbr[i]:
                for b in nbr[j]:
                    l = lookup.get((min(a, b), max(a, b)))
                    if l is not None and l not in seen and gram(k, l):
                        seen.add(l)
                        stack.append(l)
        K = np.array([[gram(k, l) for l in block] for k in block], dtype=object)
        z = rhs[block]
        total += 2*(z@_solve(K, z[:, None])[:, 0])
        sizes.append(len(block))
    return dict(projection_squared=total, correction=total/2,
                missing_count=len(pairs), solve_sizes=tuple(sizes),
                spread=Q(n*(n*n-1), 12))

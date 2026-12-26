"""Independent NumPy and SciPy baselines. Algorithms and inputs in METHODS.md."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_banded
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu


def incidence(p):
    n = len(p)
    ix = np.flatnonzero(p)
    return (sparse.eye(n, format="csr")-
            sparse.csr_matrix((np.ones(len(ix)), (ix, np.array(p)[ix]-1)), shape=(n, n)))


def stiffness(p, lengths2):
    d = incidence(p)
    return (d.T@sparse.diags(1/np.asarray(lengths2))@d).tocsc()


def solve_response(K, m, sensors, s, loads):
    idx = np.array(sensors)-1
    rhs = np.zeros((len(m), loads.shape[1]))
    w = np.sqrt(m[idx])[:, None]
    rhs[idx] = loads*w
    return splu(K+sparse.diags(s*m)).solve(rhs)[idx]*w


def fit_hidden(K, known, hidden, leaves, adjacent, shift, target):
    """Oracle known static parameters. Analytic Jacobian, positive log masses."""
    m = np.array(known, dtype=float)
    target = np.array(target)
    i = np.asarray(leaves)[adjacent]
    j = np.asarray(leaves)[1+adjacent]
    y = np.eye(len(m))

    def residual_jac(z):
        m[hidden] = np.exp(z)
        g = cho_solve(cho_factor(K+np.diag(shift*m)), y)
        # Each compressed pair G_ij G_00^2 / (G_i0 G_j0) - G_00.
        c = g[i, j]*g[0, 0]**2/(g[i, 0]*g[0, j])

        def dl(x, y):
            return -shift*m[hidden]*g[x][:, hidden]*g[y][:, hidden]/g[x, y, None]
        r = np.zeros_like(i)
        logroot = dl(r, r)
        dc = c[:, None]*(dl(i, j)+2*logroot-dl(i, r)-dl(j, r))
        return (c-g[0, 0]-target)/target, (dc-g[0, 0]*logroot)/target[:, None]
    sol = least_squares(lambda x: residual_jac(x)[0], np.zeros(len(hidden)),
                        jac=lambda x: residual_jac(x)[1], method="lm",
                        max_nfev=100, xtol=1.e-12, ftol=1.e-12, gtol=1.e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.exp(sol.x), sol.nfev


def importance(m, k, samples, rng, *, free=False, batch=1024):
    """Uniform angles, log-tridiagonal determinant weights, no resampling."""
    inv = 1/m if free else np.r_[0., 1/m]
    d = inv[1:]+inv[:-1]
    beta = (inv[1:-1]/d[:-1])*(inv[1:-1]/d[1:])
    logw, observables = [], []
    for first in range(0, samples, batch):
        size = (len(beta), min(samples-first, batch))
        if k == 2:
            c = np.cos(rng.uniform(0, 2*np.pi, size))
        elif k == 3:
            c = rng.uniform(-1, 1, size)
        else:
            c = 2*rng.beta((k-1)/2, (k-1)/2, size)-1
        c *= c
        pivot = np.ones(size[1])
        z = np.zeros(size[1])
        for q, u in zip(beta, c):
            pivot = 1-q*u/pivot
            z += np.log(pivot)
        logw.extend(.5*z)
        observables.extend(c.mean(axis=0))
    logw = np.asarray(logw)
    ratio = np.exp(logw-logw.max())
    weights = ratio/ratio.sum()
    return dict(weight_ess=1/(weights@weights), estimate=weights@np.array(observables),
                log10_estimated_acceptance=(logw.max()+np.log(ratio.mean()))/np.log(10))


def projector_inputs(p, m, u):
    n, k = u.shape
    b = incidence(p)
    g = sparse.hstack([sparse.diags(a)@b for a in u.T], format="csr")
    mass = sparse.diags(np.tile(m, k), format="csc")
    return g, mass, sparse.diags(1/mass.diagonal(), format="csc")


def kkt(data, v):
    g, mass, _ = data
    mat = sparse.bmat([[mass, g.T], [g, None]], format="csc")
    # Child labels exceed their parents in all benchmark topologies.
    # Eliminate a complete leaf block and its constraint before the parent.
    # These leading blocks are invertible. Avoid numerical row pivoting.
    perm = np.arange(mat.shape[0]).reshape(-1, len(v)).T[::-1].ravel()
    rhs = np.r_[mass@v.T.ravel(), np.zeros(len(v))]
    sol = np.empty_like(rhs)
    sol[perm] = splu(mat[perm, :][:, perm], permc_spec="NATURAL",
                     diag_pivot_thresh=0.).solve(rhs[perm])
    return sol[:v.size].reshape(v.T.shape).T


def sparse_schur(data, v):
    g, _, mi = data
    t = mi@g.T
    lag = splu((g@t).tocsc()).solve(g@v.T.ravel())
    return v-(t@lag).reshape(v.T.shape).T


def banded(m, u, v):
    # Specialized tridiagonal solve, chain only.
    inv = 1/m
    diag = np.r_[0, inv[:-1]]+inv
    off = -inv[:-1]*np.sum(u[1:]*u[:-1], axis=1)
    b = np.sum(u*np.diff(v, axis=0, prepend=np.zeros_like(v[:1])), axis=1)
    coeff = solve_banded((1, 1), np.array([np.r_[0, off], diag, np.r_[off, 0]]), b)
    r = coeff[:, None]*u
    r[:-1] -= r[1:]
    return v-r*inv[:, None]

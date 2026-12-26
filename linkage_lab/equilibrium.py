"""Maximum determinant and independent field-free Liouville samples."""
import numpy as np


def equilibrium(model, energy, *, tol=2e-11, iterations=100):
    """Damped Newton solve of the dual of the full-rank Gram centre problem.

    Works on arbitrary connected simple pinned graphs. Failure to converge
    does not imply infeasibility. No feasible primal initial point is needed.
    """
    B, m, g, n = model.B, model.m, model.g, model.n
    l2 = model.l**2
    if not np.isfinite(energy) or (g == 0 and energy <= 0) or not 0 < tol < .001:
        raise ValueError("Check the energy and tolerance")
    c = 1/l2
    t = n/(2*max(abs(energy), abs(g)*sum(m)*np.mean(model.l), 1e-15))

    def values(c, t):
        L = (B*c) @ B.T
        chol = np.linalg.cholesky(L)
        R = np.linalg.solve(chol, np.eye(n))
        P = R.T @ R
        w = -t*g*(P @ m)
        D = B.T @ P @ B
        u = B.T @ w
        f = c@l2 + 2*t*energy - t*g*(w@m) - 2*np.log(np.diag(chol)).sum() - n*np.log(t)
        grad = np.r_[l2-np.diag(D)-u*u, 2*(energy-g*(m@w))-n/t]
        error = max(np.max(abs(grad[:-1])/l2), abs(grad[-1])*t/n)
        return f, grad, error, P, w, D, u

    for _ in range(iterations):
        f, grad, err, P, w, D, u = values(c, t)
        if err <= tol:
            G = np.zeros((2*n+1, 2*n+1))
            G[:n+1, :n+1] = np.outer(np.r_[1, w], np.r_[1, w])
            G[1:n+1, 1:n+1] += P
            G[n+1:, n+1:] = np.diag(1/(m*t))
            np.linalg.cholesky(G)
            return model.validate(G)
        H = np.empty((len(c)+1, len(c)+1))
        H[:-1, :-1] = D*(D+2*np.outer(u, u))
        H[-1, :-1] = H[:-1, -1] = -2*u*u/t
        H[-1, -1] = n/t**2+2*g*g*(m @ P @ m)
        step = np.linalg.solve(H, -grad)
        for i in range(50):
            h = .5**i
            cn, tn = c+h*step[:-1], t+h*step[-1]
            if tn <= 0:
                continue
            try:
                f1, _, err1, *_ = values(cn, tn)
            except np.linalg.LinAlgError:
                continue
            if f1 <= f+.01*h*(grad@step) or (err < 1e-5 and err1 < err/2):
                c, t = cn, tn
                break
        else:
            raise ArithmeticError("Dual line search failed. Check lengths and energy.")
    raise ArithmeticError("No convergence. Check conditioning and strict feasibility.")


def liouville(model, energy, dimension, rng=None, *, attempts=10000):
    """One independent microcanonical Gram sample on a zero-field tree.

    Returns (G, proposals). Small Gaussian factors only, even for huge k.
    """
    n, B, m = model.n, model.B, model.m
    d = 2*n+1
    if (B.shape[1] != n or model.g != 0 or not np.isfinite(energy) or energy <= 0
            or type(dimension) is not int or dimension < d):
        raise ValueError("Use a tree, zero field, positive energy, dimension >= 2*N+1")
    rng = np.random.default_rng(rng)
    for j in range(1, attempts+1):
        # QR of k by d iid standard normal columns, in their own span.
        Z = np.triu(rng.standard_normal((d, d)), 1)
        np.fill_diagonal(Z, np.sqrt(rng.chisquare(dimension-np.arange(d))))
        e = Z[:, 0]/Z[0, 0]
        R = Z[:, 1:n+1]
        R *= model.l/np.linalg.norm(R, axis=0)
        C = (R.T @ R)*model.J
        L = np.linalg.cholesky(C)
        log_p = np.sum(np.log(np.diag(L))-0.5*np.log(np.diag(C)))
        if np.log(max(rng.random(), np.finfo(float).tiny)) > log_p:
            continue
        X = np.linalg.solve(B.T, R.T).T
        V = Z[:, n+1:]/np.sqrt(m)
        impulse = np.linalg.solve(C, np.diag(R.T @ V @ B))
        V -= (R*impulse) @ model.W
        V *= np.sqrt(2*energy/((V*V).sum(axis=0) @ m))
        F = np.column_stack((e, X, V))
        return model.validate(F.T @ F), j
    raise ArithmeticError("Rejection limit reached. Increase attempts or dimension.")


def deficit(G, maximum):
    """Log determinant deficit. Both arguments must be positive definite."""
    a, b = np.asarray(G), np.asarray(maximum)
    if (a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1] or
            not all(np.isfinite(x).all() and np.allclose(x, x.T) for x in (a,b))):
        raise ValueError("Expected two finite symmetric matrices of the same size")
    L = np.linalg.cholesky(b)
    R = np.linalg.solve(L, np.linalg.cholesky(a))
    return float(-2*np.log(np.diag(R)).sum())


def dimension(G, *, alpha=0.05):
    """Estimate ambient k from one full-rank Gram state or an independent batch.

    No geometry or masses are required. Columns must be [e, positions, velocities].
    Chebyshev coverage assumes normalized microcanonical samples from the
    full-rank regime with the same k and number of moving masses. The returned
    continuous interval is for k. Only reciprocal residual dimension is unbiased.
    """
    a = np.asarray(G, dtype=float)
    if a.ndim == 2:
        a = a[None, ...]
    if (a.ndim != 3 or not len(a) or a.shape[1] != a.shape[2] or
            a.shape[1] % 2 != 1 or a.shape[1] < 5 or not np.isfinite(a).all() or
            not np.allclose(a, a.swapaxes(1, 2), rtol=1e-10, atol=1e-14) or
            not np.allclose(a[:,0,0], 1.) or not 0 < alpha < 1):
        raise ValueError("Use full Gram matrices with vertical, N >= 2 and 0 < alpha < 1")
    n = a.shape[1]//2
    # The trailing Cholesky factor is a square root of the Schur complement.
    try:
        L = np.linalg.cholesky(a)[:, n+1:, n+1:]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Expected positive definite matrices") from exc
    U = L / np.linalg.norm(L, axis=2, keepdims=True)
    i, j = np.triu_indices(n, 1)
    S = U @ U.swapaxes(1, 2)
    r = float(np.mean(S[:,i,j]**2))
    if not 0 < r <= 1:
        raise ValueError("No finite estimate for zero or invalid residual correlations")
    err = (2 / (len(a)*len(i)*alpha))**.5
    lower = n + 1 + max(n, (1-err)/r)
    upper = n + 1 + (1+err)/r
    # On an exceptional observation the confidence set can be empty.
    return dict(moving=n, samples=len(a), reciprocal_residual=r,
                estimate=n+1+1/r, alpha=alpha,
                confidence=[lower, upper] if lower <= upper else None)


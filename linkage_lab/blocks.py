"""Matrix moments of anisotropic tree operators in fixed vertex frames."""
import numpy as np

from .tomography import _dfs, _schedule


def _symmetric(a, tol):
    if not np.isfinite(a).all() or np.max(np.abs(a-a.swapaxes(-2, -1))) > tol*max(1., np.max(np.abs(a))):
        raise ValueError("Expected finite symmetric blocks")
    return (a+a.swapaxes(-2, -1))*.5


def _positive(a):
    w, q = np.linalg.eigh(a)
    if not w[0] > 0:
        raise ValueError("Lost positive definiteness. Check moments and conditioning.")
    return w, q


def _reciprocal(a, d):
    out = np.empty((d+1, *a.shape[1:]))
    out[0] = np.eye(a.shape[1])
    for t in range(1, d+1):
        out[t] = -np.sum(a[1:t+1]@out[t-1::-1], axis=0)
    return out


def _prod(x, y, d):
    return np.array([np.sum(x[:i+1]@y[i::-1], axis=0) for i in range(d+1)])


def _den(v, ch, diag, bond, down, degree, omit=None):
    k = diag.shape[1]
    t = np.zeros((max(2, degree+1), k, k))
    t[0] = np.eye(k)
    t[1] = -diag[v]
    if degree > 1:
        for w in ch[v]:
            if w != omit:
                t[2:] -= bond[w]@down[w][:degree-1]@bond[w]
    return t


def block_moments(parents, diagonal, bonds, *, tol=1.e-10):
    """Forward diagonal data in moment_plan order for A_vp = -bonds[v-1].

    Each array has shape (n,k,k). Put a zero placeholder at the first
    moving vertex in bonds. Diagonal blocks may be indefinite.
    """
    ch, order, via, demand, work = _schedule(parents)
    a, b = [np.asarray(x, dtype=float) for x in (diagonal, bonds)]
    if (a.ndim != 3 or a.shape != b.shape or a.shape[0] != len(order)
            or a.shape[1] != a.shape[2] or not a.shape[1] or not 0 < tol < 1):
        raise ValueError("Expected (n,k,k) blocks and a positive tolerance")
    a, b = [np.concatenate((np.zeros_like(x[:1]), _symmetric(x, tol))) for x in (a, b)]
    if np.any(b[order[0]]):
        raise ValueError("Expected a zero root bond")
    down, up = {}, {}
    for v in reversed(order):
        p = parents[v-1]
        if p:
            _positive(b[v])
            q = max(0, work[p]-2)
            down[v] = _reciprocal(_den(v, ch, a, b, down, q), q)
    eye = np.eye(a.shape[1])[None]
    for v in order:
        for w in ch[v]:
            if w != via[v]:
                up[w] = eye
                continue
            d = demand[v]
            t = _den(v, ch, a, b, down, d, omit=w)
            if d > 1 and parents[v-1]:
                t[2:] -= b[v]@up[v][:d-1]@b[v]
            up[w] = _reciprocal(t, d)
    result = []
    for v in _dfs(ch)[0]:
        d = demand[v]
        t = _den(v, ch, a, b, down, d)
        if parents[v-1]:
            t[2:] -= b[v]@up[v]@b[v]
        result.append(_symmetric(_reciprocal(t, d)[1:], tol))
    return result


def recover_blocks(parents, rows, *, tol=1.e-9, check=True):
    """Invert the minimal diagonal matrix data in floating point.

    Requires real symmetric positive definite bonds in the recorded
    frames. The returned error measures the forward residual only.
    """
    ch, order, via, demand, work = _schedule(parents)
    leaves = _dfs(ch)[0]
    if len(rows) != len(leaves) or not 0 < tol < 1:
        raise ValueError("Expected one row array per leaf and a positive tolerance")
    g, down = {}, {}
    k = None
    for v, row in zip(leaves, rows):
        data = np.asarray(row, dtype=float)
        if data.ndim == 3 and k is None:
            k = data.shape[-1]
        if not k or data.shape != (demand[v], k, k):
            raise ValueError("Each leaf needs (orders,k,k) data")
        g[v] = np.concatenate((np.eye(k)[None], _symmetric(data, tol)))
    a, b = np.zeros((2, len(order)+1, k, k))
    for v in reversed(order):
        x = g.pop(v)
        a[v] = x[1]
        p = parents[v-1]
        if not p:
            continue
        t = _den(v, ch, a, b, down, work[v])
        w, q = _positive(_symmetric(x[2]-x[1]@x[1]+t[2], tol))
        b[v] = (q*np.sqrt(w))@q.T
        down[v] = _reciprocal(t, max(0, work[p]-2))
        if via[p] == v:
            inv = (q/np.sqrt(w))@q.T
            d = demand[v]
            h = _prod(t, _prod(x, t, d), d)-t[:d+1]
            g[p] = _symmetric(inv@h[2:]@inv, tol)
            g[p][0] = np.eye(k)
    out = dict(diagonal=a[1:], bonds=b[1:])
    if check:
        fwd = block_moments(parents, **out, tol=tol)
        err = max(np.max(abs(x-y))/max(1., np.max(abs(y))) for x, y in zip(fwd, rows))
        if err > tol:
            raise ArithmeticError("Forward residual exceeds tolerance")
        out["residual"] = float(err)
    return out

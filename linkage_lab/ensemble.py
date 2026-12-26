"""Sampling rigid rods under the intrinsic kinetic volume measure."""
from math import exp, log, lgamma, cosh

import numpy as np

from .cartesian import CartesianTree, _unit


def _choice(logs, rng):
    w = np.exp(logs-np.max(logs))
    if not np.isfinite(w).all():
        raise ArithmeticError("Empty allocation")
    return int(np.searchsorted(np.cumsum(w), rng.random()*w.sum(), side="right").clip(max=len(w)-1))


def _volume_frame(rng, k, j):
    """Draw j unit vectors tilted by their squared exterior volume."""
    if j == 1:
        return _unit(rng.normal(size=(1, k)))
    frame = np.linalg.qr(rng.normal(size=(k, j)), mode="reduced")[0]
    # Randomize signs because the QR diagonal convention is backend specific.
    frame *= rng.choice([-1., 1.], size=j)
    vectors = frame.T.copy()
    for i in range(1, j):
        t = rng.beta((k-i)*.5+1, i*.5)
        vectors[i] = (np.sqrt(t)*frame[:, i] +
                      np.sqrt(1-t)*(_unit(rng.normal(size=i))@frame[:, :i].T))
    return vectors


class VolumeSampler:
    """Tree partition function and independent states in any dimension k>=2.

    A one-time message pass computes log E det C. The reference directions
    are independent uniform unit vectors. C uses unit normals. A separate
    rejection correction gives the square-root density of rigid mechanics.
    """

    def __init__(self, tree, dimension):
        if (not isinstance(tree, CartesianTree) or tree.gravity != 0 or
                type(dimension) is not int or dimension < 2):
            raise ValueError("Use a CartesianTree, no gravity and integer dimension >= 2")
        k = dimension
        self.tree, self.k = tree, k
        self.msg = np.zeros((tree.n+1, 2))
        self.history, self.weights = {}, {}
        # Second pass in this same recurrence gives the analytic lower bound
        # E sqrt(D)/sqrt(E D) >= E_alloc prod_v gamma(j_v).
        bound = np.zeros_like(self.msg)
        cap = min(k, max(len(c) for c in tree.children[1:])+1)
        log_beta = np.r_[0., np.cumsum(np.log1p(-np.arange(cap, dtype=float)/k))]
        z = lgamma(k/2)-lgamma((k+1)/2)
        log_gamma = np.r_[0., np.cumsum([lgamma((k-i+1)/2)-lgamma((k-i)/2)+z
                                        for i in range(cap)])]-.5*log_beta
        for v in tree.order[::-1]+1:
            ch = tree.children[v]
            limit = min(len(ch)+1, k)
            h = log_beta[:limit+1]-log(tree.m[v-1])*np.arange(limit+1)
            for table, local in [(self.msg, h), (bound, h+log_gamma[:limit+1])]:
                rows = [np.array([0.])]
                for w in ch:
                    prev = rows[-1]
                    d = min(len(prev)+1, k+1)
                    nxt = np.full(d, -np.inf)
                    nxt[:len(prev)] = prev+table[w, 1]
                    nxt[1:] = np.logaddexp(nxt[1:], prev[:d-1]+table[w, 0])
                    rows.append(nxt)
                for inc in (0, 1):
                    q = min(len(rows[-1]), k+1-inc)
                    scores = rows[-1][:q]+local[inc:inc+q]
                    table[v, inc] = np.logaddexp.reduce(scores)
                    if table is self.msg:
                        self.weights[v, inc] = scores
                if table is self.msg:
                    self.history[v] = rows
        roots = tree.children[0]
        self.log_mean_det = float(self.msg[roots, 1].sum())
        self.log_acceptance_bound = min(0., float(bound[roots, 1].sum()-self.log_mean_det))

    def allocation(self, rng):
        """Sample the owner vertex of each rod under the determinant tilt."""
        rng = np.random.default_rng(rng)
        owner = np.arange(self.tree.n+1)
        for v in self.tree.order+1:
            inc = int(owner[v] == v)
            ch = self.tree.children[v]
            if not ch:
                continue
            j = _choice(self.weights[v, inc], rng)
            for i in range(len(ch)-1, -1, -1):
                if not j:
                    break
                w = ch[i]
                row = self.history[v][i]
                if j == len(row):
                    here = True
                else:
                    a = row[j-1]+self.msg[w, 0]
                    b = row[j]+self.msg[w, 1]
                    here = rng.random() < exp(a-np.logaddexp(a, b))
                if here:
                    owner[w] = v
                    j -= 1
        return owner[1:]

    def tilted(self, rng=None):
        """Independent directions under det C, before square-root correction."""
        rng = np.random.default_rng(rng)
        owner = self.allocation(rng)
        groups = {}
        for j, v in enumerate(owner):
            groups.setdefault(v, []).append(j)
        singles = [a[0] for a in groups.values() if len(a) == 1]
        u = np.empty((len(owner), self.k))
        u[singles] = _unit(rng.normal(size=(len(singles), self.k)))
        for a in groups.values():
            if len(a) > 1:
                u[a] = _volume_frame(rng, self.k, len(a))
        return u

    def propose(self, rng=None):
        """One equally mixed draw and its conditional acceptance probability."""
        rng = np.random.default_rng(rng)
        shape = (self.tree.n, self.k)
        u = self.tilted(rng) if rng.random() < .5 else _unit(rng.normal(size=shape))
        _, ld = self.tree.project(np.zeros(shape), u)
        a = abs(.5*(ld-self.log_mean_det))
        p = 1/cosh(a) if a < 700 else 2*exp(-a)
        return u, p

    def draw(self, energy, rng=None, *, attempts=10000):
        """Independent microcanonical (x,v,attempts). No partial draws on failure."""
        rng = np.random.default_rng(rng)
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError("Expected positive energy")
        for i in range(1, attempts+1):
            u, p = self.propose(rng)
            if rng.random() < p:
                return (*self.tree.state(u, energy, rng), i)
        raise ArithmeticError("Rejection limit reached. For long chains use chain_directions.")


def _cosines(rng, k, size):
    if k == 2:
        return np.cos(rng.uniform(-np.pi, np.pi, size))
    if k == 3:
        return rng.uniform(-1, 1, size)
    return 2*rng.beta(.5*(k-1), .5*(k-1), size=size)-1


def chain_cosines(masses, dimension, count=1, rng=None, *, free=False):
    """Independent intrinsic equilibrium cosines by balanced determinant joins.

    Pinned case has n moving masses and n rods. With free=True give n+1
    masses for n free rods. Returns (cosines, work) of shape (count,n-1)
    and counts by merge level. No Markov chain or burn-in is used.
    """
    rng = np.random.default_rng(rng)
    m = np.asarray(masses, dtype=float)
    k, n = dimension, len(m)-int(free)
    if (m.ndim != 1 or n < 1 or not np.isfinite(m).all() or min(m) <= 0 or
            type(k) is not int or k < 2 or type(count) is not int or count <= 0):
        raise ValueError("Check masses, dimension and count")
    inv = 1/m if free else np.r_[0., 1/m]
    if not np.isfinite(inv).all():
        raise ValueError("Rescale extreme masses")
    diag = inv[:-1]+inv[1:]
    beta = (inv[1:-1]/diag[:-1])*(inv[1:-1]/diag[1:])
    # Complete the dyadic tree with isolated singleton blocks.
    L = (n-1).bit_length()
    N = 1 << L
    coupling = np.zeros(N)
    coupling[1:n] = beta
    out = np.zeros((count, N))
    attempts = [0]*L
    failures = [0]*L

    def generate(ids, size, level):
        if size == 1:
            return np.ones((3, len(ids)))
        state = np.ones((3, len(ids)))
        pending = np.flatnonzero(ids % N+1 < n)
        half = size//2
        while len(pending):
            start = ids[pending]
            mid = start+half
            both = generate(np.r_[start, mid], half, level-1)
            (u, v, w), (x, y, z) = np.split(both, 2, axis=1)
            # Incomplete blocks ending before mid return the left state.
            real = mid % N < n
            cos = _cosines(rng, k, len(mid))
            q = coupling[mid % N]*cos**2
            prob2 = 1-q*v*x
            if np.any(prob2 <= 0) or not np.isfinite(prob2).all():
                raise ArithmeticError("Unresolved positive determinant. Check mass scale.")
            keep = rng.random(len(mid))**2 < prob2
            attempts[level-1] += int(real.sum())
            failures[level-1] += int((~keep).sum())
            out.flat[mid[keep]] = cos[keep]
            vals = np.array([u+q*w*x/prob2, np.where(real, y+q*z*v/prob2, v),
                             np.where(real, q*w*z/prob2**2, w)])
            state[:, pending[keep]] = vals[:, keep]
            pending = pending[~keep]
        return state

    generate(np.arange(count)*N, N, L)
    return out[:, 1:n].copy(), dict(trials=attempts, rejected=failures)


def chain_directions(masses, dimension, count=1, rng=None, *, free=False):
    """Return unit rod directions (count, rods, k) and the work report."""
    rng = np.random.default_rng(rng)
    c, stats = chain_cosines(masses, dimension, count, rng, free=free)
    k = dimension
    n = c.shape[1]+1
    if k == 2:
        angles = np.empty((count, n))
        angles[:, 0] = rng.uniform(-np.pi, np.pi, count)
        angles[:, 1:] = np.arccos(c)*rng.choice([-1., 1.], size=c.shape)
        phi = np.cumsum(angles, axis=1)
        u = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    else:
        u = rng.normal(size=(count, n, k))
        u[:, 0] = _unit(u[:, 0])
        for j in range(n-1):
            v, w = u[:, j], u[:, j+1]
            w -= np.einsum("ij,ij->i", w, v)[:, None]*v
            t = c[:, j, None]
            u[:, j+1] = t*v+np.sqrt(1-t*t)*_unit(w)
    return u, stats

"""Independent samples on free or pinned trees by exterior multiplication.

A cluster retains at most two boundary vertices. At each such vertex the
coordinates are pairs of equal-cardinality subsets indexing the two copies
of an exterior power. Their trace sums the local squared minors. No implicit
regularisation or replacement by a diagonal determinant is used.
"""
from functools import lru_cache
from math import comb, log
import numpy as np

from .cartesian import CartesianTree, _unit


def _split(edges, boundary, ends):
    """Split at the centroid or its projection on the boundary path."""
    adj = {}
    for i in edges:
        a, b = ends[i]
        adj.setdefault(a, []).append((b, i))
        adj.setdefault(b, []).append((a, i))
    root = boundary[0] if boundary else next(iter(adj))
    parent, order = {root: None}, [root]
    for v in order:
        for w, _ in adj[v]:
            if w != parent[v]:
                parent[w] = v
                order.append(w)
    size = dict.fromkeys(order, 1)
    for v in order[:0:-1]:
        size[parent[v]] += size[v]
    c = next(v for v in order if size[v]*2 >= len(order) and all(size[w]*2 <= len(order)
                                    for w, _ in adj[v] if w != parent[v]))
    if len(boundary) == 2:
        path = set()
        w = boundary[1]
        while w is not None:
            path.add(w)
            w = parent[w]
        while c not in path:
            c = parent[c]
    arms = []
    for w, i in adj[c]:
        arm = [i]
        stack = [(c, w)]
        mark = None
        while stack:
            p, a = stack.pop()
            if a in boundary:
                mark = a
            for b, j in adj[a]:
                if b != p:
                    arm.append(j)
                    stack.append((a, b))
        arms.append((arm, mark))
    # The only large arm after projection has no inherited boundary.
    arms.sort(key=lambda x: -len(x[0]))
    bins = []
    for arm, mark in arms:
        for cell in bins:
            if (mark is None or cell[1] is None) and 3*(len(cell[0])+len(arm)) <= 2*len(edges):
                cell[0].extend(arm)
                if mark is not None:
                    cell[1] = mark
                break
        else:
            bins.append([arm, mark])
    bins.sort(key=lambda b: b[1] is not None)
    return c, bins


@lru_cache(maxsize=8)
def _exterior(k):
    masks = range(1 << k)
    pairs = [(u, v) for u in masks for v in masks if u.bit_count() == v.bit_count()]
    index = {p: i for i, p in enumerate(pairs)}
    grade = np.array([u.bit_count() for u, _ in pairs])
    trace = np.array([u == v for u, v in pairs])
    singles = np.array([index[1 << i, 1 << j] for i in range(k) for j in range(k)])

    def sign(a, b):
        return (-1)**sum((a >> (j+1)).bit_count() for j in range(k) if b >> j & 1)

    table = []
    for i, (s, t) in enumerate(pairs):
        for j, (u, v) in enumerate(pairs):
            if not (s & u or t & v):
                table.append((i, j, index[s | u, t | v], sign(s, u)*sign(t, v)))
    return grade, trace, singles, np.array(table).T


@lru_cache(maxsize=12)
def _coordinates(k, arity):
    grade, trace, _, _ = _exterior(k)
    size = len(grade)**arity
    ix = np.indices((len(grade),)*arity).reshape(arity, size)
    codes = np.zeros(size, dtype=int)
    diag = np.ones(size, dtype=bool)
    for a in ix:
        codes = codes*(k+1)+grade[a]
        diag &= trace[a]
    table = np.zeros((size, (k+1)**arity))
    t = np.flatnonzero(diag)
    table[t, codes[t]] = 1
    for x in (codes, diag, table):
        x.flags.writeable = False
    return codes, diag, table


@lru_cache(maxsize=8)
def _wedge(k, open_joint):
    """Exterior multiplication, optionally tracing out the joined vertex."""
    grade, tr, _, table = _exterior(k)
    d = len(grade)
    ix, iy, out, signs = table
    if not open_joint:
        ok = tr[out]
        ix, iy, signs = ix[ok], iy[ok], signs[ok]
        out = np.zeros(len(ix), dtype=int)
    w = np.zeros((d, d, d if open_joint else 1))
    w[ix, iy, out] = signs
    w.flags.writeable = False
    return w.reshape(d, -1)


class _Block:
    def __init__(self, boundary, k):
        self.boundary, self.k = tuple(sorted(boundary)), k
        self.d = len(_exterior(k)[0])
        self.shape = (self.d,)*len(boundary)
        self.s = (k+1)**len(boundary)
        self.size = self.d**len(boundary)
        self.codes, self.diag, self.trace = _coordinates(k, len(boundary))

    def axis(self, v):
        return np.moveaxis(np.arange(self.size).reshape(self.shape),
                           self.boundary.index(v), -1).reshape(-1, self.d)

    def codes_at(self, v):
        return np.moveaxis(np.arange(self.s).reshape((self.k+1,)*len(self.boundary)),
                           self.boundary.index(v), -1).reshape(-1, self.k+1)


class _Rod(_Block):
    def __init__(self, boundary, k, edge, ends, mu):
        super().__init__(boundary, k)
        self.edges, self.height = [edge], 0
        self.rows = np.zeros(self.size)
        self.outer = []
        unit = _exterior(k)[2]
        scale = max(mu[v] for v in ends)
        for v in ends:
            if v in boundary:
                self.outer.append((self.axis(v)[0, unit], mu[v]/scale))
            else:
                self.rows[0] += mu[v]/scale
        self.mean = self.rows@self.trace
        for ids, weight in self.outer:
            self.mean[self.codes[ids[0]]] += weight
        self.scale = log(scale)

    def value(self, u):
        a = np.broadcast_to(self.rows, (len(u), self.size)).copy()
        outer = (u[:, :, None]*u[:, None, :]).reshape(len(u), -1)
        for ids, weight in self.outer:
            a[:, ids] = outer*weight
        return a


class _Join(_Block):
    def __init__(self, boundary, k, a, b, v):
        super().__init__(boundary, k)
        self.edges = a.edges+b.edges
        self.height = 1+max(a.height, b.height)
        self.a, self.b = a, b
        self.groups = []
        # Index maps for the other (at most one per side) open joints.
        def indices(arity):
            dims = (arity,)*len(self.boundary)
            grid = np.arange(arity**len(self.boundary)).reshape(dims)
            other = [next((w for w in t.boundary if w != v), None) for t in (a, b)]
            perm = [self.boundary.index(w) for w in other+[v] if w is not None and w in boundary]
            return grid.transpose(perm).reshape(-1, arity if v in boundary else 1)

        # For each child pair the parent state is forced.
        self.trans = np.full((a.s, b.s), -1)
        self.mean = np.zeros(self.s)
        slots = indices(k+1)
        for l, (left, right) in enumerate((i, j) for i in a.codes_at(v) for j in b.codes_at(v)):
            for i, x in enumerate(left):
                for j, y in enumerate(right[:k+1-i]):
                    p = slots[l, i+j if v in boundary else 0]
                    self.trans[x, y] = p
                    self.mean[p] += a.mean[x]*b.mean[y]*comb(k-i, j)/comb(k, j)
        scale = self.mean.max()
        if not scale > 0:
            raise ArithmeticError("Underflow at a joint. Rescale or use higher precision.")
        self.mean /= scale
        self.scale = a.scale+b.scale+log(scale)
        self.factor = scale
        self.left, self.right = a.axis(v), b.axis(v)
        self.slots = indices(self.d).ravel()
        self.wedge = _wedge(k, v in boundary)

    def value(self, x, y):
        t = len(x)
        z = (x[:, self.left]@self.wedge).reshape(t, len(self.left), self.d, -1)
        z = y[:, self.right] @ z.transpose(0, 2, 1, 3).reshape(t, self.d, -1)
        z = z.reshape(t, len(self.right), len(self.left), -1).swapaxes(1, 2)
        val = np.empty((t, self.size))
        val[:, self.slots] = z.reshape(t, -1)
        return val


def _build(tree, root_mass, k):
    mu = np.r_[0. if root_mass is None else 1./root_mass, 1./tree.m]
    if not np.isfinite(mu).all() or (root_mass is not None and mu[0] <= 0):
        raise ValueError("Check inverse masses")
    ends = list(zip(tree.parents, range(1, tree.n+1)))

    def rec(edges, bd):
        if len(edges) == 1:
            return _Rod(bd, k, edges[0], ends[edges[0]], mu)
        v, bins = _split(edges, bd, ends)
        node = None
        for h, (group, mark) in enumerate(bins):
            sub = rec(group, (v,) if mark is None else (v, mark))
            if node is None:
                node = sub
            else:
                new = bd if h == len(bins)-1 else set(node.boundary)|set(sub.boundary)
                node = _Join(new, k, node, sub, v)
        return node
    return rec(list(range(tree.n)), ())


class _Budget(ArithmeticError):
    pass


class _Stream:
    """Compiled envelope. The two child targets are fixed before any draw."""
    def __init__(self, node, weights, alpha, balance=None):
        self.node, self.alpha = node, alpha
        weights = np.where(node.mean > 0, weights, 0.)
        self.weights = weights
        self.w = weights[node.codes]*node.diag
        if not isinstance(node, _Join):
            return
        a, b = node.a, node.b
        h = np.r_[weights, 0.][node.trans]
        h[a.mean == 0, :] = 0
        h[:, b.mean == 0] = 0
        # Two feasible factorizations. Alternate row and column maxima,
        # then use their geometric mean. Both dominate every coefficient.
        def envelope(m, r):
            x = np.max(m*r, axis=1)
            y = np.max(m/np.where(x > 0, x, 1)[:, None], axis=0)
            return x, y
        x, y = envelope(h, b.mean if balance is None else balance[b])
        t, s = envelope(h.T, a.mean if balance is None else balance[a])
        x, y = np.sqrt(x)*np.sqrt(s), np.sqrt(y)*np.sqrt(t)
        sx, sy = x.max(), y.max()
        if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
            raise ArithmeticError("Unresolved envelope")
        self.scale = sx*sy
        self.a, self.b = _Stream(a, x/sx, alpha, balance), _Stream(b, y/sy, alpha, balance)

    def take(self, count, rng, work):
        # Accepted surplus belongs to this particular immutable tilt.
        # No buffers are shared across calls to draw.
        cache = work["store"]
        ready = cache.pop(self, None)
        left = 0 if ready is None else len(ready[0])
        if left < count:
            fresh = self._take(count-left, rng, work)
            ready = fresh if left == 0 else tuple(np.concatenate(pair)
                                                for pair in zip(ready, fresh))
        if len(ready[0]) > count:
            cache[self] = tuple(t[count:].copy() for t in ready)
        return tuple(t[:count] for t in ready)

    def _take(self, count, rng, work):
        node = self.node
        pad = 16 if node.k <= 3 else 4
        if isinstance(node, _Rod):
            work["constant"].setdefault(self, log(node.mean @ self.weights)+node.scale)
            count = max(pad, count)
            work["rods"] += count
            u = _unit(rng.normal(size=(count, node.k)))
            return u[:, None, :], node.value(u)
        work["constant"].setdefault(self, log(self.scale))
        result = np.empty((count+pad, len(node.edges), node.k))
        states = np.empty((count+pad, node.size))
        start = 0
        while start < count:
            n = max(pad, count-start)
            work["joins"] += n
            if work["limit"] is not None and work["joins"] > work["limit"]:
                raise _Budget("Join budget exceeded. No partial sample returned.")
            u, x = self.a.take(n, rng, work)
            v, y = self.b.take(n, rng, work)
            z = node.value(x, y)
            denom = ((x @ self.a.w)*(y @ self.b.w))*self.scale
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (z @ self.w)/denom
            if not np.isfinite(ratio).all() or ratio.min() < -1e-10 or ratio.max() > 1+1e-10:
                raise ArithmeticError("Unresolved exterior product. Check conditioning.")
            ok = rng.random(n) < np.clip(ratio, 0, 1)**self.alpha
            stats = work["counts"]
            trials, hits = stats.get(self, (0, 0))
            goal = work["goal"]
            if hits < goal:
                successes = np.flatnonzero(ok)
                if hits+len(successes) >= goal:
                    stats[self] = (trials+int(successes[goal-hits-1])+1, goal)
                else:
                    stats[self] = (trials+n, hits+len(successes))
            stop = start+int(ok.sum())
            cut = len(node.a.edges)
            result[start:stop, :cut] = u[ok]
            result[start:stop, cut:] = v[ok]
            keep = z[ok]
            states[start:stop] = keep / np.max(np.abs(keep), axis=1, keepdims=True)
            start = stop
        return result[:start], states[:start]


class BranchSampler:
    """Draw directions with density proportional to det(C)**power.

    Pass a field-free CartesianTree. A positive root_mass releases the pivot.
    Uses first moments to choose envelopes. These affect cost only. The
    executable default targets k=2,3. The dense exterior implementation
    costs exponentially in k. Use chain_directions on long paths.
    """
    def __init__(self, tree, dimension=3, *, root_mass=None, power=.5):
        if (not isinstance(tree, CartesianTree) or tree.gravity != 0 or
                type(dimension) is not int or dimension < 2 or
                (root_mass is not None and (not np.isfinite(root_mass) or root_mass <= 0)) or
                not np.isfinite(power) or power <= 0):
            raise ValueError("Check tree, field, dimension, root mass and power")
        if dimension > 4:
            raise ValueError("Dense exterior backend supports k=2,3,4. See the high-dimensional routes.")
        self.n, self.k = tree.n, dimension
        self._top = _build(tree, root_mass, dimension)
        self._sampler = _Stream(self._top, np.ones(1), power)
        self.height = self._top.height
        self.log_mean_det = self._top.scale+log(self._top.mean[0])
        self._order = np.argsort(self._top.edges)

    def draw(self, count=1, rng=None, *, limit=10000000):
        """Return unit vectors (count,n,k) in child order and work counters."""
        if type(count) is not int or count < 1 or (limit is not None and
                                                   (type(limit) is not int or limit < 1)):
            raise ValueError("Check sample count and proposal budget")
        u, stats = self._run(self._sampler, count, rng, limit)
        return u[:, self._order], stats

    @staticmethod
    def _run(stream, count, rng, limit):
        stats = dict(limit=limit, rods=0, joins=0, height=stream.node.height, store={},
                     counts={}, constant={}, goal=count)
        data, _ = stream.take(count, np.random.default_rng(rng), stats)
        stats.pop("store")
        factors, counts = stats.pop("constant"), stats.pop("counts")
        if count >= 3:
            # Negative binomial at each join. Every child emits at least
            # count rows, so the first count successes have been observed.
            if any(h != count for t, h in counts.values()) or len(counts) != len(stream.node.edges)-1:
                raise ArithmeticError("Incomplete sampling record")
            stats["log_estimate"] = float(
                stream.alpha*sum(factors.values()) +
                sum(log((count-1)/(t-1)) for t, _ in counts.values()))
            stats["log_second_moment_bound"] = (len(stream.node.edges)-1)*log(1+1/(count-2))
        return data, stats

    def independent(self, count=1, rng=None, *, initial_budget=None):
        """Sample with fresh, budgeted restarts and polynomial expected work.

        Try the cheap envelope first. After a timeout, re-estimate the
        power integrals of partial states bottom up. The join bound includes
        interrupted budgets. Never use stopped counts as volume estimates.
        """
        if type(count) is not int or count < 1:
            raise ValueError("Use a positive integer sample count")
        cap = 256*self.n*max(count, 16) if initial_budget is None else initial_budget
        if type(cap) is not int or cap < 1:
            raise ValueError("Use a positive integer budget")
        rng = np.random.default_rng(rng)
        alpha = self._sampler.alpha
        # For each median, a single estimate misses a factor 2 with
        # probability at most 4*(exp(1/40)-1). A union bound covers
        # both children at every join. Fixed power is assumed.
        reps = 2*int(np.ceil(np.log2(128*self.n*(self.k+1)**2)))+1
        used, restarts = 0, 0
        while True:
            remaining = cap
            balance = {}

            def visit(t):
                nonlocal remaining
                if isinstance(t, _Rod):
                    balance[t] = t.mean
                    return
                visit(t.a)
                visit(t.b)
                if t is self._top:
                    return
                live = np.flatnonzero(t.mean)
                if len(live) <= 1:
                    balance[t] = t.mean
                    return
                logs = np.full(t.s, -np.inf)
                size = 2+40*(len(t.edges)-1)
                for i in live:
                    trial = _Stream(t, np.eye(t.s)[i], alpha, balance)
                    values = []
                    for _ in range(reps):
                        _, info = self._run(trial, size, rng, remaining)
                        remaining -= info["joins"]
                        values.append(info["log_estimate"])
                    logs[i] = np.median(values)/alpha
                balance[t] = np.exp(logs-max(logs))
                if np.any(balance[t][live] == 0):
                    raise ArithmeticError("Underflow in partial volume estimates")

            try:
                stream = self._sampler
                if restarts:
                    visit(self._top)
                    stream = _Stream(self._top, np.ones(1), alpha, balance)
                u, info = self._run(stream, count, rng, remaining)
                return u[:, self._order], dict(restarts=restarts, height=self.height,
                                               join_bound=used+cap-remaining+info["joins"])
            except _Budget:
                used += cap
                cap *= 2
                restarts += 1

    def logdet(self, directions):
        """Evaluate log det C for a single configuration independently of a solve."""
        u = np.asarray(directions, float)
        if u.shape != (self.n, self.k) or not np.allclose(
                (u*u).sum(1), 1., rtol=0, atol=1e-11):
            raise ValueError("Expected one unit row per rod")
        def visit(t):
            if isinstance(t, _Rod):
                return t.value(u[t.edges]), t.scale
            x, a = visit(t.a)
            y, b = visit(t.b)
            z = t.value(x, y)
            c = float(np.max(np.abs(z)))
            if not c > 0:
                raise ArithmeticError("Degenerate exterior product")
            return z/c, a+b+log(c)
        z, scale = visit(self._top)
        if z[0, 0] <= 0:
            raise ArithmeticError("Could not resolve positive determinant")
        return scale+log(z[0, 0])

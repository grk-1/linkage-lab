"""Linear-size observations for arbitrary planted trees.

The two input formats are deliberately different. Moments work on every
shape. Two shifted real responses avoid high moments on reduced shapes.
"""
from fractions import Fraction
from math import isfinite

from .spectra import _children


def _tree(parents):
    ch, order = _children(parents)
    if len(ch[0]) != 1:
        raise ValueError("A planted tree has one moving neighbour of the pivot")
    return ch, order[1:]


def _dfs(ch):
    stack = [ch[0][0]]
    leaves = []
    splits = []
    while stack:
        v = stack.pop()
        if v < 0:
            splits.append(-v)
        elif ch[v]:
            for i, w in enumerate(reversed(ch[v])):
                if i:
                    stack.append(-v)
                stack.append(w)
        else:
            leaves.append(v)
    return leaves, splits


def _rebuild(tips, joins, unit=False):
    """Depth-first leaf heights and depths of consecutive common ancestors.

    Return parent list, depths and leaf labels. Subdivide in unit mode.
    """
    if not tips or len(joins) != len(tips)-1:
        raise ValueError("One depth per leaf and one gap per consecutive pair")
    parent, depth, path, leaves = [0], [0], [1], []

    def add(p, h):
        parent.append(p)
        depth.append(h)
        path.append(len(parent))

    for i, h in enumerate(tips):
        if i:
            t = joins[i-1]
            if t < 0 or t >= tips[i-1]:
                raise ValueError("Invalid branch depth")
            last = None
            while depth[path[-1]-1] > t:
                last = path.pop()
            if depth[path[-1]-1] < t:
                add(path[-1], t)
                parent[last-1] = path[-1]
        if h <= depth[path[-1]-1]:
            if h == 0 and len(tips) == 1:
                return [0], [0], [1]
            raise ValueError("Branches must precede their leaves")
        if unit:
            while h > depth[path[-1]-1]+1:
                add(path[-1], depth[path[-1]-1]+1)
        add(path[-1], h)
        leaves.append(len(parent))
    return parent, depth, leaves


def distance_tree(depths, distances):
    """Recover every vertex from root-to-leaf and successive leaf distances.

    Input leaves must follow a depth-first order. Depth zero is the first
    moving vertex. The returned leaf labels retain the given order.
    """
    if (not depths or len(distances)+1 != len(depths) or
            any(type(t) is not int or t < 0 for t in [*depths, *distances])):
        raise ValueError("Expected nonnegative integral distances")
    joins = [a+b-d for a, b, d in zip(depths, depths[1:], distances)]
    if any(h % 2 for h in joins):
        raise ValueError("Nonintegral branch depth")
    parents, _, leaves = _rebuild(depths, [h//2 for h in joins], True)
    return dict(parents=parents, leaves=leaves)


def _schedule(parents):
    ch, order = _tree(parents)
    n = len(order)
    via, span, demand, work = [[0]*(n+1) for _ in range(4)]
    for v in reversed(order):
        if ch[v]:
            # Ties follow child labels. A different tie break is also valid.
            via[v] = min(ch[v], key=span.__getitem__)
            span[v] = 1+span[via[v]]
    for v in order:
        p = parents[v-1]
        demand[v] = 1 if not p else 2+(demand[p] if via[p] == v else 0)
        work[v] = max(demand[v], work[p]-2)
    return ch, order, via, demand, work


def moment_plan(parents):
    """Leaf labels and orders of a minimal list of diagonal moments.

    Positive orders only. Each row starts at 1. Once the shape is known no
    cross-channel observation, eigenvalue or simplicity condition is used.
    """
    ch, order, via, demand, _ = _schedule(parents)
    leaves, branches = _dfs(ch)
    depth = [0]*(len(order)+1)
    for v in order[1:]:
        depth[v] = 1+depth[parents[v-1]]
    counts = [demand[i] for i in leaves]
    return dict(leaves=leaves, orders=counts, observations=sum(counts),
                depths=[depth[i] for i in leaves],
                distances=[depth[a]+depth[b]-2*depth[c]
                           for a, b, c in zip(leaves, leaves[1:], branches)],
                continuation=via[1:])


def _number(t, exact):
    if exact:
        return Fraction(t)
    t = float(t)
    if not isfinite(t):
        raise ValueError("Nonfinite number")
    return t


def _positive(t, name):
    if not t > 0 or isinstance(t, float) and not isfinite(t):
        raise ValueError(f"Expected positive finite {name}")
    return t


def _params(parents, masses, squared_lengths, theta, exact):
    n = len(parents)

    def read(data):
        if data is None:
            data = [1]*n
        if len(data) != n:
            raise ValueError("Expected one value per moving vertex")
        return [0]+[_positive(_number(x, exact), "parameter") for x in data]

    t = _positive(_number(theta, exact), "theta")
    m, r = read(masses), read(squared_lengths)
    return m, [0]+[x/t for x in r[1:]]


def _mul(x, y, order):
    return [sum(x[j]*y[k-j] for j in range(max(0, k+1-len(y)), min(k+1, len(x))))
            for k in range(order+1)]


def _inv(t):
    # Power series with constant term one.
    x = [1]
    for k in range(1, len(t)):
        x.append(-sum(t[i]*x[k-i] for i in range(1, k+1)))
    return x


def _format(x, exact):
    return list(map(str if exact else float, x))


def leaf_moments(parents, masses=None, squared_lengths=None, theta=1, *, exact=True):
    """Generate the minimal diagonal data by two passes of formal series.

    Each directed message omits the recipient. Costs O(n r^2) arithmetic,
    where r is the largest requested order. Return decimal-free strings
    by default, including for nonsquare rational mass ratios.
    """
    ch, order = _tree(parents)
    m, r = _params(parents, masses, squared_lengths, theta, exact)
    plan = moment_plan(parents)
    _, _, via, demand, work = _schedule(parents)
    a, b, down, up = [[0]*(len(order)+1) for _ in range(4)]
    for v in reversed(order):
        p = parents[v-1]
        a[v] = (1/r[v]+sum(1/r[w] for w in ch[v]))/m[v]
        b[v] = 1/(r[v]**2*m[p]*m[v]) if p else 0
        # Only propagate enough orders to reach a requested leaf moment.
        # Noncontinuing child paths end with a second moment.
        down[v] = _inv([1, -a[v]]+[-sum(b[w]*down[w][j] for w in ch[v])
                                     for j in range(work[p]-3)])
    for v in order:
        for w in ch[v]:
            if w != via[v]:
                up[w] = [1]
                continue
            q = demand[v]
            up[w] = _inv([1, -a[v]]+[
                -sum(b[u]*down[u][j] for u in ch[v] if u != w)
                -(b[v]*up[v][j] if b[v] else 0) for j in range(q-1)])
    rows = []
    for v, q in zip(plan["leaves"], plan["orders"]):
        row = _inv([1, -a[v]]+[-b[v]*up[v][i] for i in range(q-1)])
        rows.append(_format(row[1:], exact))
    return rows


def recover_diagonal(parents, rows, theta=1, *, exact=True, physical=True):
    """Invert moment_plan. Row i starts with (A)_{ii}, never the identity.

    With physical=False return any real tree operator with negative links.
    Otherwise require positive definiteness and recover the mechanical
    realization with the first mass normalized to one.
    """
    ch, order, via, demand, work = _schedule(parents)
    leaves, _ = _dfs(ch)
    if len(rows) != len(leaves) or any(len(row) != demand[v] for row, v in zip(rows, leaves)):
        raise ValueError("Expected the row lengths returned by moment_plan")
    g = {v: [1]+[_number(t, exact) for t in row] for row, v in zip(rows, leaves)}
    a, b, messages = [[0]*(len(order)+1) for _ in range(3)]
    for v in reversed(order):
        x = g.pop(v)
        a[v] = _number(x[1], exact)
        t = [1, -a[v]]+[-sum(b[w]*messages[w][j] for w in ch[v])
                         for j in range(work[v]-1)]
        p = parents[v-1]
        if not p:
            continue
        b[v] = _positive(x[2]-a[v]**2+t[2], "squared link")
        messages[v] = _inv(t[:max(1, work[p]-1)])
        if via[p] == v:
            d = demand[v]
            h = _mul(t, _mul(t, x, d), d)
            g[p] = [1]+[(h[i]-t[i])/b[v] for i in range(3, d+1)]
    out = dict(parents=list(parents), diagonal=_format(a[1:], exact),
               squared_entries=_format(b[1:], exact))
    if physical:
        scale = _positive(_number(theta, exact), "theta")
        piv, mass, l2 = [[0]*(len(order)+1) for _ in range(3)]
        for v in reversed(order):
            piv[v] = _positive(a[v]-sum(b[w]/piv[w] for w in ch[v]), "Schur pivot")
        for v in order:
            p = parents[v-1]
            mass[v] = _positive(mass[p]*b[v]/piv[v]**2 if p else _number(1, exact), "mass")
            l2[v] = _positive(scale/(mass[v]*piv[v]), "squared length")
        out.update(masses=_format(mass[1:], exact), squared_lengths=_format(l2[1:], exact),
                   theta=str(scale) if exact else scale)
    return out


def channels(parents, shift, masses=None, squared_lengths=None, theta=1, *, exact=True):
    """Compute compressed static and shifted observations by tree solves.

    Root a, t_i(s) = R_ia(s)/R_aa(s). At zero report R_aa, t_i^2 for
    leaves, and R_ij/(t_i t_j)-R_aa for leaf diagonals and successive
    pairs. At shift > 0 keep only the latter successive pairs. The
    input must have at least two masses and no hidden unary vertices.
    """
    ch, order = _tree(parents)
    s = _positive(_number(shift, exact), "shift")
    if len(order) < 2 or any(len(ch[i]) == 1 for i in order[1:]):
        raise ValueError("Need a reduced tree with at least two masses")
    m, r = _params(parents, masses, squared_lengths, theta, exact)
    leaves, joins = _dfs(ch)
    n = len(parents)
    h, depth, changed, y = [[0]*(n+1) for _ in range(4)]
    for v in reversed(order):
        load = s*m[v]+sum(h[w] for w in ch[v])
        h[v] = load/(1+r[v]*load)
    a = order[0]
    y[a] = _number(1, exact)
    for v in order[1:]:
        p = parents[v-1]
        y[v] = y[p]/(1+r[v]*(s*m[v]+sum(h[w] for w in ch[v])))
        depth[v] = depth[p]+r[v]*m[a]
        changed[v] = changed[p]+r[v]*m[a]/(y[v]*y[p])
        _positive(changed[v], "shifted depth")
    scalar = str if exact else float
    return dict(root=scalar(m[a]*r[a]), shift=scalar(s),
                ratios=_format([m[v]/m[a] for v in leaves], exact),
                tips=_format([depth[v] for v in leaves], exact),
                joins=_format([depth[v] for v in joins], exact),
                shifted=_format([changed[v] for v in joins], exact))


def compress_response(static, shifted, shift):
    """Compress two dense positive mass-normalized responses (floating point).

    Supply the first moving mass followed by leaves in depth-first order.
    Only the first row, the static diagonal and adjacent pairs are used.
    """
    import numpy as np
    a = np.asarray(static, dtype=float)
    b = np.asarray(shifted, dtype=float)
    if (a.ndim != 2 or a.shape != b.shape or a.shape[0] != a.shape[1]
            or len(a) < 2 or not np.isfinite([a, b]).all()
            or np.any(a <= 0) or np.any(b <= 0)):
        raise ValueError("Expected two positive finite square matrices")

    def read(c):
        t = c[0, 1:]/c[0, 0]
        pair = c.diagonal(1)[1:]/(t[1:]*t[:-1])-c[0, 0]
        return t, pair

    t, j = read(a)
    return dict(root=float(a[0, 0]), shift=_positive(float(shift), "shift"),
                ratios=(t*t).tolist(), tips=(a.diagonal()[1:]/(t*t)-a[0, 0]).tolist(),
                joins=j.tolist(), shifted=read(b)[1].tolist())


def _frontier(ch, order, a, tips, joins, shifted, zero):
    if len(order) < 2 or any(len(ch[v]) == 1 for v in order[1:]):
        raise ValueError("Hidden unary vertices require moment data")
    leaves, split = _dfs(ch)
    if len(tips) != len(leaves) or len(split) != len(joins) or len(joins) != len(shifted):
        raise ValueError("Inconsistent numbers of leaves and gaps")
    depth, change = {a: zero}, {a: zero}
    depth.update(zip(leaves, tips))
    for v, t, u in zip(split, joins, shifted):
        if v in change:
            if isinstance(t, _Interval):
                t, u = depth[v].intersect(t), change[v].intersect(u)
            elif depth[v] != t or change[v] != u:
                raise ValueError("Inconsistent repeated branch. For noisy data use enclose_shift.")
        depth[v], change[v] = t, u
    return leaves, depth, change


def _check_increment(x):
    if isinstance(x, _Interval):
        x.check()
    else:
        _positive(x, "edge increment")


def _invert(parents, root, shift, ratios, tips, joins, shifted, theta, one):
    ch, order = _tree(parents)
    a = order[0]
    leaves, d, e = _frontier(ch, order, a, tips, joins, shifted, one*0)
    if len(ratios) != len(leaves):
        raise ValueError("Expected one ratio per leaf")
    mass = dict(zip(leaves, ratios))
    mass[a] = one
    y, r = {a: one}, {a: root}
    for v in order[1:]:
        p = parents[v-1]
        r[v] = d[v]-d[p]
        _check_increment(r[v])
        if ch[v]:
            de = e[v]-e[p]
            _check_increment(de)
            y[v] = r[v]/de/y[p]
        else:
            y[v] = y[p]/(one+shift*r[v]*mass[v])
    for v in order[1:]:
        if ch[v]:
            flow = (y[parents[v-1]]-y[v])/r[v]
            for w in ch[v]:
                flow = flow-(y[v]-y[w])/r[w]
            mass[v] = flow/(shift*y[v])
    idx = range(1, len(parents)+1)
    return leaves, [mass[i] for i in idx], [theta*r[i] for i in idx]


def _ordered_shape(tips, joins):
    parents, _, leaves = _rebuild(tips, joins)
    # Preserve the observation order after inserting late ancestors.
    ch, order = _tree(parents)
    rank = {v: i for i, v in enumerate(leaves)}
    for v in reversed(order):
        if ch[v]:
            ch[v].sort(key=rank.__getitem__)
            rank[v] = rank[ch[v][0]]
    visit = [order[0]]
    for v in visit:
        visit.extend(ch[v])
    labels = {v: i for i, v in enumerate(visit, 1)}
    parents = [labels.get(parents[v-1], 0) for v in visit]
    return parents


def recover_shift(root, shift, ratios, tips, joins, shifted, *, theta=1, parents=None, exact=True):
    """Invert channels. With no topology, assume depth-first sensor order.

    Valid for reduced trees. Enforces positivity and equality of repeated
    branch depths. For uncertain readings use enclose_shift on a fixed shape.
    """
    def read(t):
        return _number(t, exact)

    root, shift, theta = [_positive(read(x), "scalar") for x in (root, shift, theta)]
    ratios, tips, joins, shifted = [list(map(read, z)) for z in (ratios, tips, joins, shifted)]
    if parents is None:
        parents = _ordered_shape(tips, joins)
    leaves, m, l = _invert(parents, root, shift, ratios, tips, joins, shifted, theta, read(1))
    for t in m+l:
        _positive(t, "mechanical parameter")
    return dict(parents=list(parents), leaves=leaves, masses=_format(m, exact),
                squared_lengths=_format(l, exact), theta=str(theta) if exact else theta)


class _Interval:
    """Outward binary64 endpoints. Stop on overflow or unresolved division."""
    __slots__ = "lo", "hi"

    def __init__(self, lo, hi=None):
        self.lo = float(lo)
        self.hi = self.lo if hi is None else float(hi)
        if not self.lo <= self.hi or not (isfinite(self.lo) and isfinite(self.hi)):
            raise ValueError("Empty or nonfinite interval")

    def check(self):
        if self.lo <= 0:
            raise ValueError("Intervals do not resolve a positive edge increment")

    def intersect(self, t):
        return _Interval(max(self.lo, t.lo), min(self.hi, t.hi))

    @staticmethod
    def _out(a, b):
        from math import nextafter, inf
        return _Interval(nextafter(a, -inf), nextafter(b, inf))

    def __add__(self, t):
        return self._out(self.lo+t.lo, self.hi+t.hi)

    def __sub__(self, t):
        return self._out(self.lo-t.hi, self.hi-t.lo)

    def __mul__(self, t):
        if isinstance(t, int) and t == 0:
            return _Interval(0)
        z = (self.lo*t.lo, self.lo*t.hi, self.hi*t.lo, self.hi*t.hi)
        return self._out(min(z), max(z))

    def __truediv__(self, t):
        t.check()
        return self*self._out(1/t.hi, 1/t.lo)


def enclose_shift(parents, root, shift, ratios, tips, joins, shifted, *,
                  theta=1, atol=0., rtol=0.):
    """Enclose all solutions under absolute plus relative channel errors.

    Measurements and tolerances mean the binary64 inputs. Shift and theta
    are taken as known. This is a conditional enclosure, not a feasibility
    test. Negative lower mass bounds are retained to show lost resolution.
    """
    if not (float(atol) >= 0 and float(rtol) >= 0):
        raise ValueError("Nonnegative radii required")

    def box(x):
        z = _Interval(x)
        radius = _Interval(atol)+_Interval(rtol)*_Interval(abs(z.lo))
        return _Interval((z-radius).lo, (z+radius).hi)

    root = box(root)
    ratios, tips, joins, shifted = [list(map(box, z)) for z in (ratios, tips, joins, shifted)]
    for x in [root, *ratios]:
        x.check()
    s, t = _Interval(shift), _Interval(theta)
    s.check()
    t.check()
    leaves, m, l = _invert(parents, root, s, ratios, tips, joins, shifted, t, _Interval(1))
    if any(x.hi <= 0 for x in m):
        raise ValueError("No positive solution in these intervals")
    return dict(leaves=leaves, masses=[[x.lo, x.hi] for x in m],
                squared_lengths=[[x.lo, x.hi] for x in l],
                positive_lower_bounds=all(x.lo > 0 for x in m+l))


def infer_reduced(static, shifted, shift, *, theta=1, atol=0., shifted_atol=None):
    """Infer an unordered reduced tree from two full observed blocks.

    Row zero is the first moving mass. Other rows can be any order of
    all terminal masses. Tolerances are absolute in normalized channels,
    including any floating-point conversion errors. A topology guarantee
    requires all nonpivot edge resistances in first-mass units > 4*atol.
    """
    import numpy as np

    pack = compress_response(static, shifted, shift)
    a, b = (np.asarray(z, dtype=float) for z in (static, shifted))
    err = float(atol)
    e2 = err if shifted_atol is None else float(shifted_atol)
    if not (0 <= err < float("inf") and 0 <= e2 < float("inf")):
        raise ValueError("Use finite nonnegative absolute tolerances")

    def matrix(z):
        scale = z[0, 0]/z[0, 1:]
        q = z[1:, 1:]*scale[:, None]*scale[None, :]-z[0, 0]
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite transformed depth")
        return q*.5+q.T*.5

    depth, moved = matrix(a), matrix(b)
    n = len(depth)
    # Dense maximum spanning tree by Prim's algorithm.
    best = np.full(n, -np.inf)
    sources = np.full(n, -1)
    best[0] = np.inf
    done = np.zeros(n, dtype=bool)
    edges = []
    for _ in range(n):
        v = int(best.argmax())
        if sources[v] >= 0:
            edges.append((best[v], int(sources[v]), v))
        done[v] = True
        better = (~done) & (depth[v] > best)
        best[better], sources[better] = depth[v, better], v
        best[v] = -np.inf
    # Kruskal merges give binary refinements. Contract unresolved parent
    # gaps and attach the top cluster at the moving root of depth zero.
    children, heights = [[] for _ in range(n)], [np.inf]*n
    forest = list(range(n))
    ranges = {i: [i] for i in range(n)}
    stats = {}

    def find(v):
        while v != forest[v]:
            forest[v] = forest[forest[v]]
            v = forest[v]
        return v

    for h, v, w in sorted(edges, reverse=True):
        l, r = find(v), find(w)
        z = len(children)
        children.append([l, r])
        heights.append(float(h))
        forest[l] = forest[r] = z
        forest.append(z)
        left, right = ranges.pop(l), ranges.pop(r)
        ix = np.ix_(left, right)
        # Each unordered pair contributes once to its lowest common ancestor.
        stats[z] = [float(depth[ix].sum()), float(moved[ix].sum()), len(left)*len(right),
                    float(depth[ix].min()), float(depth[ix].max()),
                    float(moved[ix].min()), float(moved[ix].max())]
        ranges[z] = left+right

    top = find(0)
    root = len(children)
    parents = [0]
    groups = {}
    labels = {}
    stack = [(root, top, 1)]
    while stack:
        prev, v, p = stack.pop()
        ph = 0 if prev == root else heights[prev]
        if v < n:
            parents.append(p)
            labels[len(parents)] = v
            continue
        if heights[v]-ph > 2*err:
            parents.append(p)
            p = len(parents)
        groups.setdefault(p, []).append(stats[v])
        for w in reversed(children[v]):
            stack.append((v, w, p))
    means = {1: (0., 0.)}
    for v, entries in groups.items():
        mat = np.asarray(entries)
        if v != 1:
            means[v] = tuple(mat[:, :2].sum(axis=0)/mat[:, 2].sum())
        t, u = means[v]
        if (max(t-mat[:, 3].min(), mat[:, 4].max()-t) > 2*err
                or max(u-mat[:, 5].min(), mat[:, 6].max()-u) > 2*e2):
            raise ValueError("Inconsistent pair depths for the given tolerances")
    leaves, gaps = _dfs(_tree(parents)[0])
    ids = [labels[v] for v in leaves]
    d = dict(root=pack["root"], shift=float(shift),
             ratios=[pack["ratios"][j] for j in ids], tips=[pack["tips"][j] for j in ids],
             joins=[float(means[v][0]) for v in gaps], shifted=[float(means[v][1]) for v in gaps])
    result = recover_shift(**d, parents=parents, theta=theta, exact=False)
    result["sensors"] = [1]+[v for v in sorted(labels, key=labels.get)]
    result["channels"] = d
    return result

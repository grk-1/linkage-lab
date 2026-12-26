"""Recover hidden chains and their orders from positive rational shifts."""
from fractions import Fraction as F

from .tomography import _dfs, _ordered_shape, _params, _positive, _tree


def _shifts(values):
    s = list(map(F, values))
    if not s or s[0] != 0 or len(set(s)) != len(s) or min(s) < 0:
        raise ValueError("Use distinct rational shifts starting at zero")
    return s


def sweep(parents, shifts, masses=None, squared_lengths=None, theta=1, *, leaves=None):
    """Sample root, squared root ratios, tip and adjacent depths at all shifts.

    Returns JSON-ready rational strings. Supply a compatible depth-first
    terminal order or use the order induced by the parent list.
    """
    ch, order = _tree(parents)
    a, n = order[0], len(order)
    m, r = _params(parents, masses, squared_lengths, theta, True)
    ids, joins = _dfs(ch)
    if leaves is not None:
        if sorted(leaves) != sorted(ids):
            raise ValueError("Expected all terminals exactly once")
        rank = {v: j for j, v in enumerate(leaves)}
        for v in reversed(order):
            if ch[v]:
                ch[v].sort(key=rank.__getitem__)
                rank[v] = rank[ch[v][0]]
        ids, joins = _dfs(ch)
        if ids != list(leaves):
            raise ValueError("Leaves must be in a depth-first order")
    output = dict(shifts=[], root=[], ratios=[], tips=[], joins=[])
    for t in _shifts(shifts):
        q, d, y = [[F(0)]*(n+1) for _ in range(3)]
        for v in reversed(order):
            q[v] = t*m[v]+sum(q[w]/(1+r[w]*q[w]) for w in ch[v])
        y[a] = F(1)
        for v in order[1:]:
            p = parents[v-1]
            y[v] = y[p]/(1+r[v]*q[v])
            d[v] = d[p]+m[a]*r[v]/(y[p]*y[v])
        output["shifts"].append(str(t))
        output["root"].append(str(m[a]/(1/r[a]+q[a])))
        output["ratios"].append([str(m[v]*y[v]**2/m[a]) for v in ids])
        output["tips"].append([str(d[v]) for v in ids])
        output["joins"].append([str(d[v]) for v in joins])
    return output


def _linear(a):
    """Solve a square augmented system. Singular interpolation is skipped."""
    n = len(a)
    for i in range(n):
        j = next((j for j in range(i, n) if a[j][i]), None)
        if j is None:
            return None
        a[i], a[j] = a[j], a[i]
        pivot = a[i][i]
        a[i] = [x/pivot for x in a[i]]
        for j in range(n):
            if j != i and a[j][i]:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
    return [row[-1] for row in a]


def _at(p, x):
    z = F(0)
    for t in reversed(p):
        z = z*x+t
    return z


def _strip(num, den):
    """Z = 1/(s*m + 1/(r + Z_prev)). Peel at infinity."""
    chain = []
    while len(num):
        m = _positive(den[-1]/num[-1], "recovered mass")
        h = [den[0]]+[x-m*y for x, y in zip(den[1:-1], num[:-1])]
        r = num[-1]/_positive(h[-1], "continued-fraction coefficient")
        chain.append((m, _positive(r, "recovered resistance")))
        num, den = [x-r*y for x, y in zip(num[:-1], h[:-1])], h
    return chain


def _chain(s, z, maximum):
    for d in range(1, maximum+1):
        # Monic denominator of degree d, numerator of degree d-1.
        system = []
        for x, y in zip(s[:2*d], z):
            p = [x**j for j in range(d)]
            system.append(p+[-y*v for v in p]+[y*x**d])
        ans = _linear(system)
        if ans is None:
            continue
        num, den = ans[:d], ans[d:]+[F(1)]
        if any(_at(den, x) == 0 or _at(num, x) != y*_at(den, x) for x, y in zip(s, z)):
            continue
        return _strip(num, den)
    raise ValueError("Insufficient shifts or inconsistent data on a hidden path")


def recover_sweep(shifts, root, ratios, tips, joins, theta=1, *, max_edges=None):
    """Identify a tree of unknown size, including hidden subdivisions.

    With t shifts the unconditional stopping test detects up to floor((t-1)/2)
    edges per reduced path. A known upper bound max_edges=D allows 2D shifts.
    The returned labelling reproduces the supplied leaf order.
    """
    s = _shifts(shifts)
    t = len(s)
    theta = _positive(F(theta), "theta")
    root = [_positive(F(x), "root response") for x in root]
    if any(len(y) != t for y in (root, ratios, tips, joins)) or not tips[0]:
        raise ValueError("One observation per shift required")
    tips, joins, ratios = [[[F(x) for x in row] for row in data] for data in (tips, joins, ratios)]
    l = len(tips[0])
    if (any(len(row) != l for row in tips+ratios)
            or any(len(row) != l-1 for row in joins)):
        raise ValueError("Inconsistent leaf counts")
    if max_edges is not None and (type(max_edges) is not int or max_edges < 1 or t < 2*max_edges):
        raise ValueError("Require at least twice the stated upper bound in shifts")
    bound = (t-1)//2 if max_edges is None else max_edges
    tree = _ordered_shape(tips[0], joins[0])
    ch, order = _tree(tree)
    leaves, branches = _dfs(ch)
    h = {1: [F(0)]*t}
    square = {1: [F(1)]*t}
    for v, d, b in zip(leaves, zip(*tips), zip(*ratios)):
        h[v] = list(d)
        square[v] = [_positive(x, "ratio")/b[0] for x in b]
    for v, d in zip(branches, zip(*joins)):
        if v in h and h[v] != list(d):
            raise ValueError("Inconsistent repeated pair depth")
        h[v] = list(d)
    load = {v: [F(0)]*t for v in order}
    parts = {}
    for v in reversed(order[1:]):
        p = tree[v-1]
        z = []
        for a, b, y, q in zip(h[v], h[p], square[v], load[v]):
            local = _positive((a-b)*y, "clamped response")
            z.append(1/_positive(1/local-q, "input stiffness"))
        parts[v] = _chain(s, z, bound)
        yp = []
        for j, x in enumerate(s):
            q, y = load[v][j], square[v][j]
            for m, r in parts[v]:
                q += m*x
                y *= (1+r*q)**2
                q /= 1+r*q
            load[p][j] += q
            yp.append(y)
        if p in square and square[p] != yp:
            raise ValueError("Inconsistent branch voltage")
        square[p] = yp

    parents, m, lengths = [0], [F(1)], [theta*root[0]]
    label = {1: 1}
    for v in order[1:]:
        p = label[tree[v-1]]
        for mass, resistance in reversed(parts[v]):
            parents.append(p)
            m.append(mass)
            lengths.append(theta*resistance)
            p = len(parents)
        label[v] = p
    ids = [label[v] for v in leaves]
    check = sweep(parents, s, m, lengths, theta, leaves=ids)
    for key, expected in [("root", root), ("ratios", ratios), ("tips", tips), ("joins", joins)]:
        found = check[key]
        data = list(map(F, found)) if key == "root" else [list(map(F, row)) for row in found]
        if data != expected:
            raise ValueError("Reconstructed model does not reproduce all readings")
    return dict(parents=parents, masses=list(map(str, m)), squared_lengths=list(map(str, lengths)),
                theta=str(theta), sensors=[1]+ids if len(parents) > 1 else [1],
                leaves=ids, path_sizes=[len(parts[v]) for v in order[1:]],
                assumed_max_edges=max_edges)

"""Local rational invariants of a marked tree and fast all-shift comparison.

All polynomials are nonnegative integer coefficient lists, low order first.
A model need not have a marked first vertex. The pivot may have many arms.
"""
from math import lcm
from .response import _prepare

_ONE = (1,)


def _mul(p, q):
    if len(q) > len(p):
        p, q = q, p
    if q == _ONE:
        return p
    if len(q) == 1:
        return tuple(q[0]*z for z in p)
    size = len(p)+len(q)-1
    if len(q) >= 18:
        # A coefficient cannot exceed p(1)q(1). Pack without carries.
        w = ((sum(p)*sum(q)).bit_length()+7)//8

        def pack(a):
            return int.from_bytes(b"".join(x.to_bytes(w, "little") for x in a), "little")
        data = (pack(p)*pack(q)).to_bytes(size*w, "little")
        return tuple(int.from_bytes(data[i:i+w], "little") for i in range(0, size*w, w))
    out = [0]*size
    for i, x in enumerate(q):
        for j, y in enumerate(p):
            out[i+j] += x*y
    return tuple(out)


def _times(*factors):
    prod = _ONE
    for f in factors:
        prod = _mul(prod, f)
    return prod


def _det(nodes, diag, weights):
    """Principal forest determinant with original diagonals."""
    seen = set()
    result = _ONE
    for root in nodes:
        if root in seen:
            continue
        order = [root]
        seen.add(root)
        kids = {}
        for v in order:
            kids[v] = []
            for w in weights[v]:
                if w in nodes and w not in seen:
                    seen.add(w)
                    order.append(w)
                    kids[v].append(w)
        parts = {}
        for v in reversed(order):
            full, omit = diag[v], _ONE
            for w in kids[v]:
                sw, tw = parts.pop(w)
                use = _times(omit, tw, (weights[v][w],))
                skip = list(_mul(full, sw))
                for j, x in enumerate(use):
                    skip[j] -= x
                full, omit = tuple(skip), _mul(omit, sw)
            parts[v] = full, omit
        result = _mul(result, parts[root][0])
    return result


def _components(sensors, weights):
    """Steiner tree with unmarked degree-two vertices suppressed.

    Root each active component at its first observed vertex. Disjoint
    child sensor sets have different least labels, fixing a unique order.
    """
    marked = {v: j for j, v in enumerate(sensors)}
    parent, ranks, branches = {}, {}, {}
    for root in sensors:
        if root in parent:
            continue
        parent[root] = None
        order = [root]
        for v in order:
            for w in weights[v]:
                if w != parent[v]:
                    parent[w] = v
                    order.append(w)
        for v in reversed(order):
            kids = [w for w in weights[v] if w in ranks and w != parent[v]]
            if kids or v in marked:
                kids.sort(key=ranks.__getitem__)
                ranks[v] = min(marked.get(v, len(sensors)), ranks[kids[0]] if kids else len(sensors))
                branches[v] = kids
        yield root, branches


def _indices(sensors, weights):
    kept, edges, index = [], {}, {}
    marks = {v: j for j, v in enumerate(sensors)}
    shape = []
    for root, children in _components(sensors, weights):
        todo = [(root, -1)]
        while todo:
            v, p = todo.pop()
            path = []
            while v not in marks and len(children[v]) == 1:
                path.append(v)
                v = children[v][0]
            i = len(kept)
            if p >= 0:
                edges[i] = [kept[p]]+path+[v]
            kept.append(v)
            index[v] = i
            shape.append((p, marks.get(v)))
            todo.extend((w, i) for w in reversed(children[v]))
    return kept, edges, index, tuple(shape)


def _local(model):
    _, sensors, c = _prepare(**model)
    diag, factors, weights = [], [], []
    for v, row in enumerate(c):
        # Clear denominators separately in each row of s I + M^{-1} K.
        d = lcm(*(x.denominator for x in row.values()))
        factors.append(d)
        diag.append((int(d*row[v]), d))
        weights.append({w: -int(d*x) for w, x in row.items() if v != w})
    for v, row in enumerate(weights):
        for w in row:
            if v < w:
                row[w] = weights[w][v] = row[w]*weights[w][v]

    kept, edges, index, shape = _indices(sensors, weights)
    hidden, blocks = {}, []
    pivots = []
    for i, v in enumerate(kept):
        hood = set()
        for u in weights[v]:
            if u in index:
                continue
            if u not in hidden:
                group = [u]
                hidden[u] = len(blocks)
                for x in group:
                    for y in weights[x]:
                        if y not in index and y not in hidden:
                            hidden[y] = len(blocks)
                            group.append(y)
                blocks.append(set(group))
            hood.update(blocks[hidden[u]])
        pivot = (_det(hood | {v}, diag, weights), _det(hood, diag, weights))
        pivots.append(pivot)
    tests = []
    for i, (p, j) in enumerate(shape):
        a, b = pivots[i]
        if j is not None:
            tests.append(("diagonal", i, a, _mul(b, (factors[kept[i]],))))
        if p == -1:
            continue
        path = edges[i]
        w = 1
        for u, v in zip(path, path[1:]):
            w *= weights[u][v]
        t = z = _ONE
        if len(path) > 2:
            comp = blocks[hidden[path[1]]]
            t = _det(comp.difference(path), diag, weights)
            z = _det(comp, diag, weights)
        pa, pb = pivots[p]
        tests.append(("edge", i, _times((w,), t, t, b, pb), _times(z, z, a, pa)))
    return shape, tests, max(map(len, blocks), default=0)


def certify(left, right):
    """Decide equality of every marked response for all times over Q.

    Return a compact replay record. A failing coefficient is a coefficient
    of a local cross product, not an order in a time series. Use compare()
    for the first differing moment. Invisible modes need not agree.
    """
    s1, t1, h1 = _local(left)
    s2, t2, h2 = _local(right)
    if len(left["sensors"]) != len(right["sensors"]):
        raise ValueError("Match the numbers of sensors")
    if s1 != s2:
        j = next((i for i, (a, b) in enumerate(zip(s1, s2)) if a != b), min(len(s1), len(s2)))
        return dict(equal=False, reason="shape", vertex=j,
                    records=[list(s[j]) if len(s) > j else None for s in (s1, s2)])
    degree = 0
    for (kind, i, a, b), (_, _, c, d) in zip(t1, t2):
        x, y = _mul(a, d), _mul(b, c)
        if x != y:
            j = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            return dict(equal=False, reason=kind, vertex=i, power=j,
                        coefficients_hex=[hex(poly[j]) if len(poly) > j else "0x0" for poly in (x, y)])
        degree = max(degree, len(x)-1)
    return dict(equal=True, retained=len(s1), sensors=len(left["sensors"]),
                identities=len(t1), largest_hidden_components=[h1, h2],
                maximum_cross_degree=degree)


def verify_certificate(left, right, result):
    """Replay the local determinant tests, rejecting modified fields."""
    import json
    expected = certify(left, right)
    return json.dumps(expected, sort_keys=True) == json.dumps(result, sort_keys=True)


def response_matrix(model, shift, loads):
    """Apply the marked resolvent at a nonnegative shift to one or many loads.

    Accept a float array (sensors,) or (sensors, rhs). Eliminate by positive
    subtree conductances, avoiding a dense matrix and pivot cancellation.
    """
    import numpy as np
    from .spectra import _children

    p = model["parents"]
    ch, order = _children(p)
    n = len(p)
    s = list(model["sensors"])
    if (not s or any(type(i) is not int or not 1 <= i <= n for i in s)
            or len(s) != len(set(s))):
        raise ValueError("Invalid sensors")
    from fractions import Fraction

    def numeric(seq):
        try:
            return np.asarray(seq, dtype=float)
        except ValueError:
            return np.array([float(Fraction(x)) for x in seq])

    m = numeric(model.get("masses", np.ones(n)))
    l = numeric(model.get("squared_lengths", np.ones(n)))
    theta = float(Fraction(model.get("theta", 1)))
    f = np.asarray(loads, dtype=float)
    if (f.ndim not in (1, 2) or len(f) != len(s) or m.shape != (n,) or l.shape != (n,)
            or not np.isfinite(f).all() or not np.isfinite(np.r_[m, l, theta, shift]).all()
            or min(m) <= 0 or min(l) <= 0 or theta <= 0 or shift < 0):
        raise ValueError("Check model parameters, shift and load dimensions")
    scalar = f.ndim == 1
    f = f.reshape(len(s), -1)
    b = np.zeros((n+1, f.shape[1]))
    scale = np.sqrt(m[np.array(s)-1])[:, None]
    b[s] = f*scale
    h = np.r_[0., m*shift]
    w = np.r_[0., theta/l]
    gain = np.zeros(n+1)
    for v in reversed(order[1:]):
        u = p[v-1]
        gain[v] = w[v]/(w[v]+h[v])
        h[u] += h[v]*gain[v]
        if u:
            b[u] += gain[v]*b[v]
        b[v] /= w[v]+h[v]
    for v in order[1:]:
        b[v] += gain[v]*b[p[v-1]]
    out = scale*b[s]
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite response")
    return out[:, 0] if scalar else out

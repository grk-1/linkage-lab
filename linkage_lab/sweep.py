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
        leaves = list(leaves)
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


def _lift(r, p):
    """Recover a small positive numerator and denominator, or fail."""
    a, b, c, d = p, r, 0, 1
    while 2*b*b >= p:
        q, h = divmod(a, b)
        a, b, c, d = b, h, d, c-q*d
    if b == 0 or d <= 0 or 2*d*d >= p:
        raise ValueError("No small positive lift")
    return F(b, d)


def _candidate(s, z, maximum, mass, p):
    """Fast candidate by the same pair reductions with bounded coefficients."""
    def inv(a):
        return pow(a, -1, p)

    def read(a):
        return a.numerator*inv(a.denominator) % p

    data = [(read(t), read(v)) for t, v in zip(s, z)]
    levels = []
    while data and any(v for t, v in data):
        if len(levels) >= maximum:
            # All reductions were defined in this residue ring. A
            # rational zero tail would reduce to zero under every such
            # specialization. A surviving value proves order > maximum.
            return None
        if mass is not None and not levels:
            x, a = None, read(mass)
            def value(t, u):
                return (inv(u)-a*t) % p
        else:
            if len(data) < 2:
                raise ValueError("Insufficient values")
            x, a = data.pop(0)
            def value(t, u):
                return u*(t-x)*inv(a-u) % p
        y, b = data.pop(0)
        g = value(y, b)
        levels.append((x, a, y, g))
        data = [(t, (value(t, u)-g)*inv(t-y) % p) for t, u in data]
    num, den = [], [1]
    for x, a, y, g in reversed(levels):
        h = [(g*q-y*t+v) % p for q, t, v in zip(den, num+[0], [0]+num)]
        if x is None:
            num, den = den, [(t+a*d) % p for t, d in zip(h+[0], [0]+den)]
        else:
            num = [a*t % p for t in h]
            den = [(t-x*d+v) % p for t, d, v in zip(h+[0], den+[0], [0]+den)]
    result = []
    while num:
        m = den[-1]*inv(num[-1]) % p
        h = [den[0]]+[(x-m*y) % p for x, y in zip(den[1:-1], num[:-1])]
        r = num[-1]*inv(h[-1]) % p
        result.append((_lift(m, p), _lift(r, p)))
        num, den = [(x-r*y) % p for x, y in zip(num[:-1], h[:-1])], h
    return result


def _chain(s, z, maximum, mass=None):
    if maximum >= 6 and z and min(z) > 0:
        for bits in (31, 61, 127, 521):
            try:
                path = _candidate(s, z, maximum, mass, 2**bits-1)
            except ValueError:
                continue
            if path is None:
                raise ValueError("Path exceeds order budget or data are inconsistent")
            if not path or (mass is not None and path[0][0] != mass):
                continue
            # The proof of uniqueness and the return value rely solely on
            # positivity, order and full rational replay, including extras.
            def replay(t):
                a, b = 0, 1
                for m, r in reversed(path):
                    v = a*r.denominator+b*r.numerator
                    w = b*r.denominator
                    a = v*m.denominator*t.denominator
                    b = w*m.denominator*t.denominator+v*m.numerator*t.numerator
                return F(a, b)
            if all(replay(t) == y for t, y in zip(s, z)):
                return path
    return _direct(s, z, maximum, mass)


def _direct(s, z, maximum, mass=None):
    """Pairwise reduction of a positive Stieltjes function, O(d*t) operations."""
    if not z or min(z) <= 0:
        raise ValueError("Use strictly positive compliances")
    data = list(zip(s, z))
    levels = []
    while data and any(y for x, y in data):
        if len(levels) >= maximum or min(z for _, z in data) <= 0:
            raise ValueError("Insufficient shifts or inconsistent positive data")
        if mass is not None and not levels:
            x, a = None, mass
            def value(t, u):
                return 1/u-a*t
        else:
            if len(data) < 2:
                raise ValueError("One more reading required")
            x, a = data.pop(0)
            def value(t, u):
                f = _positive((a-u)/(t-x), "negative divided difference")
                return u/f
        y, b = data.pop(0)
        g = _positive(value(y, b), "pivot")
        levels.append((x, a, y, g))
        data = [(t, (value(t, u)-g)/(t-y)) for t, u in data]

    # H=N/D -> G=g+(s-y)*H. Next lift inverts either a finite
    # divided difference or the known leading coefficient at infinity.
    num, den = [], [F(1)]
    for x, a, y, g in reversed(levels):
        h = [g*q for q in den]
        for j, t in enumerate(num):
            h[j] -= y*t
            h[j+1] += t
        if x is None:
            num, den = den, [t+a*d for t, d in zip(h+[0], [0]+den)]
        else:
            num = [a*t for t in h]
            den = [t-x*d+v for t, d, v in zip(h+[0], den+[0], [0]+den)]
        # Remove a common scalar. Unreduced lifted polynomials can
        # accumulate extraneous integer factors with large bit lengths.
        if den[-1] <= 0:
            raise ValueError("Invalid leading coefficient")
        num = [x/den[-1] for x in num]
        den = [x/den[-1] for x in den]
    if any(_at(den, t) <= 0 or _at(num, t) != v*_at(den, t) for t, v in zip(s, z)):
        raise ValueError("Compliance did not replay")
    return _strip(num, den)


def compliance(shifts, values, *, end_mass=None, max_edges=None):
    """Recover a positive clamped chain from its endpoint compliances.

    Inputs in arbitrary shift order. Return parameters from the measured
    end towards the clamp. A supplied mass counts as one extra reading.
    """
    s, z = list(map(F, shifts)), list(map(F, values))
    mass = None if end_mass is None else _positive(F(end_mass), "end mass")
    if len(s) != len(z) or not s or len(set(s)) != len(s) or min(s) < 0:
        raise ValueError("Use distinct nonnegative shifts, with one value at each")
    t = len(s)+int(mass is not None)
    bound = (t-1)//2 if max_edges is None else max_edges
    if type(bound) is not int or bound < 1 or 2*bound > t:
        raise ValueError("Insufficient data for requested bound")
    chain = _chain(s, z, bound, mass)
    return dict(masses=[str(m) for m, r in chain],
                resistances=[str(r) for m, r in chain],
                unconditional=t > 2*len(chain))


def recover_sweep(shifts, root, ratios, tips, joins, theta=1, *, max_edges=None):
    """Identify a tree of unknown size, including hidden subdivisions.

    With t shifts the unconditional stopping test detects up to floor((t-1)/2)
    edges per reduced path and floor(t/2) on a terminal path. A known
    upper bound max_edges=D allows 2D shifts. With just one tip,
    max(2,D) shifts suffice without an order bound.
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
    if l == 1 and t >= 2 and tips[0][0] > 0:
        from .path import recover_path
        data = [(a, (a+b[0])*z[0], a*a*z[0]) for a, b, z in zip(root, tips, ratios)]
        fit = recover_path(s, data, theta=theta)
        if max_edges is not None and (type(max_edges) is not int or max_edges < fit["path_sizes"][0]):
            raise ValueError("Check path bound")
        return fit
    if max_edges is not None and (type(max_edges) is not int or max_edges < 1 or t < 2*max_edges):
        raise ValueError("Require at least twice the stated upper bound in shifts")
    bound = (t-1)//2 if max_edges is None else max_edges
    tree = _ordered_shape(tips[0], joins[0])
    ch, order = _tree(tree)
    leaves, branches = _dfs(ch)
    leaves_index = {v: i for i, v in enumerate(leaves)}
    h = {1: [F(0)]*t}
    square = {1: [F(1)]*t}
    for v, d, b in zip(leaves, zip(*tips), zip(*ratios)):
        _positive(b[0], "static mass ratio")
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
        mass = ratios[0][leaves_index[v]] if v in leaves_index else None
        local_bound = bound if max_edges is not None else (t-1+int(mass is not None))//2
        parts[v] = _chain(s, z, local_bound, mass)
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

def longer_path(masses, resistances, shifts, *, keep_end_mass=False):
    """A positive path one edge longer with identical clamped readings.

    Parameters are in tip-to-clamp order. Prescribe at most 2*d shifts
    (2*d-1 when keeping the end mass). Return two lists of Fractions.
    No random search or polynomial root approximation is used.
    """
    m, r, s = (list(map(F, x)) for x in (masses, resistances, shifts))
    d = len(m)
    if (not d or len(r) != d or min(m+r) <= 0 or type(keep_end_mass) is not bool
            or len(s) > 2*d-int(keep_end_mass) or len(s) != len(set(s))
            or any(x < 0 for x in s)):
        raise ValueError("Check positive paths and the number of distinct nonnegative shifts")

    def add(x, y, scale=1):
        z = x+[F(0)]*max(0, len(y)-len(x))
        for i, v in enumerate(y):
            z[i] += v*scale
        return z

    def mul(x, y):
        z = [F(0)]*(len(x)+len(y)-1)
        for i, v in enumerate(x):
            for j, w in enumerate(y):
                z[i+j] += v*w
        return z

    def divide(x, y):
        z = list(x)
        q = [F(0)]*max(0, len(z)-len(y)+1)
        for j in reversed(range(len(q))):
            q[j] = z[j+len(y)-1]/y[-1]
            for i, a in enumerate(y):
                z[i+j] -= a*q[j]
        return q, z[:len(y)-1]

    # The two columns of the product of the continued fraction maps
    # satisfy A*D-B*N=1. The second gives the input compliance N/D.
    def column(a, b):
        for mass, resistance in zip(reversed(m), reversed(r)):
            a = add(a, b, resistance)
            b = add(b, [F(0)]+a, mass)
        return a, b

    _, B = column([F(1)], [])
    N, D = column([], [F(1)])
    a = F(1)
    while _at(D, -a) == 0:
        a += 1
    P = [F(1)]
    for x in s:
        P = mul(P, [x, -1])
    # U*D - N*V = P and P(-a)>0, so the new pole has positive residue.
    _, V = divide(mul(B, P), D)
    U, rem = divide(add(P, mul(N, V)), D)
    if any(rem):
        raise ArithmeticError("Polynomial identity failed")
    num, den = mul([a, 1], N), mul([a, 1], D)
    U += [F(0)]*(len(num)-len(U))
    t = 1/max([F(1)]+list(map(abs, U+V)))

    def value(pairs, x):
        z = F(0)
        for mass, resistance in reversed(pairs):
            z = 1/(mass*x+1/(resistance+z))
        return z

    while True:
        try:
            other = _strip(add(num, U, t), add(den, V, t))
        except (ValueError, ZeroDivisionError):
            t /= 2
            continue
        if ((keep_end_mass and other[0][0] != m[0])
                or any(value(other, x) != _at(N, x)/_at(D, x) for x in s)):
            raise ArithmeticError("Replay of competing path failed")
        return [p[0] for p in other], [p[1] for p in other]

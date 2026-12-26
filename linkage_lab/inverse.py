"""Reconstruct a weighted planted tree from boundary moments over the rationals."""
from fractions import Fraction as F


def _require(test):
    if not test:
        raise ValueError("Inconsistent or insufficient boundary moments")


def _topology(seq):
    # Sensor 0 is the first moving vertex. Every terminal vertex is measured.
    m = len(seq[0])
    _require(m > 0)
    dist = [[next((h for h, a in enumerate(seq) if a[i][j]), None)
             for j in range(m)] for i in range(m)]
    _require(all(d is not None for row in dist for d in row))
    adj = [set() for _ in range(m)]
    paths = [[0]]
    for i in range(1, m):
        lca = [(dist[0][i]+dist[0][j]-dist[i][j]) for j in range(i)]
        _require(all(t >= 0 and t % 2 == 0 for t in lca))
        b = max(range(i), key=lca.__getitem__)
        l = lca[b]//2
        _require(l < len(paths[b]) and l < dist[0][i])
        new = paths[b][:l+1]
        while len(new) < dist[0][i]:
            new.append(len(adj))
            adj.append(set())
        new.append(i)
        for a, b in zip(new[l:], new[l+1:]):
            adj[a].add(b)
            adj[b].add(a)
        for j, old in enumerate(paths):
            _require(2*sum(a == b for a, b in zip(old, new))-2 == lca[j])
        paths.append(new)
    _require(all(len(adj[i]) == 1 for i in range(1, m)))
    return adj


def _solve(K, first):
    n = len(K)
    aug = [row + [F(i == first)] for i, row in enumerate(K)]
    for j in range(n):
        _require(aug[j][j] > 0)
        aug[j] = [x/aug[j][j] for x in aug[j]]
        for i in range(n):
            if i != j and aug[i][j]:
                aug[i] = [a-aug[i][j]*b for a, b in zip(aug[i], aug[j])]
    return [row[-1] for row in aug]


def reconstruct(moments, theta=1):
    """Input H_j=(A**j)[S,S] from j=0 on. No rounding or eigenvalue fitting.

    Sensor zero is the mass next to the pivot. Output uses indices 0,...,n-1,
    with -1 denoting the pivot. Fix first mass to 1. Supply theta=2E/n.
    """
    seq = _read(moments, theta)
    return _recover(seq, theta, _topology(seq), 0)


def _read(moments, theta):
    seq = [[[F(x) for x in row] for row in a] for a in moments]
    _require(seq and F(theta) > 0)
    m = len(seq[0])
    _require(all(len(a) == m and all(len(row) == m for row in a) for a in seq))
    _require(all(a[i][j] == a[j][i] for a in seq for i in range(m) for j in range(i)))
    return seq


def _recover(seq, theta, adj, first):
    n, m = len(adj), len(seq[0])
    # Krylov vectors are sparse polynomials of A applied to sensor vectors.
    w = {s: {(0, s): F(1)} for s in range(m)}

    def dot(u, v, plus=0):
        result = F()
        for (k, i), x in u.items():
            for (l, j), y in v.items():
                _require(k+l+plus < len(seq))
                result += x*y*seq[k+l+plus][i][j]
        return result

    while len(w) < n:
        forcing = [(i, min(adj[i]-w.keys())) for i in w if len(adj[i]-w.keys()) == 1]
        _require(forcing)
        for i, j in forcing:
            if j in w:
                continue
            z = {(k+1, s): -v for (k, s), v in w[i].items()}
            for u in {i} | (adj[i] & w.keys()):
                norm = dot(w[u], w[u])
                _require(norm > 0)
                a = dot(w[u], w[i], 1)/norm
                for key, value in w[u].items():
                    z[key] = z.get(key, 0)+a*value
            w[j] = {k: x for k, x in z.items() if x}
    H = [dot(w[i], w[i]) for i in range(n)]
    K = [[dot(w[i], w[j], 1) for j in range(n)] for i in range(n)]
    for i in range(n):
        _require(H[i] > 0 and (i >= m or H[i] == 1))
        for j in range(i):
            _require(dot(w[i], w[j]) == 0)
            _require(K[i][j] < 0 if j in adj[i] else K[i][j] == 0)
    # Check every supplied moment in the non-normalized Krylov basis.
    P = [[F(i == j) for j in range(m)] for i in range(n)]
    for h, target in enumerate(seq):
        _require(P[:m] == target)
        if h < len(seq)-1:
            P = [[sum(K[i][j]*P[j][s] for j in adj[i] | {i})/H[i]
                  for s in range(m)] for i in range(n)]
    if first is None:
        edges = [(i,j) for i in range(n) for j in sorted(adj[i]) if i < j]
        return dict(diagonal=[str(K[i][i]/H[i]) for i in range(n)], edges=edges,
                    squared_entries=[str(K[i][j]**2/(H[i]*H[j])) for i,j in edges])
    y = _solve(K, first)
    _require(min(y) > 0)
    y = [x/y[first] for x in y]
    # A hidden first vertex has w_first = sqrt(H[first]) * e_first.
    # Divide all physical masses and conductances by its squared norm.
    masses = [y[i]**2 * H[i]/H[first] for i in range(n)]
    edges = [(-1, first)] + [(i, j) for i in range(n) for j in sorted(adj[i]) if i < j]
    conduct = [sum(a*b for a, b in zip(K[first], y))]
    conduct.extend(-K[i][j]*y[i]*y[j] for i, j in edges[1:])
    return dict(masses=list(map(str, masses)), edges=edges,
                squared_lengths=[str(F(theta)*H[first]/x) for x in conduct])


def terminals(moments, n=None, theta=1):
    """List all planted models for terminal sensors only. The first m indices
    label the sensors. New stem vertices are numbered after the terminal hull.
    The pivot is -1. The mass adjacent to it is normalized to one.
    """
    seq = _read(moments, theta)
    m = len(seq[0])
    if n is None:
        n = _size(seq)
    else:
        _require(type(n) is int and n >= m and len(seq) >= 2*n)
    return _candidates(seq, n, theta)


def _candidates(seq, n, theta):
    m = len(seq[0])
    hull = _topology(seq)
    _require(len(hull) <= n and (m == 1 or len(hull[0]) == 1))
    choices = [0] if m == 1 else range(m, len(hull))
    if theta is None and len(hull) == n:
        choices = [0]
    answers = []
    for v in choices:
        adj = [s.copy() for s in hull]
        first = v
        while len(adj) < n:
            adj[first].add(len(adj))
            adj.append({first})
            first = len(adj)-1
        try:
            model = _recover(seq, theta, adj, first if theta is not None else None)
        except ValueError:
            continue
        if theta is None:
            model.update(attachment=v if len(hull)<n else None)
        else:
            model.update(attachment=v, first=first)
        answers.append(model)
    _require(answers)
    return dict(n=n, hull_size=len(hull), stem_size=n-len(hull), solutions=answers)


def _size(seq):
    """Incremental rank of the positive block Hankel matrix by LDL^T."""
    m = len(seq[0])
    _require(m > 0 and seq[0] == [[int(i==j) for j in range(m)] for i in range(m)])
    indices = []
    rows = []
    pivots = []
    for h in range((len(seq)+1)//2):
        before = len(indices)
        for i in range(m):
            u = []
            for (k,s), row, d in zip(indices, rows, pivots):
                corr = sum(x*y*z for x,y,z in zip(row, u, pivots))
                u.append((seq[h+k][i][s]-corr)/d)
            norm = seq[2*h][i][i]-sum(x*x*z for x,z in zip(u,pivots))
            _require(norm>=0)
            if norm:
                indices.append((h,i))
                rows.append(u)
                pivots.append(norm)
        if before==len(indices):
            return before
    raise ValueError("More moments are needed to certify the dimension")


def operators(moments):
    """Real symmetric tree operators with negative edges. Mark all leaves or
    all but one, with at least two marks. Size inferred from moment ranks."""
    seq = _read(moments, 1)
    _require(len(seq[0]) >= 2)
    return _candidates(seq, _size(seq), None)

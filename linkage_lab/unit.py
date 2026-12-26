"""Exact sensor design for unit planted trees. No numerical eigendecompositions."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import gcd

from .spectra import _children


def _parts(parents, cutoff):
    children, order = _children(parents)
    if len(children[0]) != 1 or type(cutoff) is not int or cutoff < 1:
        raise ValueError("Use one pivot neighbour and a positive integer cutoff")
    size = {}
    for i in reversed(order[1:]):
        size[i] = 1 + sum(size[j] for j in children[i])
    result = []
    for i in order[1:]:
        if i != order[1] and size[i] <= cutoff:
            continue
        vertices = [i]
        for u in vertices:
            vertices.extend(j for j in children[u] if size[j] <= cutoff)
        result.append((vertices, children))
    return result


def _shape(root, children, vertices):
    # Canonical preorder, retaining a map to original vertex names.
    allowed = set(vertices)
    def visit(i):
        pairs = sorted(visit(j) for j in children[i] if j in allowed)
        return tuple(t for t, _ in pairs), (i,)+sum((v for _, v in pairs), ())
    return visit(root)


def _parents(t):
    out = []
    def visit(t, p):
        out.append(p)
        v = len(out)
        for q in t:
            visit(q, v)
    visit(t, 0)
    return out


def _blocks(t, s):
    # det(A+sI) and its root cofactor by scalar Schur complementation
    f, g = 1, 0
    for a, b in t:
        g = g*a + f*b
        f *= a
    return (s+1+len(t))*f-g, f


def _lists(targets, bound):
    """Generate by child multisets. Only smaller trees are kept in memory."""
    s = 1 << (9**bound).bit_length()
    @lru_cache(None)
    def evaluate(t):
        return _blocks([evaluate(x) for x in t], s)
    database = {}
    def forests(left, size=1, start=0):
        if left == 0:
            yield (), ()
            return
        for k in range(size, left+1):
            for i in range(start if k == size else 0, len(database[k])):
                child, pair = database[k][i]
                for seq, values in forests(left-k, k, i):
                    yield (child,)+seq, (pair,)+values

    nmax = max(targets, default=0)
    buckets = {}
    for n in range(1, nmax+1):
        requests = {}
        for t in targets.get(n, ()):
            p, q = evaluate(t)
            requests.setdefault((p, q), []).append(t)
            buckets[t] = []
        database[n] = []
        for seq, vals in forests(n-1):
            p, q = _blocks(vals, s)
            if n < nmax:
                database[n].append((seq,(p,q)))
            for (a,b), names in requests.items():
                if p*b == q*a:
                    # Order for multiset generation need not be canonical preorder.
                    def canonical(tree):
                        return tuple(sorted(map(canonical,tree)))
                    c = canonical(seq)
                    for t in names:
                        if c != t:
                            buckets[t].append(c)
    return s, buckets, evaluate


def _green(tree, evaluate):
    # In a Gaussian with precision A+sI the noise at each child has variance
    # q/p and its conditional mean given the parent is (q/p) times that value.
    R = []
    def visit(t, parent):
        p,q = evaluate(t)
        x = Fraction(q, p)
        row = [x*v for v in R[parent]] if R else []
        diag = x+x*row[parent] if row else x
        u = len(R)
        for j,r in enumerate(R):
            r.append(row[j])
        R.append(row + [diag])
        for child in t:
            visit(child, u)
    visit(tree, 0)
    return R


def _match(A, J, B):
    """Find a placement matching the marked resolvent, fixing the root."""
    choices = [[j for j, b in enumerate(B) if b[j] == A[i][i] and b[0] == A[i][0]]
               for i in J]
    order = sorted(range(len(J)), key=lambda i: len(choices[i]))
    placed = {}
    def step(k):
        if k == len(order):
            return [placed[i] for i in J]
        idx = order[k]
        i = J[idx]
        for j in choices[idx]:
            if j and j not in placed.values() and all(A[i][v] == B[j][u] for v,u in placed.items()):
                placed[i] = j
                answer = step(k+1)
                if answer is not None:
                    return answer
                del placed[i]
        return None
    return step(0)


def unit_choices(parents, sensors=()):
    """Other rooted shapes with the same joint resolvent, first mass implicit.

    Reports a witness assignment and whether the whole spectrum agrees.
    Exponential enumeration by size. For large data use unit_design.
    """
    n = len(parents)
    vertices, children = _parts(parents, n)[0]
    if (len(set(sensors)) != len(sensors) or
            any(type(i) is not int or not 1 <= i <= n for i in sensors)):
        raise ValueError("Use distinct integer mass labels in 1..n")
    t, labels = _shape(vertices[0], children, vertices)
    names = [labels[0]] + [i for i in sensors if i != labels[0]]
    J = [labels.index(i) for i in names[1:]]
    s, table, evaluate = _lists({n:[t]},n)
    A = _green(t, evaluate)
    ans = []
    for q in table[t]:
        placement = _match(A, J, _green(q, evaluate))
        if placement is not None:
            ans.append(dict(parents=_parents(q), sensors=[1]+[v+1 for v in placement],
                            same_spectrum=evaluate(t)[0] == evaluate(q)[0]))
    return dict(sensors=names, shift=s, alternatives=ans)


def _traces(t, s, evaluate, order):
    # Recover elementary symmetric functions from det(A+sI), then Newton sums.
    x = evaluate(t)[0]
    coeff = []
    while x:
        x,r = divmod(x,s)
        coeff.append(r)
    e = coeff[::-1]
    powers = [0]
    for j in range(1,order+1):
        total = sum((-1)**(i-1)*e[i]*powers[j-i] for i in range(1,min(j,len(e))))
        if j < len(e):
            total += (-1)**(j-1)*j*e[j]
        powers.append(total)
    return tuple(powers[1:])


def _separator(rows, n):
    """Exact homogeneous Fourier-Motzkin with back substitution."""
    rows = set(tuple(x//g for x in row) if (g:=gcd(*row)) else row for row in rows)
    if not rows:
        return (0,)*n
    if any(tuple(-x for x in r) in rows for r in rows):
        return None
    j = next(i for i,x in enumerate(next(iter(rows))) if x)
    pos = [r for r in rows if r[j] > 0]
    neg = [r for r in rows if r[j] < 0]
    reduced = {r for r in rows if not r[j]}
    reduced.update(tuple(a[j]*y - b[j]*x for x,y in zip(a,b)) for a in pos for b in neg)
    v = _separator(reduced,n)
    if v is None:
        return None
    def cut(r):
        return Fraction(-sum(x*y for x,y in zip(r,v)),r[j])
    low = max(map(cut,pos),default=None)
    high = min(map(cut,neg),default=None)
    z = high-1 if low is None else low+1 if high is None else (low+high)/2
    result = tuple(z.numerator if i==j else u*z.denominator for i,u in enumerate(v))
    assert all(sum(x*y for x,y in zip(r,result)) > 0 for r in rows)
    return result


def unit_design(parents, cutoff=6, bound=10):
    """Certify identification with a connected separating tree and local marks.

    Mark the first mass and roots with descendant size > cutoff. Pieces larger
    than bound are fully marked. Optimize the remaining cost with one common
    strictly increasing spectral score. No generic-weight assumption.
    """
    if type(bound) is not int or bound < 1:
        raise ValueError("Use a positive integer enumeration bound")
    groups, targets, forced, separators = {}, {}, [], []
    for part, children in _parts(parents,cutoff):
        separators.append(part[0])
        if len(part) > bound:
            forced.extend(part)
            continue
        t, names = _shape(part[0],children,part)
        if t not in groups:
            targets.setdefault(len(names),[]).append(t)
        groups.setdefault(t,[]).append(names)
    s, buckets, evaluate = _lists(targets,min(bound,len(parents)))
    # Power traces through this order separate all possible signed spectral
    # multiplicities by the Vandermonde matrix at distinct nonzero eigenvalues.
    universe = {q for t,alts in buckets.items() if alts for q in (t,*alts)}
    h = sum(len(_parents(q)) for q in universe)
    spectra = {q:_traces(q,s,evaluate,h) for q in universe}
    fixed = list(forced)
    options = []
    def local(t, alternatives):
        size = len(groups[t][0])
        A = _green(t,evaluate)
        probes = [(_green(q,evaluate),tuple(x-y for x,y in zip(spectra[q],spectra[t])))
                  for q in alternatives]
        results = {}
        for k in range(size):
            for J in combinations(range(1,size),k):
                changes = frozenset(diff for B,diff in probes if _match(A,J,B) is not None)
                if not changes:
                    results[changes] = J
                    return list(results.items())
                if changes not in results and all(any(row) for row in changes):
                    results[changes] = J
        raise ArithmeticError("Marking every vertex should identify the piece")
    for t, shapes in buckets.items():
        rows = groups[t]
        fixed.extend(names[0] for names in rows)
        if shapes:
            options.append((rows,local(t,shapes)))
    best = None
    def choose(i, selected, constraints, witness):
        nonlocal best
        if best is not None and len(selected) >= len(best[0]):
            return
        if i == len(options):
            best = (selected, witness)
            return
        rows, choices = options[i]
        for changes, J in choices:
            w = _separator(constraints | changes,h)
            if w is not None:
                extra = [r[j] for r in rows for j in J]
                choose(i+1, selected + extra, constraints | changes,w)
    choose(0, fixed, frozenset(), (0,)*h)
    marks,witness = best
    return dict(sensors=sorted(marks), separating_vertices=sorted(separators),
                large_piece_vertices=len(forced), ambiguous_piece_copies=sum(len(a) for a,b in options),
                score=list(witness), bound=bound, cutoff=cutoff)


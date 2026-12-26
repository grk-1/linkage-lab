"""Integer calculations with no eigenvalue or independence tolerance."""
from fractions import Fraction
from math import comb, lcm, prod


def _add(a, b):
    a = a + [0] * max(0, len(b)-len(a))
    for j, x in enumerate(b):
        a[j] += x
    return a


def _mul(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return c


def _branch(children, root):
    # Return arm lengths in the subdivided component when there is one fork.
    stack = [(root, 1)]
    forks = []
    count = 0
    while stack:
        v, depth = stack.pop()
        count += 1
        if len(children[v]) >= 2:
            forks.append((v, depth))
        stack += [(w, depth+1) for w in children[v]]
    if not forks:
        return {"rods": count, "type": "path", "period": 4*count + 2}
    arms = []
    if len(forks) == 1:
        v, depth = forks[0]
        arms = [2 * depth - 1]
        for w in children[v]:
            n = 2
            while children[w]:
                n += 2
                w = children[w][0]
            arms.append(n)
        arms.sort()
    period = {(1, 2, 2): 12, (1, 2, 4): 15}.get(tuple(arms))
    kind = "bounded" if period else "above plastic"
    if not period and len(arms) == 3 and arms[:2] == [1, 2]:
        kind = "Lehmer" if arms[2] == 6 else "below plastic"
    return {"rods": count, "type": kind, "arms": arms or None, "period": period}


def _children(parents):
    n = len(parents)
    if n < 1 or any(type(p) is not int or not 0 <= p <= n for p in parents):
        raise ValueError("Expected one integer parent per rod")
    children = [[] for _ in range(n+1)]
    for v, p in enumerate(parents, 1):
        children[p].append(v)
    order = [0]
    for v in order:
        order.extend(children[v])
    if len(order) != n+1:
        raise ValueError("Parent list contains a cycle")

    return children, order


def tree_spectrum(parents):
    """parent of v=1..n is parents[v-1]. Any vertex ordering is accepted."""
    children, order = _children(parents)
    n = len(parents)
    # Each subtree stores all matchings and those with the first vertex unused.
    poly = {}
    for v in reversed(order[1:]):
        free = all_match = [1]
        for w in children[v]:
            a, f = poly.pop(w)
            all_match = _add(_mul(all_match, a), [0]+_mul(free, f))
            free = _mul(free, a)
        # Insert the midpoint on the incoming edge.
        poly[v] = (_add(all_match, [0]+free), all_match)
    matches = [1]
    for root in children[0]:
        matches = _mul(matches, poly[root][0])
    char = [0] * (2*n+1)
    for s, count in enumerate(matches):
        k = 2*(n-s)
        for j in range(k+1):
            char[s+j] += count * (-1)**j * comb(k, j)
    parts = [_branch(children, r) for r in children[0]]
    periods = [p["period"] for p in parts]
    return dict(matching_counts=matches, step_ascending=char, parts=parts,
                period=lcm(*periods) if all(periods) else None)


def box(shape, masses):
    """Numbers of cells per axis. Masses in lexicographic vertex order, last axis fast."""
    if not shape or any(type(s) is not int or s < 1 for s in shape):
        raise ValueError("Each axis must contain at least one cell")
    dims = [x+1 for x in shape]
    m = [Fraction(x) for x in masses]
    if len(m) != prod(dims) or min(m) <= 0:
        raise ValueError("Expected a positive mass for every vertex")
    total = sum(m)
    labels = [(i, j) for i, s in enumerate(shape) for j in range(1, s+1)]
    def support(i, j):
        stride = prod(dims[i+1:])
        return {v for v in range(len(m)) if (v//stride) % dims[i] >= j}
    events = [support(*pair) for pair in labels]
    tot = [sum(m[v] for v in a) for a in events]
    edges = []
    for a, A in enumerate(events):
        for b in range(a):
            diff = total * sum(m[v] for v in A & events[b]) - tot[a] * tot[b]
            if diff:
                edges.append([a, b, str(diff/total)])
    degree = [0]*len(labels)
    for i, j, _ in edges:
        degree[i] += 1
        degree[j] += 1
    return dict(rods=labels, off_diagonal=edges, planar=max(degree) <= 1,
                spatial=not edges)

def fourbars(squared_lengths, masses):
    """Every component of two thrown 4-bars. Edges AB AD DC CB AF FE EB."""
    L = list(map(Fraction, squared_lengths))
    m = list(map(Fraction, masses))
    if len(L) != 7 or len(m) != 6 or min(L+m) <= 0:
        raise ValueError("Expected seven positive squared lengths and six positive masses")

    def factors(path):
        lines = [i for i in range(3)
                 if path[i] == L[0] and path[(i+1)%3] == path[(i+2)%3]]
        return (["line"+str(i+1) for i in lines]+
                (["conic"] if len(lines) == 1 else ["cubic"] if not lines else []))

    A,B,C,D,E,F = m
    ratios = [A/B,D/C,F/E]
    ok = len(set(ratios)) == 1
    cases = [dict(ADCB=p, AFEB=q, complete_meromorphic=p == q == "line2" and ok)
             for p in factors(L[1:4]) for q in factors(L[4:])]
    return dict(components=cases, parallel_mass_ratios=list(map(str,ratios)),
                any_integrable=any(c["complete_meromorphic"] for c in cases))



def common_bar(common, paths, endpoints, internal):
    """All complex shape components in factored form for q>=2 paths.

    common and every path triple are squared lengths. For a path A-F-E-B,
    supply AF,FE,EB in that order and the internal masses F,E. endpoints
    means masses A,B. A line number records the edge paired with AB.
    """
    L = Fraction(common)
    m, n = map(Fraction, endpoints)
    paths, internal = list(paths), list(internal)
    if len(paths) != len(internal) or len(paths) < 2 or min(L, m, n) <= 0:
        raise ValueError("Need positive parameters and at least two paths")
    ratios, factors = [m/n], []
    for row, pair in zip(paths, internal):
        a, b = map(Fraction, pair)
        x = list(map(Fraction, row))
        if len(x) != 3 or min(a, b, *x) <= 0:
            raise ValueError("Expected positive length triples and mass pairs")
        ratios.append(a/b)
        lines = [i for i in range(3) if x[i] == L and x[(i+1) % 3] == x[(i+2) % 3]]
        f = [{"shape": f"line{i+1}", "choices": [i+1]} for i in lines]
        if len(lines) < 3:
            f.append(dict(shape="conic" if lines else "cubic",
                          choices=[i+1 for i in range(3) if i not in lines]))
        factors.append(f)
    ok = (len(paths) == 2 and len(set(ratios)) == 1
          and all(any(j["shape"] == "line2" for j in f) for f in factors))
    return dict(factors=factors, component_count=prod(map(len, factors)),
                dimension=len(paths)+1, parallel_mass_ratios=list(map(str, ratios)),
                integrable_components=[["line2", "line2"]] if ok else [],
                any_integrable=ok)

"""A deterministic (2,3) pebble game with a separately replayable transcript."""
from collections import deque
import json


def _require(ok):
    if not ok:
        raise ValueError("Invalid graph or rank certificate")


def _vertices(vs, n):
    vs = list(vs)
    _require(all(type(v) is int and 0 <= v < n for v in vs))
    return sorted(set(vs))


def _ground(p):
    if len(p) < 2:
        return []
    return [p[:2]] + [[a, v] for v in p[2:] for a in p[:2]]


def _flip(g, path):
    for a, b in zip(path, path[1:]):
        g[a].remove(b)
        g[b].add(a)


def _play(g, a, b):
    # Outgoing edges own one pebble each. Gather four free pebbles at a,b.
    moves = []
    while g[a] or g[b]:
        parent = {a: None, b: None}
        queue = deque([a, b])
        target = None
        while queue and target is None:
            v = queue.popleft()
            for w in sorted(g[v]):
                if w in parent:
                    continue
                parent[w] = v
                if len(g[w]) < 2:
                    target = w
                    break
                queue.append(w)
        if target is None:
            return moves, sorted(parent)
        p = []
        while target is not None:
            p.append(target)
            target = parent[target]
        moves.append(p[::-1])
        _flip(g, moves[-1])
    return moves, []


def _audit(g, a, b, moves, tight):
    # This verifier never searches. Only edge reversals and cardinalities matter.
    for path in moves:
        _require(len(path) >= 2 and path[0] in (a, b) and path[-1] not in (a, b))
        _require(len(set(path)) == len(path))
        _require(all(type(i) is int and i in g for i in path))
        _require(len(g[path[-1]]) < 2)
        _require(all(j in g[i] for i, j in zip(path, path[1:])))
        _flip(g, path)
    if tight:
        s = set(tight)
        _require(all(type(i) is int for i in tight) and sorted(s) == tight)
        _require(s <= g.keys() and {a, b} <= s)
        _require(sum(len(g[v] & s) for v in s) == 2 * len(s) - 3)
    else:
        _require(not g[a] and not g[b])


def _solve(n, edges, fixed, replay=None):
    _require(type(n) is int and n >= 1)
    p = _vertices(fixed, n)
    e = set()
    for pair in edges:
        a, b = pair
        _require(len(_vertices([a, b], n)) == 2)
        e.add(tuple(sorted((a, b))))
    e = sorted(e)
    logs = []

    def rank(nodes, ground, bars, queries=()):
        g = {v: set() for v in nodes}
        log = []
        source = None if replay is None else replay[len(logs)]
        logs.append(log)
        used = 0
        answers = []
        for probing, pairs in [(False, _ground(ground) + list(bars)), (True, queries)]:
            for a, b in pairs:
                if source is None:
                    moves, tight = _play(g, a, b)
                else:
                    moves, tight = source[len(log)]
                    _audit(g, a, b, moves, tight)
                log.append([moves, tight])
                if probing:
                    answers.append(bool(tight))
                elif not tight:
                    g[a].add(b)
                    used += 1
        if source is not None:
            _require(len(source) == len(log))
        return used - len(_ground(ground)), answers

    fixed_set = set(p)
    if len(p) >= 2:
        test = sorted(set(range(n)) - fixed_set)
        probes = [(a, v) for v in test for a in p[:2]]
        _, ans = rank(range(n), p, e, probes)
        fixed_set.update(v for j, v in enumerate(test) if all(ans[2*j:2*j+2]))

    adj = [set() for _ in range(n)]
    for a, b in e:
        adj[a].add(b)
        adj[b].add(a)
    left = set(range(n)) - fixed_set
    parts = []
    while left:
        stack = [min(left)]
        left.remove(stack[0])
        comp = set()
        pins = set()
        while stack:
            a = stack.pop()
            comp.add(a)
            pins.update(adj[a] & fixed_set)
            for b in adj[a] & left:
                left.remove(b)
                stack.append(b)
        bars = [(a, b) for a, b in e if a in comp or b in comp]
        r, _ = rank(comp | pins, sorted(pins), bars)
        d = 2 * len(comp) - r - (0 if pins else 2)
        ok = d <= (1 if len(pins) >= 2 else 2)
        parts.append(dict(vertices=sorted(comp), pins=sorted(pins), dof=d,
                          rank=r, complete_rational=ok,
                          complete_meromorphic=ok))
    return dict(fixed=sorted(fixed_set), parts=parts,
                complete_rational=all(x["complete_rational"] for x in parts),
                complete_meromorphic=all(x["complete_meromorphic"] for x in parts),
                certificate=logs)


def planar(n, edges, fixed=()):
    """Generic free planar classification. Vertices are numbered from 0 through n-1."""
    return _solve(n, edges, fixed)


def verify_planar(n, edges, fixed, result):
    """Replay a JSON result. Returns False for an invalid proof or changed verdict."""
    try:
        rebuilt = _solve(n, edges, fixed, result["certificate"])
        return json.dumps(rebuilt, sort_keys=True) == json.dumps(result, sort_keys=True)
    except (ValueError, IndexError, KeyError, TypeError, AttributeError, OverflowError):
        return False

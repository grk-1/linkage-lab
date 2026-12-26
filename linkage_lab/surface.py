"""Disjoint tree witnesses and orders of vanishing for grounded surfaces."""
from collections import deque
import json
from .planar import _ground, _require, planar, verify_planar


def _path(graph, u, v):
    path = {u: set()}
    queue = [u]
    for a in queue:
        if a == v:
            return path[a]
        for b, i in graph.get(a, ()):
            if b not in path:
                path[b] = path[a] | {i}
                queue.append(b)


def _graph(forest, ends):
    G = {}
    for i in sorted(forest):
        a, b = ends[i]
        G.setdefault(a, []).append((b, i))
        G.setdefault(b, []).append((a, i))
    return G


def _pack(ends):
    # Shortest augmenting paths in the union of two graphic matroids.
    owner = {}
    for start in range(len(ends[0])):
        graphs = [_graph([j for j in owner if owner[j] == c], ends[c]) for c in (0,1)]
        queue = deque([start])
        prev = {start: None}
        done = False
        while queue and not done:
            i = queue.popleft()
            for c in (0, 1):
                if owner.get(i) == c or ends[c][i] is None:
                    continue
                path = _path(graphs[c], *ends[c][i])
                if path is None:
                    while i is not None:
                        owner[i], c, i = c, owner.get(i), prev[i]
                    done = True
                    break
                for j in sorted(path):
                    if j not in prev:
                        prev[j] = i
                        queue.append(j)
        if not done:
            return None
    return [owner[i] for i in range(len(owner))]


def _record(vertices, pins, bars, root, colors=None):
    _require(root in vertices and type(root) is int)
    ends = [[None if a in pins or b in pins else (a,b) for a,b in bars],
            [None if root in (a,b) else tuple(-1 if x in pins else x for x in (a,b))
             for a,b in bars]]
    if colors is None:
        colors = _pack(ends)
        if colors is None:
            return None
    _require(len(colors) == len(bars) and all(type(v) is int and v in (0,1) for v in colors))
    graphs = []
    for c in (0,1):
        ids = [i for i,k in enumerate(colors) if k == c]
        _require(len(ids) == len(vertices)-1 and all(ends[c][i] for i in ids))
        G = _graph(ids, ends[c])
        _require(all(_path(G, root if c == 0 else -1, v) is not None for v in vertices if v != root))
        graphs.append(G)
    anchors = {}
    for v in vertices:
        if v != root:
            path = _path(graphs[1], -1, v)
            anchors[v] = next(x for j in path for x in bars[j] if x in pins)
    first = [i for i,e in enumerate(bars) if root in e or pins.intersection(e)]
    need = {}
    for i, (u,v) in enumerate(bars):
        if i not in first:
            if colors[i] == 0 and anchors[u] != anchors[v]:
                first.append(i)
            else:
                need[i] = _path(graphs[1-colors[i]], u, v)
    rank = {j:i+1 for i,j in enumerate(first)}
    power = rank.copy()
    while need:
        i = next(i for i,path in need.items() if rank.keys() & path)
        rank[i] = len(rank)+1
        power[i] = rank[i] + min(rank[j] for j in need.pop(i) if j in rank)
    return dict(root=root, basis=[list(b) for b in bars], colors=colors,
                order=list(rank), squared_length_exponents=[power[i] for i in range(len(bars))])


def _generate(n, edges, report, replay=None):
    out = []
    for part, log in zip(report["parts"], report["certificate"][-len(report["parts"]):]):
        if part["dof"] != 2 or len(part["pins"]) < 2:
            continue
        vertices, pins = set(part["vertices"]), set(part["pins"])
        bars = sorted({tuple(sorted(e)) for e in edges if vertices.intersection(e)})
        basis = [b for b, (_,tight) in zip(bars, log[len(_ground(part["pins"])):]) if not tight]
        _require(len(basis) == 2*len(vertices)-2)
        if replay is None:
            for r in sorted(vertices):
                if any(r in b and pins.intersection(b) for b in basis):
                    continue
                record = _record(vertices, pins, basis, r)
                if record is not None:
                    break
            else:
                raise ArithmeticError("No stable vertex in grounded component")
        else:
            item = replay[len(out)]
            record = _record(vertices, pins, basis, item["root"], item["colors"])
        out.append(record)
    return out


def surfaces(n, edges, fixed):
    """Rank proof plus one pair of trees per multiply grounded two-DOF component."""
    graph = planar(n, edges, fixed)
    return dict(graph=graph, witnesses=_generate(n, edges, graph))


def verify_surfaces(n, edges, fixed, result):
    """Replay ranks, check both trees and recompute the short-bar order."""
    try:
        g = result["graph"]
        if not verify_planar(n, edges, fixed, g):
            return False
        expected = dict(graph=g, witnesses=_generate(n, edges, g, result["witnesses"]))
        return json.dumps(expected, sort_keys=True) == json.dumps(result, sort_keys=True)
    except (ValueError, IndexError, TypeError, KeyError, StopIteration, AttributeError):
        return False


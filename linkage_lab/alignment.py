"""Exact hierarchical ranks and conversion for sums of rational tensor trees."""
from fractions import Fraction as Q
from itertools import chain, product
import numpy as np

from .words import _clear
from .tensors import TensorLaw


def _topology(n, pairs):
    available = set(range(n))
    for j, (a, b) in enumerate(pairs):
        if (type(a) is not int or type(b) is not int or
                a == b or a not in available or b not in available):
            raise ValueError("Expected two different unconsumed children")
        available.difference_update((a, b))
        available.add(n+j)
    if len(available) != 1:
        raise ValueError("Incomplete hierarchy")


class _Model:
    """Double the original tree. Equal observations are summed only off the cut."""
    def __init__(self, leaves, joins, final):
        self.raw, self.grams, self.maps = [], [], []
        self.scale = 1
        for leaf in leaves:
            rows, d = _clear(leaf)
            a = np.asarray(rows, dtype=object)
            if a.ndim != 2 or min(a.shape) < 1:
                raise ValueError("Expected nonempty rectangular leaf")
            self.raw.append(a)
            self.grams.append(a.T@a)
            self.scale *= d
        joins = list(joins)
        self.pairs = [(i, j) for i, j, _ in joins]
        _topology(len(self.raw), self.pairs)
        for i, j, t in joins:
            u = [list(a) for a in t]
            l, r = len(self.grams[i]), len(self.grams[j])
            rows, d = _clear(chain.from_iterable(u))
            if not u or any(len(a) != l for a in u) or any(len(v) != r for v in rows):
                raise ValueError("Mismatched tensor shape")
            A = np.asarray(rows, dtype=object).reshape(len(u), l, r)
            self.scale *= d
            self.maps.append((i, j, A))
            self.grams.append(self._two(A, self.grams[i], self.grams[j]))
        (f,), d = _clear([final])
        if len(f) != len(self.grams[-1]):
            raise ValueError("Inconsistent readout")
        self.final = np.asarray(f, dtype=object)
        self.scale *= d

    @staticmethod
    def _two(A, x, y):
        # Source indices (u,v) and (u',v') with table A[i,u,v].
        s = len(A)
        return (x.T@A@y).reshape(s, -1) @ A.reshape(s, -1).T

    def inner(self, a, b):
        v = [np.outer(row[a[i]], row[b[i]]) if i in a else None
             for i, row in enumerate(self.raw)]
        for i, j, t in self.maps:
            if v[i] is None and v[j] is None:
                v.append(None)
            else:
                x = self.grams[i] if v[i] is None else v[i]
                y = self.grams[j] if v[j] is None else v[j]
                v.append(self._two(t, x, y))
        return self.final @ v[-1] @ self.final

    def value(self, a):
        v = [row[a[i]] for i, row in enumerate(self.raw)]
        for i, j, t in self.maps:
            v.append((v[i]@t)@v[j])
        return Q(self.final@v[-1], self.scale)


def _basis(models, candidates, cap):
    # RREF on selected Gram rows. Only compute rows at pivots and candidate
    # diagonals. The residual norm is zero exactly at a dependent slice.
    pivots, rows = [], []
    def dot(a, b):
        return Q(sum(m.inner(candidates[a], candidates[b]) for m in models))
    for j in range(len(candidates)):
        z = dot(j, j)
        partial = [(r[j], dot(j, k)) for k, r in zip(pivots, rows) if r[j]]
        z -= sum(c*d for c, d in partial)
        if z == 0:
            continue
        if z < 0:
            raise ArithmeticError("Invalid Gram matrix")
        if len(rows) == cap:
            raise ValueError("Joint flattening rank exceeds max_rank")
        new = [dot(j, h) for h in range(len(candidates))]
        for k, r in zip(pivots, rows):
            c = new[k]
            if c:
                new = [x-c*y for x, y in zip(new, r)]
        new = [x/z for x in new]
        for a, r in enumerate(rows):
            if r[j]:
                rows[a] = [x-r[j]*y for x, y in zip(r, new)]
        pivots.append(j)
        rows.append(new)
    basis = [candidates[i] for i in pivots]
    if not basis:
        return [candidates[0]], [[Q(0)]*len(candidates)], 0
    return basis, rows, len(rows)


def align_trees(models, hierarchy=None, *, coefficients=None, max_rank=16,
                epsilon="1/10", max_rows=100000, power=1, evidence=None, max_width=64):
    """Re-express signed tree models with labelled leaves on a common hierarchy.

    A model is (leaves, joins, final) as for TensorLaw. Leaf order and
    alphabets must agree. By default take the first hierarchy and the
    difference of two models. For any other linear combination supply its
    coefficients. Returns a TensorLaw with ranks in node order, the chosen
    hierarchy and one readout per original model. Cut ranks are computed by
    rational elimination on Gram matrices, without numerical thresholding.
    With power>1 or evidence the result is a conditional PowerLaw.
    """
    ms = [_Model(*t) for t in models]
    if not ms or type(max_rank) is not int or max_rank < 1:
        raise ValueError("Check model list and rank cap")
    sizes = list(map(len, ms[0].raw))
    if any(list(map(len, m.raw)) != sizes for m in ms):
        raise ValueError("Mismatched leaf alphabets")
    weights = [1, -1] if coefficients is None else list(map(Q, coefficients))
    if len(weights) != len(ms):
        raise ValueError("Need one coefficient per model")
    n = len(sizes)
    pairs = ms[0].pairs if hierarchy is None else list(hierarchy)
    _topology(n, pairs)
    blocks, ranks, leaves, joins = [], [], [], []
    for i, s in enumerate(sizes):
        basis, rows, rank = _basis(ms, [{i: a} for a in range(s)], max_rank)
        blocks.append(basis)
        ranks.append(rank)
        leaves.append(list(zip(*rows)))
    for i, j in pairs:
        candidates = [a | b for a, b in product(blocks[i], blocks[j])]
        basis, rows, rank = _basis(ms, candidates, max_rank)
        blocks.append(basis)
        ranks.append(rank)
        b = len(blocks[j])
        tensor = [[v[t:t+b] for t in range(0, len(v), b)] for v in rows]
        joins.append((i, j, tensor))
    queries = tuple(tuple(m.value(x) for x in blocks[-1]) for m in ms)
    final = [sum(a*b for a, b in zip(weights, y)) for y in zip(*queries)]
    if type(power) is not int or power != 1 or evidence is not None:
        from .powers import PowerLaw
        out = PowerLaw(leaves, joins, final, power, evidence=evidence, epsilon=epsilon,
                       max_rows=max_rows, max_width=max_width)
    else:
        out = TensorLaw(leaves, joins, final, epsilon=epsilon, max_rows=max_rows)
    out.hierarchy, out.ranks, out.readouts = tuple(pairs), tuple(ranks), queries
    return out

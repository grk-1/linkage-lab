"""Rational power sums, conditional marginals and power-biased sampling."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb, prod
import random
import numpy as np

from .alignment import _Model
from .tensors import TensorLaw, _choose


def _lift(T, left, right, output):
    # Expand prod_j sum_ab T[j,a,b] x_a y_b into symmetric monomials.
    loc = ({key: i for i, key in enumerate(left)}, {key: i for i, key in enumerate(right)})
    rows = [[(a, b, int(t[a, b])) for a, b in zip(*np.nonzero(t))] for t in T]
    lifted = np.zeros((len(output), len(left), len(right)), dtype=object)
    for k, word in enumerate(output):
        poly = {((), ()): 1}
        for j in word:
            nxt = {}
            for (a, b), u in poly.items():
                for i, h, v in rows[j]:
                    key = tuple(sorted((*a, i))), tuple(sorted((*b, h)))
                    nxt[key] = nxt.get(key, 0)+u*v
            poly = nxt
        for (a, b), v in poly.items():
            lifted[k, loc[0][a], loc[1][b]] = v
    return lifted


def _symmetric(model, degree, cap):
    if degree == 1:
        return model
    keys, leaves, joins = [], [], []
    if degree > 128:
        raise MemoryError("Degree too large to materialize symmetric tensors")
    for G in model.grams:
        n = len(G)
        if comb(n+degree-1, degree) > cap:
            raise MemoryError("Symmetric power is too wide. Increase max_width.")
        keys.append(list(combinations_with_replacement(range(n), degree)))
    for raw, indices in zip(model.raw, keys):
        leaves.append([[prod(row[i] for i in word) for word in indices] for row in raw])
    for i, j, t in model.maps:
        out = keys[len(leaves)+len(joins)]
        joins.append((i, j, _lift(t, keys[i], keys[j], out)))
    f = model.final.reshape(1, -1, 1)
    final = _lift(f, keys[-1], [(0,)*degree], [(0,)*degree])[0, :, 0]
    return _Model(leaves, joins, final)


def _child(T, dual, other):
    # Sum the other subtree against its second moment. Index ordering
    # dual[o,p] T[o,i,j] other[j,k] T[p,h,k] -> result[i,h].
    a = (dual@T.reshape(len(T), -1)).reshape(T.shape)@other
    b = T.transpose(1, 0, 2).reshape(T.shape[1], -1)
    return a.transpose(1, 0, 2).reshape(b.shape)@b.T


def _weights(rows, dual):
    return ((rows@dual)*rows).sum(axis=1).tolist()


class PowerLaw:
    """Absolute integer powers of a signed tensor tree. Same format as TensorLaw.

    evidence maps leaf indices to fixed labels. normalizer bounds (lower,
    upper) include only words consistent with evidence. Even powers have
    exact normalizers and all one-site marginals by a double contraction.
    The odd backend uses rational absolute-value compression.
    """
    def __init__(self, leaves, joins, final, power=2, *, evidence=None, max_width=64,
                 max_rows=100000, epsilon="1/10"):
        if type(power) is not int or power < 1 or type(max_width) is not int or max_width < 1:
            raise ValueError("Use positive integer power and width budget")
        self.power = power
        leaves = [list(leaf) for leaf in leaves]
        for i, v in ({} if evidence is None else evidence).items():
            if (type(i) is not int or not 0 <= i < len(leaves) or type(v) is not int
                    or not 0 <= v < len(leaves[i])):
                raise ValueError("Invalid evidence")
            leaves[i] = [row if j == v else [0]*len(row) for j, row in enumerate(leaves[i])]
        raw = _Model(leaves, joins, final)
        degree = power if power % 2 else power//2
        self._model = m = _symmetric(raw, degree, max_width)
        scale = raw.scale**power
        self.widths = tuple(map(len, m.grams))
        if power % 2:
            self._odd = t = TensorLaw(m.raw, m.maps, m.final, epsilon=epsilon, max_rows=max_rows)
            self.lower, self.upper = t.lower/scale, t.upper/scale
        else:
            self.lower = self.upper = Q(m.final@m.grams[-1]@m.final, scale)

    def marginals(self):
        """One exact rational probability vector per leaf, for even powers."""
        if self.power % 2 or not self.lower:
            raise ValueError("Marginals need an even power and nonzero mass")
        m = self._model
        n = len(m.raw)
        result = [None]*n
        todo = [(len(m.grams)-1, np.outer(m.final, m.final))]
        while todo:
            node, dual = todo.pop()
            if node < n:
                row = _weights(m.raw[node], dual)
                total = sum(row)
                result[node] = tuple(Q(x, total) for x in row)
            else:
                i, j, T = m.maps[node-n]
                todo.append((i, _child(T, dual, m.grams[j])))
                todo.append((j, _child(T.swapaxes(1, 2), dual, m.grams[i])))
        return result

    def _draw(self, rng):
        m = self._model
        n = len(m.raw)
        labels, values = [0]*n, [None]*len(m.grams)
        todo = [(len(values)-1, np.outer(m.final, m.final), 0)]
        while todo:
            node, dual, stage = todo.pop()
            if node < n:
                label = _choose(rng, _weights(m.raw[node], dual))
                labels[node] = label
                values[node] = m.raw[node][label]
                continue
            i, j, T = m.maps[node-n]
            if stage == 0:
                todo.append((node, dual, 1))
                todo.append((i, _child(T, dual, m.grams[j]), 0))
            elif stage == 1:
                A = values[i]@T
                todo.append((node, None, 2))
                todo.append((j, A.T@dual@A, 0))
            else:
                values[node] = (values[i]@T)@values[j]
        return tuple(labels)

    def sample(self, count=1, seed=None):
        """Independent full records and total proposals, including rejections."""
        if self.power % 2:
            return self._odd.sample(count, seed)
        if type(count) is not int or count < 1 or not self.lower:
            raise ValueError("Need a positive count and nonzero total")
        rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        return [self._draw(rng) for _ in range(count)], count

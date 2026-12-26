"""Simultaneous absolute sums and independent draws for signed tree contractions.

All coordinates are rational. The bottom-up pass preserves every linear query.
At a split, compression is used once more on the linear functionals passed
to the left. Only the final rejection coin uses the original amplitude.
"""
from fractions import Fraction as Q
from itertools import chain
import random

from .words import _clear, _compress, _dot, _value


def _product(t, x, y):
    return tuple(_dot(x, (_dot(row, y) for row in a)) for a in t)


def _matrix(t, c):
    return [tuple(_dot(c, col) for col in zip(*rows)) for rows in zip(*t)]


def _choose(rng, weights):
    z = rng.randrange(sum(weights))
    for i, w in enumerate(weights):
        if z < w:
            return i
        z -= w
    raise ArithmeticError("Unresolved categorical draw")


class TensorLaw:
    """Signed bilinear tree with rational leaves and one linear readout.

    Each leaf is a nonempty list of possible vectors. Join number j creates
    node n+j from (left, right, tensor), with tensor[out][left][right].
    All indices start at zero. The output law on leaf labels is proportional
    to the absolute value of the readout. The leaves are used exactly once.
    """
    def __init__(self, leaves, joins, final, *, epsilon="1/10", max_rows=100000):
        self.epsilon = Q(epsilon)
        if not 0 < self.epsilon <= 1 or type(max_rows) is not int or max_rows < 1:
            raise ValueError("Check tolerance and row budget")
        self.max_rows = max_rows
        self.rows, self.joins, dims = [], [], []
        self.factor = Q(1)
        self.scale = 1
        # Equal integer tables share storage. Denominators, error factors
        # and random choices still count separately at every occurrence.
        tables, cache = {}, {}
        for leaf in leaves:
            rows, s = _clear(leaf)
            if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
                raise ValueError("Expected a nonempty rectangular leaf")
            rows = tuple(rows)
            self.rows.append(tables.setdefault(rows, rows))
            self.scale *= s
            dims.append(len(rows[0]))
        self.n = n = len(dims)
        if not n:
            raise ValueError("Empty tree")
        self._tol = self.epsilon/(4*n)
        available = set(range(n))
        for l, r, tensor in joins:
            if (type(l) is not int or type(r) is not int or
                    l == r or l not in available or r not in available):
                raise ValueError("Every join must use two distinct remaining nodes")
            mats = [list(a) for a in tensor]
            flat, s = _clear(chain.from_iterable(mats))
            if (not mats or any(len(a) != dims[l] for a in mats)
                    or any(len(row) != dims[r] for row in flat)):
                raise ValueError("Incompatible bilinear map")
            d = dims[l]
            t = tuple(tuple(flat[i:i+d]) for i in range(0, len(flat), d))
            self.scale *= s
            self._check(len(self.rows[l])*len(self.rows[r]))
            key = id(self.rows[l]), id(self.rows[r]), t
            if key not in cache:
                both = [_product(t, x, y) for x in self.rows[l] for y in self.rows[r]]
                reduced, factor = _compress(both, self._tol)
                cache[key] = tuple(reduced), factor
            rows, factor = cache[key]
            self.factor *= factor
            available.difference_update((l, r))
            available.add(len(dims))
            self.rows.append(rows)
            self.joins.append((l, r, t))
            dims.append(len(t))
        if len(available) != 1:
            raise ValueError("Join list does not form a single tree")
        self.width = dims[-1]
        self.final, den = self._readout(final)
        self.denominator = self.scale*den
        self._weight = _value(self.rows[-1], self.final)
        self.lower = Q(self._weight, self.denominator)
        self.upper = self.lower*self.factor
        self.sizes = tuple(map(len, self.rows))
        # At most one extra compression per join on a downward pass.
        self.proposal_factor = self.factor*(1+self._tol)**(n-1)

    def _readout(self, query):
        (z,), den = _clear([query])
        if len(z) != self.width:
            raise ValueError("Wrong readout dimension")
        return z, den

    def _check(self, size):
        if size > self.max_rows:
            raise MemoryError("Row budget exceeded. Increase max_rows or epsilon.")

    def bounds(self, query):
        """Reuse all stored contractions for another rational readout."""
        z, den = self._readout(query)
        low = Q(_value(self.rows[-1], z), self.scale*den)
        return low, low*self.factor

    def amplitude(self, word):
        """Signed evaluation on the uncompressed tree."""
        if len(word) != self.n:
            raise ValueError("Wrong word length")
        vals = []
        for a, leaf in zip(word, self.rows):
            if type(a) is not int or not 0 <= a < len(leaf):
                raise ValueError("Invalid leaf label")
            vals.append(leaf[a])
        for l, r, t in self.joins:
            vals.append(_product(t, vals[l], vals[r]))
        return Q(_dot(self.final, vals[-1]), self.denominator)

    def _proposal(self, choose):
        # An explicit stack permits arbitrary height. On return from a
        # subtree, x is its uncompressed vector at the sampled leaves.
        todo = [(len(self.rows)-1, [self.final], 0, None)]
        result = [None]*self.n
        q = Q(1)
        while todo:
            j, queries, phase, saved = todo.pop()
            if j < self.n:
                weights = [_value(queries, v) for v in self.rows[j]]
                a = choose(j, weights)
                result[j] = a
                q *= Q(weights[a], sum(weights))
                x = self.rows[j][a]
                continue
            l, r, t = self.joins[j-self.n]
            if phase == 0:
                self._check(len(queries)*len(self.rows[r]))
                mats = [_matrix(t, c) for c in queries]
                raw = [tuple(_dot(row, y) for row in a) for a in mats for y in self.rows[r]]
                dual, _ = _compress(raw, self._tol)
                todo.append((j, mats, 1, None))
                todo.append((l, dual, 0, None))
            elif phase == 1:
                right = [tuple(_dot(col, x) for col in zip(*a)) for a in queries]
                todo.append((j, None, 2, x))
                todo.append((r, right, 0, None))
            else:
                x = _product(t, saved, x)
        prob = abs(_dot(self.final, x))/(q*self._weight*self.proposal_factor)
        if not 0 < prob <= 1:
            raise ArithmeticError("Unresolved proposal bound")
        return tuple(result), q, prob

    def sample(self, count=1, seed=None):
        """Draw independent label tuples by rational rejection, returning trials."""
        if type(count) is not int or count <= 0 or not self.lower:
            raise ValueError("Need a positive absolute sum and sample count")
        rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        out, attempts = [], 0
        while len(out) < count:
            word, _, p = self._proposal(lambda j, w: _choose(rng, w))
            attempts += 1
            if rng.randrange(p.denominator) < p.numerator:
                out.append(word)
        return out, attempts

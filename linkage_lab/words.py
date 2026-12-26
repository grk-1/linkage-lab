"""Deterministic rational enclosures and independent samples of signed word laws.

Each layer contains one transfer matrix per symbol. State dimensions may
change. Fractions are cleared separately at each layer. No tests of numerical
rank or equality are made with a tolerance.
"""
from fractions import Fraction as Q
from itertools import chain
from math import gcd, lcm, prod
import random


def _dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def _clear(rows):
    data = [tuple(map(Q, row)) for row in rows]
    d = lcm(*(x.denominator for row in data for x in row))
    return [tuple(int(d*x) for x in row) for row in data], d


def _value(rows, v):
    return sum(abs(_dot(x, v)) for x in rows)


def _basis(rows):
    """Coordinates in a basis of signed sums from the row zonotope.

    Choose a nonzero residual column, sum the rows with its signs and
    eliminate it. The column L1 norms of coordinates are at most 1,2,4,...
    """
    N = len(rows)
    work = [tuple(col) for col in zip(*rows)]
    coeff = []
    while work:
        z = max(work, key=lambda a: sum(map(abs, a)))
        p = sum(map(abs, z))
        if not p:
            break
        signs = [(a > 0)-(a < 0) for a in z]
        for j, (v, den) in enumerate(coeff):
            c = _dot(signs, v)
            vec = [p*x-c*y for x, y in zip(v, z)]
            g = gcd(den*p, *vec)
            coeff[j] = ([a//g for a in vec], den*p//g)
        coeff.append((z, p))
        work.remove(z)
        for j, col in enumerate(work):
            c = _dot(signs, col)
            new = [p*x-c*y for x, y in zip(col, z)]
            g = gcd(*new) or 1
            work[j] = tuple(a//g for a in new)
    unit = lcm(*(d for v, d in coeff))
    cols = [[(unit//d)*x for x in v] for v, d in coeff]
    return list(zip(*cols)) if cols else [()]*N, unit


def _planar(pieces, tolerance):
    """Adaptive dyadic arcs. Only the cell containing a normal can lose mass.

    Orient the two faces from -pi/4 to 3pi/4. At a cell sum (x,y), the
    denominator in its normal direction follows from the total and the
    prefix sums. Refining any other cell leaves that value unchanged.
    """
    faces = [[], []]
    X = Y = 0
    for j, w, v, z in pieces:
        X += v[0]
        Y += v[1]
        faces[j].append((v[1] if j == 0 else -v[0], w, v, z))
    blocks = []
    for face in faces:
        if face:
            a = sum(v[0] for _, _, v, _ in face)
            b = sum(v[1] for _, _, v, _ in face)
            blocks.append((face, a, b, X, Y, 0, 1))
            X -= 2*a
            Y -= 2*b
    out = []
    high, low = 0, 1
    while blocks:
        cell, x, y, X, Y, pivot, unit = blocks.pop()
        den = x*Y-y*X
        loss = sum(abs(x*v[1]-y*v[0]) for _, _, v, _ in cell)
        if loss*tolerance.denominator <= den*tolerance.numerator:
            out.append(tuple(map(sum, zip(*(z for _, _, _, z in cell)))))
            if loss*low > den*high:
                high, low = loss, den
            continue
        left, right = [], []
        a = b = 0
        for item in cell:
            h, w, v, _ = item
            if h*unit < pivot*w:
                a += v[0]
                b += v[1]
                left.append(item)
            else:
                right.append(item)
        if right:
            blocks.append((right, x-a, y-b, X-2*a, Y-2*b, 2*pivot+1, unit*2))
        if left:
            blocks.append((left, a, b, X, Y, 2*pivot-1, unit*2))
    return out, 1+Q(high, low)


def _compress(rows, tolerance):
    rows = [x for x in rows if any(x)]
    if len(rows) < 2:
        return rows, Q(1)
    coords, unit = _basis(rows)
    rank = len(coords[0])
    if rank == 1:
        return [tuple(sum(a if v[0] > 0 else -a for a, v in zip(col, coords))
                      for col in zip(*rows))], Q(1)
    pieces = []
    for v, x in zip(coords, rows):
        j = max(range(rank), key=lambda i: abs(v[i]))
        w = abs(v[j])
        if v[j] < 0:
            v = tuple(-a for a in v)
            x = tuple(-a for a in x)
        pieces.append((j, w, v, x))
    if rank == 2:
        return _planar(pieces, tolerance)
    bins = 1
    while True:
        groups = {}
        for j, w, v, x in pieces:
            key = j, tuple((a*bins+w//2)//w for a in v)
            groups.setdefault(key, []).append((w, v, x))
        out = [tuple(map(sum, zip(*(x for w, v, x in cell)))) for cell in groups.values()]
        if len(out) == len(rows):
            return rows, Q(1)
        precision = 1+int(8*len(groups)/tolerance)
        loss = 0
        for cell in groups.values():
            if len(cell) <= 1:
                continue
            weight = sum(w for w, v, x in cell)
            total = list(map(sum, zip(*(v for w, v, x in cell))))
            rem = sum(abs(a*weight-b*w) for w, v, x in cell
                      for a, b in zip(v, total))
            # Round up in the common unit. Avoid an ever growing lcm.
            if rem:
                loss += (rem*precision+weight-1)//weight
        factor = Q(unit*precision, unit*precision-loss) if loss < unit*precision else None
        if factor is not None and factor <= 1+tolerance:
            return out, factor
        bins *= 2


class WordLaw:
    """Finite signed matrix product, with certified absolute sum and draws.

    The signed amplitude is initial @ M[0,a0] @ ... @ M[n-1,an-1] @ final.
    'epsilon' controls the relative interval and mean proposals. It never
    changes the target of sample(). Integers or rational strings recommended.
    """

    def __init__(self, initial, layers, final, *, epsilon="1/10", max_rows=50000):
        self.epsilon = eps = Q(epsilon)
        self.layers = []
        (self.initial,), den = _clear([initial])
        d = len(self.initial)
        if not d or not 0 < eps <= 1 or type(max_rows) is not int or max_rows < 1:
            raise ValueError("Check initial dimension, row budget and epsilon")
        for layer in layers:
            blocks = [list(block) for block in layer]
            if not blocks or any(len(block) != d for block in blocks):
                raise ValueError("Need one or more matrices with matching input width")
            flat, scale = _clear(chain.from_iterable(blocks))
            out = len(flat[0])
            if not out or any(len(row) != out for row in flat):
                raise ValueError("Inconsistent output width")
            self.layers.append([flat[i:i+d] for i in range(0, len(flat), d)])
            den *= scale
            d = out
        (end,), scale = _clear([final])
        if len(end) != d:
            raise ValueError("Mismatched final width")
        self.denominator = den*scale
        n = len(self.layers)
        rows = [end]
        self.suffix = [None]*n+[rows]
        self.factors = [Q(1)]*n
        for t in range(n-1, -1, -1):
            if len(self.layers[t])*len(rows) > max_rows:
                raise MemoryError("Suffix budget exceeded. Increase epsilon or max_rows.")
            raw = [tuple(_dot(row, r) for row in mat)
                   for mat in self.layers[t] for r in rows]
            rows, self.factors[t] = _compress(raw, eps/(2*n))
            self.suffix[t] = rows
        self.factor = prod(self.factors, start=Q(1))
        self.lower = Q(_value(rows, self.initial), self.denominator)
        self.upper = self.lower*self.factor
        self.sizes = tuple(map(len, self.suffix))

    def amplitude(self, word):
        """Evaluate a signed word on the uncompressed input."""
        if len(word) != len(self.layers):
            raise ValueError("Wrong word length")
        x = self.initial
        for i, layer in zip(word, self.layers):
            if type(i) is not int or not 0 <= i < len(layer):
                raise ValueError("Invalid symbol")
            x = tuple(_dot(col, x) for col in zip(*layer[i]))
        return Q(_dot(x, self.suffix[-1][0]), self.denominator)

    def sample(self, count=1, seed=None):
        """Independent words drawn in proportion to absolute amplitude.

        Pass an integer seed or a random.Random instance. Uses integer
        categorical draws and a single rational rejection coin per word.
        """
        if self.lower <= 0 or type(count) is not int or count < 1:
            raise ValueError("Positive absolute sum and positive count required")
        rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        result = []
        attempts = 0
        while len(result) < count:
            x = self.initial
            acc = 1/self.factor
            word = []
            attempts += 1
            for t, layer in enumerate(self.layers):
                y = [tuple(_dot(col, x) for col in zip(*mat)) for mat in layer]
                mass = [_value(self.suffix[t+1], row) for row in y]
                total = sum(mass)
                acc *= Q(total, _value(self.suffix[t], x))
                coin = rng.randrange(total)
                for i, w in enumerate(mass):
                    if coin < w:
                        word.append(i)
                        x = y[i]
                        break
                    coin -= w
            if not 0 < acc <= 1:
                raise ArithmeticError("Invalid proposal certificate")
            if rng.randrange(acc.denominator) < acc.numerator:
                result.append(tuple(word))
        return result, attempts

    def disagreement(self, count=1, seed=None):
        """Sample the two residual laws independently, given a signed difference.

        Requires zero signed total and positive absolute sum. For P-Q this
        is the joint law conditional on disagreement in the maximal coupling
        with independent residuals. Returns pairs (positive, negative).
        """
        if type(count) is not int or count < 1 or not self.lower:
            raise ValueError("Use a nonzero difference and positive count")
        x = self.initial
        for layer in self.layers:
            x = tuple(map(sum, zip(*(tuple(_dot(col, x) for col in zip(*mat))
                                     for mat in layer))))
        if _dot(x, self.suffix[-1][0]):
            raise ValueError("The signed total must vanish")
        rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        pos, neg = [], []
        while min(len(pos), len(neg)) < count:
            (w,), _ = self.sample(1, rng)
            (pos if self.amplitude(w) > 0 else neg).append(w)
        return list(zip(pos[:count], neg[:count]))

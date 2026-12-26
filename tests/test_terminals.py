import unittest
import numpy as np
from examples.census import trees, encode
from linkage_lab import terminals


def data(edges, sensors, different=False):
    n = len(edges)+1
    A = np.diag([n + (i*5 if different else 0) for i in range(n)]).astype(object)
    for i, j in edges:
        A[i, j] = A[j, i] = -1
    moments = []
    P = np.eye(n, dtype=object)
    for _ in range(2*n):
        moments.append(P[np.ix_(sensors, sensors)].tolist())
        P = A@P
    return dict(moments=moments, n=n)


def path(b, h, different=False):
    edges = [(i, i+1) for i in range(b)]
    if h:
        edges += [(1, b+1)] + [(i, i+1) for i in range(b+1, b+h)]
    return data(edges, [0, b], different)


class Terminal(unittest.TestCase):
    def test_path(self):
        for h in range(4):
            for b in range(2, 10):
                r = terminals(**path(b, h))
                self.assertEqual(r['stem_size'], h)
                self.assertEqual(len(r['solutions']), 1+(b-2)//(h+1))
                r = terminals(**path(b, h, True))
                self.assertEqual(len(r['solutions']), 1 if h else b-1)

    def test_branch(self):
        # Three terminal paths. An unseen stem can cross the branching vertex.
        edges = [(i, i+1) for i in range(6)] + [(3, 7), (1, 8)]
        r = terminals(**data(edges, [0, 6, 7]))
        self.assertEqual(len(r["solutions"]), 3)
        # A branch splitting the first segment prevents that crossing.
        edges.append((2, 9))
        r = terminals(**data(edges, [0, 6, 7, 9]))
        self.assertEqual(len(r["solutions"]), 1)

    def test_all(self):
        count = 0
        for n in range(1, 9):
            for t in trees(n):
                p = encode(t)
                a = [(i, j-1) for i, j in enumerate(p) if j]
                s = [i for i in range(n) if i+1 not in p]
                r = terminals(**data(a, s, True))
                self.assertEqual(len(r['solutions']), 1 if r['stem_size'] else max(1,n-len(s)))
                count += 1
        self.assertEqual(count, 200)

    def test_bad(self):
        x = path(4, 1)
        x["moments"][-1][0][0] += 1
        with self.assertRaises(ValueError):
            terminals(**x)

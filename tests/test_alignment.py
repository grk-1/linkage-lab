"""Check simultaneous ranks against materialized flattenings and crossed splits."""
from fractions import Fraction as Q
from itertools import product
import random
import unittest
import numpy as np

import linkage_lab as ll


def rank(A):
    a = [list(map(Q, row)) for row in A]
    i = 0
    for j in range(len(a[0])):
        p = next((z for z in range(i, len(a)) if a[z][j]), None)
        if p is not None:
            a[p], a[i] = a[i], a[p]
            for z in range(i+1, len(a)):
                b = a[z][j]/a[i][j]
                a[z] = [c-b*d for c, d in zip(a[z], a[i])]
            i += 1
    return i


class Alignment(unittest.TestCase):
    def test_true_ranks(self):
        rng = random.Random(37)
        n = 6
        def model():
            order = list(range(n))
            rng.shuffle(order)
            def op():
                return [[Q(rng.randint(-2, 2), rng.randint(1, 4)) for _ in range(2)]
                        for _ in range(2)]
            joins = []
            for j in range(n-1):
                joins.append((order.pop(0), order.pop(0), [op(), op()]))
                order.append(n+j)
            return [op() for _ in range(n)], joins, [1, 2]
        trees = [model(), model()]
        original = [ll.TensorLaw(*m) for m in trees]
        for hierarchy in (None, [(0, 1), (2, 6), (3, 7), (4, 8), (5, 9)]):
            obj = ll.align_trees(trees, hierarchy, coefficients=[2, -3])
            sets = [[i] for i in range(n)]
            for a, b in obj.hierarchy:
                sets.append(sets[a]+sets[b])
            arrays = [np.array([m.amplitude(w) for w in product([0, 1], repeat=n)],
                               dtype=object).reshape([2]*n) for m in original]
            for S, r in zip(sets, obj.ranks):
                axes = S+sorted(set(range(n))-set(S))
                flat = np.hstack([x.transpose(axes).reshape(2**len(S), -1) for x in arrays])
                self.assertEqual(r, rank(flat))
            for w in product([0, 1], repeat=n):
                self.assertEqual(obj.amplitude(w), 2*arrays[0][w]-3*arrays[1][w])
            for query, x in zip(obj.readouts, arrays):
                lo, hi = obj.bounds(query)
                self.assertTrue(lo <= abs(x).sum() <= hi)
        with self.assertRaises(ValueError):
            ll.align_trees(trees, max_rank=1)

    def test_incompatible_and_zero(self):
        zero = ([[[0], [0]]], [], [1])
        other = ([[[2], [-1]]], [], [3])
        obj = ll.align_trees([zero, zero])
        self.assertEqual(obj.ranks, (0,))
        self.assertEqual(obj.upper, 0)
        self.assertEqual(ll.align_trees([zero, other]).amplitude((0,)), -6)
        with self.assertRaises(ValueError):
            ll.align_trees([other, ([[[1]]], [], [1])])

    def test_crossed_pairs(self):
        from itertools import permutations
        a = [[[Q(2, 3), Q(1, 3)], [Q(1, 3), Q(2, 3)]]]*4
        def m(u):
            i, j, k, h = u
            pair = [[[Q(1, 2), 0], [0, Q(1, 2)]]]
            return a, [(i, j, pair), (k, h, pair), (4, 5, [[[1]]])], [1]
        base = m(range(4))
        left = ll.TensorLaw(*base)
        for u in permutations(range(4)):
            law = ll.align_trees([base, m(u)])
            right = ll.TensorLaw(*m(u))
            z = sum(abs(left.amplitude(w)-right.amplitude(w))
                    for w in product([0, 1], repeat=4))
            self.assertTrue(law.lower <= z <= law.upper)
            self.assertEqual(not law.lower, set(u[:2]) in ({0, 1}, {2, 3}))

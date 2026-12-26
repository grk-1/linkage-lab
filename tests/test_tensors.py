"""Reference checks for absolute sums, proposal probabilities and extreme scales."""
from fractions import Fraction as Q
from itertools import product
import random
import unittest
import numpy as np

import linkage_lab as ll


class TensorChecks(unittest.TestCase):
    def check_law(self, vectors, joins, readout, must_reduce=False):
        law = ll.TensorLaw(vectors, joins, readout, epsilon=1)
        ref, mass, norm = {}, Q(), Q()
        for word in product(*(range(len(a)) for a in vectors)):
            x = [np.array(v[a], dtype=object) for a, v in zip(word, vectors)]
            for l, r, t in joins:
                x.append(np.array([x[l] @ np.array(a, dtype=object) @ x[r]
                                   for a in t], dtype=object))
            f = Q(x[-1] @ np.asarray(readout, dtype=object))
            self.assertEqual(law.amplitude(word), f)
            ref[word] = abs(f)
            if not f:
                continue
            w, q, coin = law._proposal(lambda j, weights: word[j])
            self.assertEqual(w, word)
            self.assertEqual(q*coin*law.lower*law.proposal_factor, abs(f))
            self.assertTrue(0 < coin <= 1)
            mass += q
            norm += q*coin
        self.assertEqual(mass, 1)
        self.assertTrue(law.lower <= sum(ref.values()) <= law.upper)
        self.assertTrue(Q(1, 2) <= norm <= 1)
        self.assertLessEqual(law.proposal_factor, 2)
        if must_reduce:
            self.assertGreater(law.factor, 1)
        w, trials = law.sample(10, seed=71)
        self.assertTrue(all(ref[a] for a in w))
        self.assertGreaterEqual(trials, len(w))
        self.assertEqual(law.bounds(readout), (law.lower, law.upper))

    def test_residual_law(self):
        leaves = [[[7, 2], [3, 8]]]*4
        op = [[[12, 3], [1, 4]], [[2, 1], [4, 13]]]
        self.check_law(leaves, [(2*j, 2*j+1, op) for j in range(3)],
                       [Q(1, 10**40), -Q(1, 10**40)], must_reduce=True)

    def test_mixed_width_and_zero_rows(self):
        rng = random.Random(92)
        def array(r, c):
            return [[Q(rng.randint(-3, 3), rng.randint(1, 5)) for _ in range(c)]
                    for _ in range(r)]
        leaves = [array(2, h) for h in [2, 3, 2, 1, 3]]
        leaves[1].append([0, 0, 0])
        joins = [(l, r, [array(a, b) for _ in range(d)])
                 for l, r, a, b, d in [(0, 4, 2, 3, 2), (1, 3, 3, 1, 3),
                                        (6, 2, 3, 2, 3), (5, 7, 2, 3, 2)]]
        self.check_law(leaves, joins, [2, -1])

    def test_zero_and_invalid(self):
        law = ll.TensorLaw([[[1, 1], [-1, -1]]], [], [2, -2])
        self.assertEqual(law.upper, 0)
        self.assertEqual(law.bounds([0, 5]), (10, 10))
        with self.assertRaises(ValueError):
            law.sample()
        leaves = [[[1], [2]]]*2
        for data in ([], [(1, 1, [[[1]]])], [(1, 0, [[[1, 1]]])]):
            with self.assertRaises(ValueError):
                ll.TensorLaw(leaves, data, [1])
        with self.assertRaises(MemoryError):
            ll.TensorLaw(leaves, [(0, 1, [[[2]]])], [1], max_rows=3)

    def test_deep_tree(self):
        n = 1200
        law = ll.TensorLaw([[[1], [-1]]]*n,
                           [(0 if not j else n+j-1, j+1, [[[1]]]) for j in range(n-1)],
                           [1])
        self.assertEqual(law.lower, 2**n)
        self.assertEqual(law.upper, 2**n)
        self.assertEqual(abs(law.amplitude(law.sample(1, 21)[0][0])), 1)

    def test_extreme_profile(self):
        a = ll.tree_profile([0, 1, 1], 10, [1.e308]*3)
        self.assertEqual(a["overlap"], 1.25)

    def test_shared_tables(self):
        m = ll.CartesianTree([0, 1, 1, 2, 3, 3], [1, 2, 3, 4, 5, 6])
        s = ll.BranchSampler(m, 4, root_mass=2)
        u, _ = s.draw(4, 37)
        a = np.eye(7)[1:]-np.eye(7)[m.parents]
        c = a @ np.diag(1/np.r_[2., m.m]) @ a.T
        for v in u:
            self.assertAlmostEqual(s.logdet(v), np.linalg.slogdet(c*(v@v.T))[1], places=10)


    def test_extremal_factor_in_the_plane(self):
        from linkage_lab.words import _compress, _value
        rng = random.Random(477)
        for n in [9, 47, 117, 1200]:
            x = [(rng.randint(-20, 20), rng.randint(-20, 20)) for _ in range(n)]
            for tol in [Q(1, 2), Q(1, 7), Q(1, 200), Q(1, 10**6)]:
                y, k = _compress(x, tol)
                worst = max(Q(_value(x, (b, -a)), _value(y, (b, -a))) for a, b in y)
                self.assertEqual(k, worst)
                self.assertLessEqual(worst, 1+tol)

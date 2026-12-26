from fractions import Fraction as Q
from itertools import product
import unittest
from linkage_lab import PowerLaw, TensorLaw, align_trees


def sample_tree(pair):
    leaves = [[[1, 2], ["-1/3", 1], [0, 2]], [[2, 1], [1, 1]], [[1, 0], [2, -2]]]
    T = [[[1, 0], [2, 3]], [[0, 1], [1, -1]]]
    return leaves, [(*pair, T), (3, 3-sum(pair), T)], [-1, "1/7"]


class Powers(unittest.TestCase):
    def test_all_small_powers_with_evidence(self):
        tree = sample_tree((0, 2))
        f = TensorLaw(*tree)
        for p in range(1, 9):
            for evidence in [{}, {1: 0}]:
                g = PowerLaw(*tree, p, evidence=evidence)
                table = {w: abs(f.amplitude(w))**p for w in product(range(3), range(2), range(2))
                         if not evidence or w[1] == 0}
                z = sum(table.values())
                self.assertTrue(g.lower <= z <= g.upper <= g.lower*Q(11, 10))
                draws, tries = g.sample(19, 335)
                self.assertTrue(all(table[w] for w in draws))
                if p % 2 == 0:
                    self.assertEqual(tries, 19)
                    self.assertEqual(g.upper, z)
                    for i, row in enumerate(g.marginals()):
                        for j, t in enumerate(row):
                            self.assertEqual(t, sum(m for w, m in table.items() if w[i] == j)/z)

    def test_common_rank_hierarchy(self):
        a, b = sample_tree((1, 2)), sample_tree((2, 0))
        u, v = TensorLaw(*a), TensorLaw(*b)
        g = align_trees([a, b], power=4)
        z = sum((u.amplitude(w)-v.amplitude(w))**4 for w in
                product(range(3), range(2), range(2)))
        self.assertEqual(g.lower, z)

    def test_skinny_high_rank_and_zero(self):
        z = PowerLaw([[[1, 0], [1, 1]]], [], [0, 1], evidence={0: 0})
        self.assertEqual(z.lower, 0)
        with self.assertRaises(ValueError):
            z.sample()
        with self.assertRaises(MemoryError):
            PowerLaw(*sample_tree((0, 1)), 5, max_width=2)

    def test_conditional_draws(self):
        g = PowerLaw(*sample_tree((1, 0)))
        sample = g.sample(3000, 121)[0]
        for i, row in enumerate(g.marginals()):
            for j, p in enumerate(row):
                self.assertLess(abs(sum(w[i] == j for w in sample)/len(sample)-float(p)), .035)

from fractions import Fraction as Q
import unittest
import numpy as np

from linkage_lab import DirectionalReadings


class RealReadings(unittest.TestCase):
    def test_generic_count(self):
        rng = np.random.default_rng(12076)
        for n, p in [(1, 1), (6, 1), (5, 3), (6, 5), (8, 8), (12, 4)]:
            B = rng.integers(1, 39, (n, p)).astype(object)
            B = np.column_stack((B, B[:, 0]+2*B[:, -1]))
            # Upper and lower band edge modes both present for n > 1.
            def x(s):
                return B/np.array([Q(i)+s for i in range(n)], dtype=object)[:, None]
            data, h = [], []
            for i in range(2*n-p+1):
                t = Q(i+1, 3)
                v = rng.integers(-41, 42, p+1).astype(object)
                if not (B@v).any():
                    v[0] += 1
                u = x(t*t+1)@v
                h.append(u@u)
                data.append((t, v, B.T@u))
            before = DirectionalReadings(B.T@B, (0, max(1, n-1)), data[:-1])
            self.assertEqual(before.kernel.shape[1], 0)
            self.assertFalse(before.identified)
            f = DirectionalReadings(B.T@B, (0, max(1, n-1)), data)
            self.assertEqual(f.kernel.shape[1], 1)
            self.assertEqual(f.slopes, tuple(h))
            self.assertTrue(f.identified)
            self.assertTrue(np.array_equal(f.fit.soft(81), B.T@x(Q(81))))

    def test_partial_repeated_and_null(self):
        f = DirectionalReadings([[1, 0], [0, 1]], (1, 4),
                                [(1, [1, 0], ["1/3", 0]), (2, [0, 1], [0, "1/7"]),
                                 (3, [1, 0], ["1/11", 0])])
        self.assertEqual(f.slopes, (Q(1, 9), None, Q(1, 121)))
        self.assertFalse(f.identified)
        f = DirectionalReadings([[0]], (0, 1), [(2, [1], [0])])
        self.assertTrue(f.identified)
        self.assertEqual(f.slopes, (0,))
        for t in [0, -1, 1.5]:
            with self.assertRaises(ValueError):
                DirectionalReadings([[1]], (0, 3), [(t, [1], [0])])
        with self.assertRaises(ValueError):
            DirectionalReadings([[1]], (0, 3), [(2, [1], [0])]*2)
        with self.assertRaises(ValueError):
            DirectionalReadings([[1]], (0, 3), [(2, [1], [-1])])
        with self.assertRaises(ValueError):
            DirectionalReadings([[0]], (0, 3), [(2, [1], [1])])


    def test_polygon_and_witness(self):
        from linkage_lab import DesignAudit
        from linkage_lab.directional import _polygon
        self.assertTrue(_polygon([Q(1), Q(4), Q(9)]))
        self.assertFalse(_polygon([Q(1), Q(4), 9+Q(1, 10**90)]))
        self.assertTrue(_polygon([Q(1), Q(4), 9-Q(1, 10**90)]))
        for g, ok in [([1, -1, -1, 1], True), ([1, -2, 1, 0], False)]:
            data = []
            for i, (z, u) in enumerate(zip(g, [1, 0, 0, -1]), 1):
                t = -(3+i)*z
                data.append((i, [(3+i)*t+z, (3+i)*u], [t, u], t*t+u*u+z*z))
            f = DesignAudit([[1, 0], [0, 1]], (0, 6), data)
            self.assertEqual(f.polygon_identifies(), ok)
            self.assertFalse(f.certifies_ambiguity([0]*4))
            self.assertFalse(f.certifies_ambiguity([1]*4))
            self.assertEqual(f.certifies_ambiguity([Q(3, 4), -1, Q(19, 50), 0]), not ok)

from fractions import Fraction as Q
from importlib.util import find_spec
from itertools import product
import json
import unittest
import numpy as np

from linkage_lab import PortRegion, ProbeBounds, port_bounds


def exact_solve(A, B):
    """Independent Gauss-Jordan reference."""
    n = len(A)
    z = np.column_stack((A, B)).astype(object)*Q(1)
    for i in range(n):
        z[i] /= z[i, i]
        for j in range(n):
            if i != j:
                z[j] -= z[j, i]*z[i]
    return z[:, n:]


def solve(A, B, s):
    return exact_solve(A+s*np.eye(len(A), dtype=object), B)


def rand_case(n, p, seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(-2, 3, (n, n)).astype(object)
    A = W.T@W+np.eye(n, dtype=object)
    B = rng.integers(-2, 3, (n, p)).astype(object)
    return A, B, (0, 4*n*n+2)


class Bounds(unittest.TestCase):
    def test_adaptive_and_inverse(self):
        for n, p in [(4, 1), (9, 3), (11, 2), (5, 6)]:
            A, B, band = rand_case(n, p, 333)
            record = []
            for step in range(n+1):
                f = ProbeBounds(B.T@B, band, record)
                self.assertEqual(f.solved_rank, step)
                self.assertEqual(f.identified, step == n)
                s = (step+2)**2
                k = f.next_channel(s)
                if step == n:
                    self.assertIsNone(k)
                    self.assertTrue(np.array_equal(f.stiff(371), B.T@solve(A, B, 371)))
                    continue
                x = solve(A, B, s)[:, k]
                v = np.eye(p, dtype=object)[k]
                record.append((s, v, B.T@x, x@x))

    def test_nonproportional_target_and_replay(self):
        A, B, band = rand_case(9, 4, 989)
        B[:, 3] = B[:, 2]+2*B[:, 1]
        data = []
        for i in range(4):
            v = [1, i, -2, 3]
            x = solve(A, B, 2*i+1)@v
            data.append((2*i+1, v, B.T@x, x@x))
        f = ProbeBounds(B.T@B, band, data)
        lo, hi = f.bounds(2)
        self.assertEqual(f.width_rank, 3)
        w = (hi-lo)[0]
        target = lo+np.outer(w, w)/w[0]
        for t in [lo, target, hi, B.T@solve(A, B, 2)]:
            model = f.witness(2, t)
            G, J, L = model.metric, model.stiffness, model.loads
            self.assertTrue(np.array_equal(L.T@exact_solve(J+2*G, L), t))
            for s, v, y, h in data:
                u = exact_solve(J+s*G, L)@v
                self.assertTrue(np.array_equal(L.T@u, y))
                self.assertEqual(u@G@u, h)
        with self.assertRaises(ValueError):
            f.witness(2, hi+np.eye(4, dtype=object))

    def test_slope_free_and_sign_switch(self):
        A, B, band = rand_case(8, 2, 41)
        shifts = [1, 3, 11, 19, 27, 39, 54, 100]
        readings = [B.T@solve(A, B, s) for s in shifts]
        for j in range(0, 9, 2):
            f = ProbeBounds.from_values(B.T@B, band, shifts[:j], readings[:j])
            self.assertEqual(f.identified, j == 8)
            for s in [2, 4, 17, 202]:
                target = B.T@solve(A, B, s)
                g = f.witness(s, target)
                self.assertTrue(np.array_equal(g(s), target))
                for x, t in zip(shifts[:j], readings):
                    self.assertTrue(np.array_equal(g(x), t))

    def test_band_edges_and_duplicate_outputs(self):
        for a, b in [(1, 8), (0, 12)]:
            for t, v in product((a, b), (1, 3)):
                x = Q(v, 1+t)
                f = ProbeBounds([[1]], (a, b), [(1, [v], [x], x*x)])
                self.assertTrue(f.identified)
        f = ProbeBounds([[0]], (0, 1))
        self.assertEqual(f.order, 0)
        self.assertTrue(f.identified)
        self.assertEqual(f.soft(2)[0, 0], 0)
        # A direction known only through its first and second moments.
        f = ProbeBounds([[2]], (1, 3), [(1, [1], ["3/4"], "5/16")])
        self.assertEqual((f.solved_rank, f.order, f.width_rank), (1, 2, 0))

    def test_malformed(self):
        for record in [[(2, [1], [1], 0)], [(1, [1], [1], 1)]*2,
                       [(1, [1], [1], 3)], [(2, [0], [1], 1)]]:
            with self.assertRaises(ValueError):
                ProbeBounds([[1]], (1, 2), record)
        for M in [[[1, 1], [2, 3]], [[1, 1], [1, 0]], [[1.]], [[]]]:
            with self.assertRaises(ValueError):
                ProbeBounds(M, (0, 2))
        with self.assertRaises(ValueError):
            ProbeBounds.from_values([[1]], (0, 1), [1], [[[2]]])
        with self.assertRaises(ValueError):
            ProbeBounds([[1]], (0, 1)).bounds(0)
        with self.assertRaises(ValueError):
            ProbeBounds.from_values([[1]], (0, 1), [1, 3], [[[1]], [[2]]])

    def test_json(self):
        info = port_bounds([[1]], (0, 10), [], 1, [["1/3"]])
        self.assertEqual(info["stiffness"], [["2"]])
        self.assertEqual(json.loads(json.dumps(info))["width_rank"], 1)

    def test_replay_without_optimizer(self):
        region = PortRegion([[1]], (0, 9), [1], [[1]], [(0, 1, 0, "1/2")])
        proof = dict(equations=[[0], [0]], normalization=[[0]], prices=[1], allowance=0)
        self.assertEqual(region.verify([(0, 1, 1)], proof), Q(1, 2))
        with self.assertRaises(ValueError):
            region.verify([(0, 1, 2)], proof)
        with self.assertRaises(ValueError):
            PortRegion([[1]], (0, 1), [1], [[1]], [(0, 2, 0, 1)])

    @unittest.skipUnless(find_spec("cvxpy"), "optional conic solver")
    def test_sdp_against_two_sharp_scalar_measures(self):
        # delta_2 and (8 delta_1 + 7 delta_6)/15 have identical value at 1.
        g = PortRegion([[1]], (1, 6), [1, 2], [[1], [1]], [(0, 2, "1/3", "1/3")])
        for sign, best in [(1, Q(1, 4)), (-1, -Q(17, 72))]:
            terms = [(1, 2, sign)]
            b, proof = g.bound(terms)
            self.assertEqual(g.verify(terms, json.loads(json.dumps(proof))), b)
            self.assertTrue(best <= b < best+Q(1, 1000000))

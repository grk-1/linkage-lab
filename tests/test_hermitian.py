"""Rational complex moments from signed modal loads, including deficient ports."""
from fractions import Fraction as Q
import unittest
import numpy as np
from linkage_lab import HermitianProbes


class Hermitian(unittest.TestCase):
    def test_interior_and_rank_deficient_ports(self):
        rng = np.random.default_rng(52)
        for n in (1, 4, 9):
            a, b = (rng.integers(1, 7, (n, 3)).astype(object) for _ in range(2))
            a[:, 2], b[:, 2] = -b[:, 1], a[:, 1]
            M, N = a.T@a+b.T@b, a.T@b-b.T@a
            def truth(z):
                t, u = z
                x = np.zeros_like(a)
                y = np.zeros_like(b)
                for i in range(n):
                    r = 1+i+t
                    h = Q(1, r*r+u*u)
                    x[i] = (r*a[i]+u*b[i])*h
                    y[i] = (r*b[i]-u*a[i])*h
                return a.T@x+b.T@y, a.T@y-b.T@x

            record = []
            for i in range(n+1):
                f = HermitianProbes(M, (0, n+1), record, imaginary=N)
                z = (-i, 1+i)
                j = f.next_channel(z)
                self.assertEqual(f.identified, n == i)
                self.assertEqual(f.solved_rank, i)
                if i == n:
                    self.assertIsNone(j)
                    self.assertTrue(np.array_equal(f.response((2, 91)), truth((2, 91))))
                    break
                r, u = truth(z)
                v = [int(k == j) for k in range(3)]
                # Non-real excitation i times a coordinate vector.
                record.append((z, ([0]*3, v), (-u[:, j], r[:, j])))
                test = HermitianProbes(M, (0, n+1), record, imaginary=N)
                for high in (True, False):
                    y = test.response(z, high_stiffness=high)
                    self.assertTrue(np.array_equal(y[0][:, j], r[:, j]))
                    self.assertTrue(np.array_equal(y[1][:, j], u[:, j]))

    def test_frequency_and_band(self):
        f = HermitianProbes([[1]], (0, 5), [((0, 1), ([1], [0]), ([0], [-1]))])
        self.assertTrue(f.identified)
        self.assertEqual(f.response((0, 3))[1].item(), Q(-1, 3))
        with self.assertRaises(ValueError):
            f.response((1, 0))
        with self.assertRaises(ValueError):
            HermitianProbes([[1]], (0, 5), [((0, 1), ([1], [0]), ([0], [1]))])
        with self.assertRaises(ValueError):
            HermitianProbes([[1]], (0, 5), imaginary=[[1]])
        with self.assertRaises(ValueError):
            f.next_channel((0, 1))

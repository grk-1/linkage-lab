"""Ambiguity at a single tip, and sharp two-end recovery with unknown size."""
from fractions import Fraction as Q
import random
import unittest

import numpy as np
import linkage_lab as ll


def tip(m, r, s):
    z = Q(0)
    for a, b in zip(reversed(m), reversed(r)):
        z = 1/(s*a+1/(b+z))
    return z


class Chains(unittest.TestCase):
    def test_longer_positive_competitor(self):
        for n in [1, 2, 3, 5, 9]:
            m = [Q(i+1, 2) for i in range(n)]
            r = [Q(2+i%4, i+1) for i in range(n)]
            for known in (True, False):
                s = [Q(i, 3) for i in range(2*n-int(known))]
                x, y = ll.longer_path(m, r, s, keep_end_mass=known)
                self.assertEqual(len(x), n+1)
                self.assertGreater(min(x+y), 0)
                if known:
                    self.assertEqual(x[0], m[0])
                for a in s:
                    self.assertEqual(tip(m, r, a), tip(x, y, a))
                self.assertNotEqual(tip(m, r, 101), tip(x, y, 101))
                with self.assertRaises(ValueError):
                    ll.longer_path(m, r, s+[101], keep_end_mass=known)

    def test_two_end_channels(self):
        rng = random.Random(542)
        for n in range(2, 19):
            m = [Q(rng.randrange(1, 9), rng.randrange(1, 7)) for i in range(n)]
            r = [Q(rng.randrange(1, 9), rng.randrange(1, 7)) for i in range(n)]
            s = [Q(i+2, 7) for i in range(max(n-1, 2))]
            rng.shuffle(s)
            z = ll.path_readings(m, r, s)
            M = np.diag(np.asarray(m, float)**-.5)
            B = np.eye(n)-np.eye(n, k=-1)
            A = M@B.T@np.diag(1/np.asarray(r, float))@B@M
            for a, row in zip(s, z):
                R = np.linalg.inv(A+float(a)*np.eye(n))
                np.testing.assert_allclose([R[0, 0], R[-1, -1], R[0, -1]**2],
                                           list(map(float, row)), rtol=1.e-10, atol=0)
            fit = ll.recover_path(s, z, theta=3)
            self.assertEqual(list(map(Q, fit["masses"])), [t/m[0] for t in m])
            self.assertEqual(list(map(Q, fit["squared_lengths"])), [t*m[0]*3 for t in r])
            raw = ll.sweep(list(range(n)), [0]+s[1:], m, r)
            self.assertEqual(ll.recover_sweep(**raw), ll.recover_path(s, z))

    def test_detect_length_and_bad_channels(self):
        for n in range(3, 10):
            s = list(range(n-1))
            z = ll.path_readings([1]*(n+1), [1]*(n+1), s)
            with self.assertRaises(ValueError):
                ll.recover_path(s, z)
            z = ll.path_readings([1]*n, [1]*n, s+[100])
            z[-1] = (1, 1, Q(2, 3))
            with self.assertRaises(ValueError):
                ll.recover_path(s+[100], z)

    def test_odd_projection_residual(self):
        for r in [2, 3, 4]:
            for gap in [0, 1, 2, 5]:
                n = 2*r+gap
                A = 3*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1)
                Z = np.eye(n)[:, [0, -1]]
                P = np.eye(n)
                for h in range(2*r-1):
                    P = P@(A+h*np.eye(n)/10)
                V = np.hstack([np.linalg.matrix_power(A, j)@Z for j in range(r)])
                U = np.linalg.matrix_power(A, r)@Z
                E = U-V@np.linalg.solve(V.T@np.linalg.solve(P, V), V.T@np.linalg.solve(P, U))
                val = E.T@np.linalg.solve(P, E)
                if gap:
                    self.assertAlmostEqual(val[0, 1], np.linalg.inv(P[r:-r, r:-r])[0, -1], places=10)
                    self.assertGreater(val[0, 1], 0)
                else:
                    self.assertLess(abs(val[0, 1]), 1.e-15)

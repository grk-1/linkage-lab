from dataclasses import replace
from fractions import Fraction as Q
from importlib.util import find_spec
import unittest
import numpy as np
from linkage_lab import SpectralRecovery, relative_radius


class Recovery(unittest.TestCase):
    def test_interpolation(self):
        p = SpectralRecovery.resolvent([(0, 9)], [1, 4], 2)
        v = p.solve("0.000001")
        radius = relative_radius((0, 9), [1, 4], [2])[0]
        self.assertTrue(float(v.lower) <= radius <= float(v.upper))
        self.assertTrue(p.verify(v))
        self.assertFalse(p.verify(replace(v, lower=v.lower/2)))
        self.assertFalse(p.verify(replace(v, weights=(1, 1, 1))))
        self.assertFalse(p.verify(replace(v, atoms=v.atoms[:-1])))
        self.assertLessEqual(len(v.atoms), 7)
        for a in range(10):
            y = v.apply([1, Q(1, 1+a), Q(1, 4+a)])
            self.assertLessEqual(abs((2+a)*y-1), v.upper)

    def test_noise(self):
        p = SpectralRecovery.resolvent([(0, 3), (9, 12)], [1, 7], 2,
                                         relative=[".05", ".01"])
        v = p.solve()
        self.assertTrue(p.verify(v))
        for a in (0, 2, 9, 11):
            for i in (-1, 1):
                for j in (-1, 1):
                    x = v.apply([1, Q(20+i, 20*(a+1)), Q(100+j, 100*(a+7))])
                    self.assertLessEqual(abs(1-(a+2)*x), v.upper)
        for e in [0, Q(1, 20), 1, 2]:
            p = SpectralRecovery([(2, 8)], [[2]], errors=[[2*e]])
            self.assertEqual(p.solve().lower, min(e, 1))

    def test_mass(self):
        p = SpectralRecovery.resolvent([(0, 8)], [1, 2], None, mass=False)
        v = p.solve("1e-5")
        r = np.prod(np.tanh(.25*np.log1p(8/np.array([1., 2.]))))
        self.assertTrue(float(v.lower) <= 2*r/(1+r*r) <= float(v.upper))

    def test_invalid(self):
        for fn in (lambda: SpectralRecovery([(0,1)], [[-1,1]], errors=[[-1]]),
                   lambda: SpectralRecovery([(0,1)], [[1]], denominator=[1,-5,5]),
                   lambda: SpectralRecovery.resolvent([(0,8)], [0], 10),
                   lambda: SpectralRecovery.resolvent([(0,8)], [1], 10, relative=[.001])):
            with self.assertRaises(ValueError):
                fn()
        with self.assertRaises(ArithmeticError):
            SpectralRecovery([(0,1)], [[1], [0,1]]).solve(pivots=1)

    @unittest.skipUnless(find_spec("scipy"), "optional LP check")
    def test_external_lp(self):
        from scipy.optimize import linprog
        # Different formulation. Maximize separation of two positive measures
        # on a finite spectrum with overlapping measurement intervals.
        rng = np.random.default_rng(1007)
        for _ in range(18):
            inputs = rng.integers(-3,4,(5,6))
            budgets = rng.integers(0, 4, 5)
            nodes = np.arange(8)
            s = SpectralRecovery([(int(i), int(i)) for i in nodes], inputs,
                                 errors=[[Q(int(i), 8)] for i in budgets])
            r = s.solve()
            F = inputs @ np.vander(nodes, 6, increasing=True).T
            T = np.block([[F,-F],[-F,F]])-np.tile(budgets,2)[:,None]/8
            z = np.repeat([-1., 1.], 8)
            res = linprog(z, A_ub=T, b_ub=np.zeros(10), A_eq=np.ones((1,16)), b_eq=[1.])
            self.assertTrue(res.success)
            self.assertAlmostEqual(float(r.lower),-res.fun,6)

from itertools import product
from math import exp, prod
import unittest

import numpy as np

from linkage_lab import CartesianTree, VolumeSampler, Pinned, chain_cosines, chain_directions


def dense(tree, r):
    d = np.eye(tree.n)
    for v, p in enumerate(tree.parents):
        if p:
            d[v, p-1] = -1
    return np.concatenate([row[:, None]*d for row in r.T], axis=1)


class Mechanics(unittest.TestCase):
    def test_oblique_solver_and_determinant(self):
        rng = np.random.default_rng(3)
        for p in [[0], [4, 4, 2, 0, 0, 5, 1], [0]+[1]*60,
                  [i//3 for i in range(1, 99)]]+[list(range(n)) for n in range(2, 24)]:
            n = len(p)
            t = CartesianTree(p, rng.uniform(.2, 1., n))
            for k in (2, 3, 5):
                r, delta, v = rng.normal(size=(3, n, k))
                a = r+.001*delta
                b = rng.normal(size=n)
                y, val = t.project(v, r, b, along=a)
                g = dense(t, r)
                z = dense(t, a).T/np.tile(t.m, k)[:, None]
                q = g@z
                true = v.T.ravel()-z@np.linalg.solve(q, g@v.T.ravel()-b)
                np.testing.assert_allclose(y.T.ravel(), true, atol=2.e-11)
                self.assertAlmostEqual(np.linalg.slogdet(q)[1], val, places=10)

    def test_gram_reversibility_and_field(self):
        rng = np.random.default_rng(304)
        for p in ([0, 1, 1, 3, 3, 2, 2], list(range(15)), [0, 0, 1, 2]):
            n = len(p)
            t = CartesianTree(p, np.linspace(.7, 1.1, n), np.linspace(1., 2., n), .3)
            g = Pinned(t.m, [(a, i) for i, a in enumerate(p, 1)], t.lengths, .3)
            r = rng.normal(size=(n, 3))
            x, v = t.state(r/np.linalg.norm(r, axis=1)[:, None], 50., rng)
            start = x, v
            h = .001
            G = g.validate(t.gram(x, v))
            for i in range(100):
                x, v = t.step(x, v, h, tol=2e-14)
                G = g.step(G, h)
            np.testing.assert_allclose(G, t.gram(x, v), rtol=3e-9, atol=5e-9)
            for i in range(100):
                x, v = t.step(x, v, -h, tol=2e-14)
            np.testing.assert_allclose([x, v], start, atol=3e-9)
        with self.assertRaises(ValueError):
            VolumeSampler(t, 3)

    def test_allocation_sum(self):
        rng = np.random.default_rng(4)
        for k in (2, 3, 5):
            for p in ([0, 1, 1, 2, 3, 1], [5, 4, 1, 0, 0, 2], [0]+[1]*8):
                n = len(p)
                t = CartesianTree(p, rng.uniform(.15, 3., n))
                selector = VolumeSampler(t, k)
                x = rng.normal(size=(n, k))
                u = x/np.linalg.norm(x, axis=1)[:, None]
                total, expected = 0., 0.
                probs = np.zeros((n, n+1))
                for owners in product(*[[i, v] if v else [i] for i, v in enumerate(p, 1)]):
                    val = mean = 1.
                    for v, mass in enumerate(t.m, 1):
                        group = u[np.array(owners) == v]
                        j = len(group)
                        if j > k:
                            val = mean = 0.
                            break
                        val *= np.linalg.det(group@group.T)/mass**j
                        mean *= prod(1-i/k for i in range(j))/mass**j
                    total += val
                    expected += mean
                    probs[np.arange(n), owners] += mean
                self.assertAlmostEqual(exp(selector.log_mean_det)/expected, 1., places=11)
                self.assertAlmostEqual(exp(t.project(0*u, u)[1])/total, 1., places=10)
                if k == 3:
                    freq = np.zeros_like(probs)
                    for _ in range(1700):
                        freq[np.arange(n), selector.allocation(rng)] += 1
                    np.testing.assert_allclose(freq/1700, probs/expected, atol=.058)

    def test_biased_and_intrinsic_laws(self):
        # Nearly weightless first mass in a pinned two-rod planar chain.
        # det C tends after normalization to sin^2, so mean cos^2 goes to
        # 1/4 under determinant bias and 1/3 for the intrinsic law.
        rng = np.random.default_rng(36)
        tree = CartesianTree([0, 1], [1.e-5, 1])
        s = VolumeSampler(tree, 2)
        values = [np.dot(*s.tilted(rng))**2 for _ in range(2500)]
        self.assertAlmostEqual(np.mean(values), .25, delta=.023)
        values = []
        for _ in range(1200):
            x, v, attempts = s.draw(1., rng)
            values.append(np.dot(*tree.differences(x))**2)
            self.assertLess(abs(tree.energy(x, v)-1), 1.e-12)
        self.assertAlmostEqual(np.mean(values), 1/3, delta=.04)

    def test_hub_and_forest(self):
        rng = np.random.default_rng(87)
        for n, k in ((32, 2), (100, 3)):
            t = CartesianTree([0]+[1]*(n-1), [1.e-4]+[1.]*(n-1))
            s = VolumeSampler(t, k)
            self.assertGreater(exp(s.log_acceptance_bound), .68)
            x, v, steps = s.draw(12., rng)
            self.assertAlmostEqual(t.energy(x, v), 12.)
            self.assertLess(np.max(np.abs(t.residual(x, v))), 3e-9)
        t = CartesianTree([0]*50)
        self.assertAlmostEqual(VolumeSampler(t, 2).propose(rng)[1], 1.)

    def test_chain_against_quadrature(self):
        # Independent product Gauss-Legendre integrals for a three-rod chain.
        w, a = np.polynomial.legendre.leggauss(64)
        for free in (False, True):
            m = np.array(([3.] if free else [])+[.4, 2., 1.])
            z = 1/m if free else np.r_[0., 1/m]
            d = z[1:]+z[:-1]
            beta = z[1:-1]**2/d[:-1]/d[1:]
            u, v = w[:, None]**2, w[None, :]**2
            mass = np.outer(a, a)*np.sqrt(1-beta[0]*u-beta[1]*v)
            cos, work = chain_cosines(m, 3, 50000, 102, free=free)
            self.assertEqual(sum(work["trials"][-1:])-work["rejected"][-1], len(cos))
            for target, obs in ((u, cos[:, 0]**2), (v, cos[:, 1]**2),
                                (u*v, np.prod(cos**2, axis=1))):
                self.assertAlmostEqual(np.sum(mass*target)/mass.sum(), obs.mean(), delta=.005)

    def test_padding_and_rotations(self):
        for k in (2, 3, 8):
            for n in (1, 2, 5, 8, 17, 68):
                c, _ = chain_cosines(np.ones(n), k, 9, 6)
                u, _ = chain_directions(np.ones(n), k, 9, 6)
                np.testing.assert_allclose(np.sum(u*u, axis=-1), 1., atol=1e-12)
                np.testing.assert_allclose(np.sum(u[:, 1:]*u[:, :-1], axis=-1), c, atol=1e-12)
        for x in ([], [-1], [0, 1]):
            with self.assertRaises(ValueError):
                chain_cosines(x, 2)


class Moments(unittest.TestCase):
    def test_second_moment_by_fourier_quadrature(self):
        from fractions import Fraction
        from linkage_lab import volume_bounds
        # Each direction has trigonometric degree at most four in D^2.
        # A product pentagon rule integrates exactly. Fix one overall angle.
        for p in ([0], [2, 0, 2], [0, 1, 2, 1, 3], [0, 0, 2, 3]):
            n = len(p)
            t = CartesianTree(p, np.arange(1, n+1))
            data = volume_bounds(p, 2, list(range(1, n+1)))
            a = np.array([[0, *choices] for choices in product(range(5), repeat=n-1)])*2*np.pi/5
            g = dense(t, np.ones((n, 2)))[:, :n]
            det = np.linalg.det((g/t.m@g.T)*np.cos(a[:, :, None]-a[:, None, :]))
            for key, expected in (("mean_det", det.mean()), ("second_moment", (det*det).mean())):
                self.assertAlmostEqual(float(Fraction(data[key]))/expected, 1., places=11)

    def test_isotropy(self):
        from fractions import Fraction
        from linkage_lab import volume_bounds
        for k in (2, 3, 4, 17):
            a = volume_bounds([0, 1], k)
            value = Fraction(4)-Fraction(4, k)+Fraction(3, k*(k+2))
            self.assertEqual(Fraction(a["second_moment"]), value)
            z = volume_bounds([0]*8, k)
            self.assertEqual(z["expected_trials_squared_upper"], "1")

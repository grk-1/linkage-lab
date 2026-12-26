from fractions import Fraction as Q
from itertools import combinations
import unittest
import numpy as np

from linkage_lab import Pinned, GramProfile, complete_profile, ProbeBounds


class Dense(unittest.TestCase):
    def test_full_contraction(self):
        rng = np.random.default_rng(721)
        for n in range(1, 9):
            X = rng.normal(size=(n, n))+np.eye(n)*n
            x = np.vstack([np.zeros(n), X])
            e = list(combinations(range(n+1), 2))
            lengths = [np.linalg.norm(x[i]-x[j]) for i, j in e]
            m = np.arange(1, n+1)
            a = GramProfile(Pinned(m, e, lengths), 2.)
            spectrum = np.linalg.eigvalsh((X@X.T)*np.sqrt(np.outer(m, m)))
            b = complete_profile(spectrum, 60)
            np.testing.assert_allclose(a.coefficients(), [b["linear"], b["cubic"]], atol=1.e-10)

    def test_repeated_extreme_and_rational(self):
        for n in [1, 2, 4, 67]:
            r = complete_profile(list(range(1, n+1)), 201, rational=True)
            for scalar in [1.e-290, 1., 1.e300]:
                z = complete_profile([scalar*i for i in range(1, n+1)], 201)
                for k, v in r.items():
                    self.assertAlmostEqual(float(Q(v)), z[k], places=8)
        self.assertEqual(complete_profile([2]*128, 501)["linear"], 0)

    def test_batch_ill_conditioned(self):
        for n in [2, 9]:
            # Successive rational moments become nearly dependent.
            shifts = range(1000, 1000+2*n)
            H = [[[sum(Q(1, i+j) for i in range(1, n+1))]] for j in shifts]
            f = ProbeBounds.from_values([[n]], (1, n+2), shifts, H)
            self.assertTrue(f.identified)
            test = np.array([.1, 1., 15., 100., 10000.])
            y = f.soft.evaluate(test, batch_size=2)[:, 0, 0]
            np.testing.assert_allclose(y, sum(1/(i+test) for i in range(1, n+1)), rtol=1e-12)
            for t in [2, 137, 1025]:
                self.assertEqual(f.soft(t)[0, 0], sum(Q(1, i+t) for i in range(1, n+1)))

    def test_projection_against_explicit_tangent(self):
        from linkage_lab import dense_profile
        W = np.array([[4., 1., 1.], [0., 1., -1.], [0., 0., .2]])
        X = np.linalg.inv(W.T)
        C = X.T@X
        m = np.array([1., 2., 3.])
        ans = dense_profile(C, [(1, 2)], 100, m)
        l, u = np.linalg.eigh(X@np.diag(m)@X.T)
        S = np.array([sum(y/(x+y) for y in l)-1.5 for x in l])
        T = u@np.diag(S)@u.T
        D = np.outer(W[:, 1], W[:, 2])
        D = D+D.T
        self.assertAlmostEqual(ans["projection_squared"], np.sum(T*D)**2/np.sum(D*D))
        with self.assertRaises(ValueError):
            dense_profile(C, [(0, 1)], 100, m)

    def test_compiled_derivatives_and_singular_inputs(self):
        z = ProbeBounds([[0]], (0, 2)).soft.compile()
        self.assertEqual(z([1]).item(), 0.)
        B = np.array([[1, 2], [-1, 3], [1, -1], [0, 2]], dtype=object)
        def value(s, d=0):
            return B.T@(B*np.array([Q([1, -1, 2][d], (j+s)**(d+1))
                                      for j in range(1, 5)], dtype=object)[:, None])
        shifts = [2, 6, 7, 12]
        f = ProbeBounds.from_values(B.T@B, (0, 6), shifts, [value(s) for s in shifts])
        self.assertTrue(f.identified)
        sweep = f.soft.compile()
        for d in range(3):
            s = [1, 2, 5, 100]
            np.testing.assert_allclose(sweep(s, derivative=d, batch_size=2),
                                       np.array([value(a, d) for a in s], float), atol=1.e-12)
        with self.assertRaises(ValueError):
            sweep([0])
        with self.assertRaises(ValueError):
            sweep([1], derivative=3)
        # Loads whose squared size would underflow on float conversion.
        g = ProbeBounds([[Q(1, 10**500)]], (1, 2))
        self.assertAlmostEqual(abs(g.soft.matrices()[1].item())*1.e250, 1.)


    def test_separated_projection_against_orthogonal_flag(self):
        from linkage_lab import separated_profile
        # Arbitrary invertible precision factor with a nontrivial flag.
        W = np.array([[1, 1, 1, 0, 1], [0, 1, 0, 1, 1], [1, -1, 1, 1, -1],
                      [0, 0, 0, 1, 1], [0, 0, 1, 0, 1]], dtype=int)
        H = W.T@W
        pairs = [(i, j) for i, j in combinations(range(5), 2) if H[i, j] == 0]
        self.assertGreater(len(pairs), 1)
        for order in [list(range(5)), [1, 4, 3, 0, 2]]:
            u, r = np.linalg.qr(W[:, order])
            self.assertGreater(min(abs(np.diag(r))), .01)
            T = u@np.diag(np.arange(2, -3, -1))@u.T
            cols = [np.outer(W[:, i], W[:, j]) for i, j in pairs]
            q = np.linalg.qr(np.stack([(a+a.T).ravel() for a in cols]).T)[0]
            ref = np.linalg.norm(q.T@T.ravel())**2
            a = separated_profile(H, pairs, order)
            self.assertAlmostEqual(float(a["projection_squared"]), ref)
        with self.assertRaises(ValueError):
            separated_profile([[1, 1], [1, 1]], [])
        with self.assertRaises(ValueError):
            separated_profile([[3, 1], [1, 2]], [(1, 0)])

    def test_one_hole_at_a_time(self):
        from linkage_lab import separated_profile
        H = [[1, 1, 1], [1, 2, 0], [1, 0, 3]]
        a = separated_profile(H, [(1, 2)])
        self.assertEqual(a["projection_squared"], Q(1, 3))
        self.assertEqual(a["spread"], 2)

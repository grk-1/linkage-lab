"""Regression and independent algebra checks on the adaptive and mixed APIs."""
from fractions import Fraction as Q
from importlib.util import find_spec
import unittest
from unittest.mock import patch
import sys
import numpy as np
from linkage_lab import (AdaptiveReadings, MixedBounds, ProbeBounds, compile_sweep,
                         optimal_shifts, relative_radius, RelativePredictor,
                         extremal_pair, harmonic_model, integral_test, rotor_test)
from linkage_lab.ports import _pivots


def inverse(A):
    n = len(A)
    B = np.column_stack((A, np.eye(n, dtype=object)))*Q(1)
    for i in range(n):
        B[i] /= B[i, i]
        for j in range(n):
            if j != i:
                B[j] -= B[j, i]*B[i]
    return B[:, n:]


def source(n=8, p=3, extra=False):
    B = np.random.default_rng(497).integers(-8, 8, (n, p)).astype(object)
    if extra:
        B = np.column_stack((B, B[:, 0]+2*B[:, -1]))
    poles = np.arange(n, dtype=object)
    def states(s):
        return B/(poles+Q(s))[:, None]
    def full(s):
        return B.T@states(s)
    def probe(s, j):
        x = states(s)[:, j]
        return s, np.eye(B.shape[1], dtype=int)[j], B.T@x, x@x
    return B, poles, full, probe


class Adaptive(unittest.TestCase):
    def test_every_rank(self):
        for n in (1, 3, 7):
            for p in range(1, n+1):
                B, _, f, _ = source(n, p, True)
                q = AdaptiveReadings(B.T@B, (0, n))
                for i in range(2*n-p+1):
                    self.assertEqual(q.rank, i)
                    r = q.next(Q(13, i+2))
                    q = q.extend(r, f(r.shift)@r.direction)
                self.assertTrue(q.identified)
                self.assertIsNone(q.next(44))
                self.assertTrue(np.all(q.fit.stiff(25) == f(25)))

    def test_restart(self):
        B = np.eye(3, dtype=int)
        q = AdaptiveReadings(B, (1, 7), [(i, B[0], B[0]*Q(1, i*i+2)) for i in range(1, 5)])
        self.assertEqual(q.rank, 1)
        for i in (5, 6, 7):
            r = q.next(i)
            q = q.extend(r, np.array(r.direction)/(3+r.shift))
        self.assertTrue(q.identified)
        self.assertTrue(np.all(q.fit.stiff(11) == B*Q(1, 14)))

    def test_zero_and_input_errors(self):
        self.assertTrue(AdaptiveReadings([[0]], (0, 3)).identified)
        with self.assertRaises(ValueError):
            AdaptiveReadings([[0]], (0, 3), [(1,[1],[1])])
        q = AdaptiveReadings([[1]], (0, 3), [(1,[1],[Q(1, 3)])])
        with self.assertRaises(ValueError):
            q.next(1)
        with self.assertRaises(ValueError):
            q.next(1.)

    def test_fallback(self):
        with patch.dict(sys.modules, {"flint": None}):
            B, _, f, _ = source(4, 2)
            q = AdaptiveReadings(B.T@B, (0, 4))
            for t in range(1, 8):
                r = q.next(t)
                q = q.extend(r, f(r.shift)@r.direction)
            self.assertTrue(q.identified)
            g = np.array([[Q(1,2**840),Q(1,2**420)],[Q(1,2**420),Q(1)]],object)
            self.assertEqual(_pivots(g, "scaled"), [0])
            g[1,1] = Q(1,2)
            with self.assertRaises(ValueError):
                _pivots(g, "bad")

    def test_forced_exclusion(self):
        # A partially seen rank-two hidden space with nonproportional restrictions.
        from linkage_lab.adaptive import _null
        self.assertEqual(_null(np.empty((0, 2), object)).shape, (2, 2))
        # Prescribe four projected solves with a singular skew form.
        t = [1, 2, 3, 4]
        z = np.array([[1,0,1,0],[0,1,0,1]],dtype=object)
        # Replace fourth column so that the Pfaffian of [T,Z'Z] vanishes.
        # z3=(1,1), z4=(1,b), Pf= -4*b+3.
        z[:, 2], z[:, 3] = [1,1], [1,Q(3,4)]
        F = np.array([[4,1],[1,3]],dtype=object)
        V = np.column_stack([-(F+k*k*np.eye(2,dtype=int))@v for k,v in zip(t,z.T)])
        data = [(k,(4+k*k)*v+w,v) for k,v,w in zip(t,V.T,z.T)]
        q = AdaptiveReadings(np.eye(2,dtype=int),(0,10),data)
        r = q.next(5)
        self.assertEqual(r.reason, "exclude")
        A = np.block([[4*np.eye(2,dtype=int),np.eye(2,dtype=int)],
                      [np.eye(2,dtype=int), F]])
        for i in (5, 6, 7):
            r = q.next(i)
            y = inverse(A+r.shift*np.eye(4,dtype=int))[:2,:2]@r.direction
            q = q.extend(r, y)
        self.assertTrue(q.identified)


class Mixed(unittest.TestCase):
    def test_parity_and_end_spectra(self):
        for n in (4, 11):
            B, P, f, probe = source(n, 2, True)
            for k in range(5):
                for d in range(3):
                    full = [(i, f(i)) for i in range(1, k+1)]
                    data = [probe(8, 0), probe(11, 1)]
                    moments = [B.T@((P**(j+1))[:,None]*B) for j in range(d)]
                    fit = MixedBounds(B.T@B, (0,n-1), full=iter(full), probes=data, moments=moments)
                    for s in [Q(3,2), 12]:
                        l, u = fit.bounds(s)
                        _pivots(f(s)-l, "test")
                        _pivots(u-f(s), "test")
                        w = fit.witness(s, (l+2*u)/3)
                        self.assertEqual(w.order, fit.order+(fit.degree%2)*fit.width_rank)
                        self.assertTrue(np.all(w(s) == (l+2*u)/3))
                        for t, value in full:
                            self.assertTrue(np.all(w(t) == value))
                        for t, v, y, _ in data:
                            self.assertTrue(np.all(w(t)@v == y))

    def test_odd_rank_one(self):
        B, _, f, _ = source(9, 3)
        fit = MixedBounds(B.T@B, (0, 10), full=[(3, f(3))])
        for s in (1, 5):
            l, u = fit.bounds(s)
            D = u-l
            target = fit.first(s)+(1 if s<3 else -1)*D[:,0:1]@D[:1]/D[0,0]
            w = fit.witness(s, target)
            self.assertEqual(w.order, fit.order+1)
            self.assertTrue(np.all(w(s) == target))
            self.assertTrue(np.all(w(3)==f(3)))

    def test_harmonic_realization(self):
        B, _, f, probe = source(11, 2)
        for k in [0, 1, 2, 3]:
            fit = MixedBounds(B.T@B, (0,11), full=[(i, f(i)) for i in range(1,k+1)],
                              probes=[probe(7,0)])
            w = fit.minimax_model()
            self.assertEqual(w.order, fit.first.order+fit.second.order-2)
            for s in [Q(3,2), 7, 17]:
                l, u = fit.bounds(s)
                self.assertTrue(np.all(w(s)==2*inverse(inverse(l)+inverse(u))))
                self.assertLess(fit.relative_radius(s), 1)
            _, v, y, h = probe(7, 0)
            X = inverse(w.stiffness+7*w.metric)@w.loads@v
            self.assertEqual(X@w.metric@X,h)
            self.assertTrue(np.all(w(7)@v==y))

    def test_impossible_records(self):
        with self.assertRaises(ValueError):
            MixedBounds([[1]], (0,2), full=[(1, [[2]])])
        with self.assertRaises(ValueError):
            MixedBounds([[1]], (0,2), full=[(1, [[1]])],probes=[(1,[1],[1],1)])
        with self.assertRaises(ValueError):
            MixedBounds([[1]], (0,2), moments=[[[1]],[[0]]])
        a = MixedBounds([[1]],(0,2), moments=[[[1]]])
        with self.assertRaises(ValueError):
            a.witness(5, [[3]])
        with self.assertRaises(ValueError):
            harmonic_model(a.first, ProbeBounds([[3]], (0,2)).soft)

    @unittest.skipUnless(find_spec("mpmath"), "optional multiprecision")
    def test_sweep(self):
        B, _, f, _ = source(14, 3)
        fit = MixedBounds(B.T@B, (0, 15), full=[(i, f(i)) for i in range(1, 6)])
        s = [Q(1,3), 4, 17]
        for w in (fit.first, fit.second):
            x = compile_sweep(w)(s)
            np.testing.assert_allclose(x,np.array([w(t) for t in s], float),rtol=1.e-11)

    def test_previous_even(self):
        B, _, f, _ = source(10, 3)
        old = ProbeBounds.from_values(B.T@B,(0,10),[1,3],[f(1),f(3)])
        new = MixedBounds(B.T@B,(0,10),full=[(1,f(1)),(3,f(3))])
        for s in [Q(1,3), 1, 2, 4]:
            self.assertTrue(np.all(np.array(old.bounds(s))==np.array(new.bounds(s))))


class Design(unittest.TestCase):
    def test_equalizing(self):
        for m in (0, 1, 2, 7, 16, 30):
            opt = optimal_shifts((0, 1), (.000001, 1), m)
            self.assertLess(opt.upper-opt.lower, opt.upper*2e-9)
            eta = relative_radius((0, 1), opt.shifts, opt.peak_shifts)
            np.testing.assert_allclose(eta,opt.upper,rtol=2.e-9)

    def test_pair_and_sharpness(self):
        S = [1, 3, 9]
        grid = np.linspace(.3, 18, 100)
        answers = []
        for x, w in extremal_pair((0,10),S):
            def solve(t):
                return np.sum(w/(x+t))
            data = [[[solve(t)]] for t in S]
            answers.append(data)
            f = RelativePredictor((0,10), [[1]],S,data)
            np.testing.assert_allclose(np.abs(f(grid).ravel()/[solve(t) for t in grid]-1),
                                       f.radius(grid), atol=3.e-14)
            np.testing.assert_array_equal(f(S), data)
        np.testing.assert_allclose(*answers, atol=1.e-14)

    def test_unknown_mass(self):
        nodes = [1, 3, 9]
        grid = np.geomspace(.1, 100., 41)
        for x, w in extremal_pair((0,10), nodes, moment_degree=-1):
            f = lambda s: np.sum(w/(x+s))
            pred = RelativePredictor((0,10), None, nodes, [[[f(s)]] for s in nodes])
            np.testing.assert_allclose(abs(pred(grid).ravel()/[f(t) for t in grid]-1),
                                       pred.radius(grid), atol=2.e-14)
        for d in (-1, 0, 2, 7):
            des = optimal_shifts((0, 10), (.1,100), 5, moment_degree=d)
            self.assertAlmostEqual(des.upper, des.lower, 11)

    def test_half_line(self):
        # The scalar transform includes a constant and an infinite measure.
        a = -3
        band, window = (a, np.inf), (3.001, 3000.)
        des = optimal_shifts(band, window, 8)
        self.assertAlmostEqual(des.upper, des.lower, 11)
        f = lambda s: .08 + (s+a)**(-.31)
        pred = RelativePredictor(band, None, des.shifts, [[[f(s)]] for s in des.shifts])
        g = np.geomspace(.001,2997,201)-a
        self.assertTrue(np.all(abs(pred(g).ravel()/f(g)-1) <= pred.radius(g)+1e-13))
        np.testing.assert_allclose(pred.radius(g),relative_radius(band, des.shifts, g, moment_degree=6))
        # Compare with large finite bands directly, retaining the same nodes.
        np.testing.assert_allclose(pred.weights(g), RelativePredictor(
            (a,1e17),None,des.shifts,[[[f(s)]] for s in des.shifts]).weights(g),
            rtol=2.e-9,atol=2.e-12)

    def test_repeated(self):
        pair = extremal_pair((1, 19), [1,1,4], moment_degree=2)
        values = [[w@(x**2), w@x, w@((1+x)**-2),w@((4+x)**-1)] for x,w in pair]
        np.testing.assert_allclose(*values,rtol=2e-12)

    def test_matrix_loss(self):
        b, poles, f, _ = source(11, 3)
        nodes = [.2, 1., 10., 18.]
        out = RelativePredictor((0, 10), b.T@b,nodes,[f(x) for x in nodes])
        grid = [.1, 7., 123.]
        for s, z, e in zip(grid, out(grid), out.radius(grid)):
            g = np.array(f(s), float)
            for sign in [1,-1]:
                self.assertGreater(np.linalg.eigvalsh(e*g+sign*(z-g)).min(), -1.e-11)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            optimal_shifts((1, 2), (3, 1), 4)
        with self.assertRaises(ValueError):
            RelativePredictor((1, 2),[[1]], [1,1], [[[1]],[[1]]])


class Mechanics(unittest.TestCase):
    def test_principal(self):
        a, b = np.diag([3,4,5]),np.diag([4,4,5])
        self.assertEqual(rotor_test([a,b,b],1).verdict,"integrable")
        self.assertEqual(rotor_test([a,b,a],1).verdict,"nonintegrable")
        with self.assertRaises(ValueError):
            rotor_test([np.diag([1,1,3])],1)

    def test_tilt(self):
        t = [[4,0,-2],[0,5,0],[-2,0,1]]
        self.assertEqual(rotor_test([t,t],3).criterion,"two planar plates")
        self.assertEqual(rotor_test([t,t,t],3).verdict,"inconclusive")

    @unittest.skipUnless(find_spec("sympy"), "optional algebra")
    def test_quartic(self):
        a, b = [[6,-2,0],[-2,4,2],[0,2,6]], [[13,2,-8],[2,18,2],[-8,2,7]]
        self.assertEqual(rotor_test([a,b],3).checks,(True,)*4)

    @unittest.skipUnless(find_spec("sympy") and find_spec("flint"), "optional jet ranks")
    def test_first_integrals(self):
        import sympy as sp
        x, y = sp.symbols("x y")
        self.assertTrue(integral_test([x,y],[x,y],4,[2,1],integrals=[x/y]).certified)
        self.assertFalse(integral_test([x,y],[x,y],4,[2,1]).certified)
        self.assertTrue(integral_test([x,y],[x,7*y],6,[2,1]).certified)
        self.assertFalse(integral_test([x,y],[x,7*y],7,[2,1]).certified)
        with self.assertRaises(ValueError):
            integral_test([x,y],[x,7*y],2,[1,1],integrals=[x/y])
        with self.assertRaises(ValueError):
            integral_test([x,y],[x,7*y],2,[1,1],prime=11**2)
        with self.assertRaises(ValueError):
            integral_test([x,y],[x,7*y],3,[1,1],prime=999999937)
        with self.assertRaises(ValueError):
            integral_test([x,y],[x,7*y],2,[1,1],max_columns=2)


class Schur(unittest.TestCase):
    def test_exact_comparison(self):
        from linkage_lab import SchurSweep
        B, _, f, _ = source(18,3)
        for nodes in ([],[2],[7,2],[7,2,17],[7,2,17,4]):
            data = [(s,f(s)) for s in nodes]
            sw = SchurSweep((0,20),B.T@B,nodes,[m for _,m in data])
            fit = MixedBounds(B.T@B,(0,20),full=data)
            grid = [Q(1,4),1,2,5,8,21]
            predictions = sw(grid)
            for i,s in enumerate(grid):
                l,u = fit.bounds(s)
                lo,hi = sw.bounds([s])
                np.testing.assert_allclose(lo[0],np.array(l,float),rtol=1.e-9,atol=1.e-9)
                np.testing.assert_allclose(hi[0],np.array(u,float),rtol=1.e-9,atol=1.e-9)
                np.testing.assert_allclose(predictions[i],np.array(2*inverse(inverse(l)+inverse(u)),float),
                                           rtol=1.e-9,atol=1.e-9)

    def test_boundary(self):
        from linkage_lab import SchurSweep
        with self.assertRaises(ValueError):
            SchurSweep((0,1),[[1]],[1],[[[1]]])
        with self.assertRaises(ValueError):
            SchurSweep((0,1),[[1]],[1,1],[[[.7]],[[.7]]])

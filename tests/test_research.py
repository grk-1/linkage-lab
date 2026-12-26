"""Independent reference calculations for sampling, spectral and response routines."""
from fractions import Fraction as Q
from itertools import product
import math
import random
import unittest
import numpy as np

import linkage_lab as ll
from linkage_lab.words import _compress, _value


class BranchTests(unittest.TestCase):
    def test_arbitrary_tree_and_mass_order(self):
        rng = np.random.default_rng(157)
        for p in [[0], [0,0,0,0], [4,3,4,0,3,1,3,5], [0]+[1]*10, list(range(11))]:
            n = len(p)
            m = np.exp(rng.uniform(-2,2,n))
            t = ll.CartesianTree(p, m)
            D = np.eye(n+1)[1:]-np.eye(n+1)[p]
            for k in (2, 3, 4):
                for r in (None, 2.5):
                    s = ll.BranchSampler(t,k,root_mass=r)
                    if not r:
                        self.assertAlmostEqual(s.log_mean_det,ll.VolumeSampler(t,k).log_mean_det)
                    u, w = s.draw(3,rng)
                    C = (D*np.r_[0 if r is None else 1/r,1/m])@D.T
                    for row in u:
                        ref = np.linalg.slogdet(C*(row@row.T))[1]
                        self.assertAlmostEqual(s.logdet(row),ref,places=9)
                    self.assertIn("log_estimate", w)

    def test_mass_known_integral(self):
        # Two rods, exact angular quadrature in the plane.
        theta = 2*np.pi*np.arange(32768)/32768
        c = np.cos(theta)**2
        t = ll.CartesianTree([0,1],[1,4])
        for a in (.3, .5, 1., 2.):
            q = (1.25-c)**a
            sampler = ll.BranchSampler(t,2,power=a)
            u, w = sampler.draw(12000,rng=181,limit=None)
            obs = np.einsum("ij,ij->i", u[:,0], u[:,1])**2
            self.assertLess(abs(obs.mean()-np.average(c,weights=q)),.015)
            self.assertLess(abs(np.exp(w["log_estimate"])/q.mean()-1),.04)
            self.assertAlmostEqual(np.exp(w["log_second_moment_bound"]),1+1/11998)
            self.assertLess(abs(np.corrcoef(obs[1:],obs[:-1])[0,1]),.05)

    def test_budget_restarts_and_cut(self):
        s = ll.BranchSampler(ll.CartesianTree([0,1,2]),2)
        with self.assertRaises(ArithmeticError):
            s.draw(4,47,limit=2)
        u, info = s.independent(4,47,initial_budget=2)
        self.assertGreater(info["restarts"],0)
        self.assertNotIn("log_estimate",info)
        np.testing.assert_allclose(np.linalg.norm(u,axis=-1),1.)

    def test_free_translation(self):
        p = [0,1,1,0,2]
        t = ll.CartesianTree(p,[2,3,4,5,6])
        u,_ = ll.BranchSampler(t,3,root_mass=3).independent(3,321)
        x = np.vstack(([0]*3,t.positions(u[0])))
        C = ll.Constraints.graph([3,2,3,4,5,6],[(v,i) for i,v in enumerate(p,1)],[1]*5)
        v = C.velocity(x,1.,98,centred=True)
        self.assertAlmostEqual(C.energy(x,v),1)
        np.testing.assert_allclose(C.momentum(x,v)[1],0,atol=1e-12)
        np.testing.assert_allclose(C.residual(x,v),0,atol=1e-12)

    def test_invalid(self):
        for kwargs in (dict(power=0), dict(dimension=1), dict(root_mass=0)):
            with self.assertRaises(ValueError):
                ll.BranchSampler(ll.CartesianTree([0]),**kwargs)


class WordTests(unittest.TestCase):
    def test_full_enumeration(self):
        rng = random.Random(42)
        for d in (1,2,3,4):
            for _ in range(3):
                layers = [[[[rng.randint(-4,5) for i in range(d)]
                             for j in range(d)] for a in range(2)] for s in range(7)]
                obj = ll.WordLaw([1]*d, layers, [1]*d)
                total = 0
                for word in product(range(2), repeat=7):
                    x = np.ones(d,dtype=object)
                    for i, a in enumerate(word):
                        x = x@np.array(layers[i][a],dtype=object)
                    self.assertEqual(obj.amplitude(word),sum(x))
                    total += abs(sum(x))
                self.assertTrue(obj.lower <= total <= obj.upper <= (1+obj.epsilon)*obj.lower)

    def test_support_sandwich(self):
        r = random.Random(74)
        for d in (1,2,3,5):
            for _ in range(12):
                rows = [tuple(r.randint(-10,10) for i in range(d)) for j in range(35)]
                y, factor = _compress(rows, Q(1,2))
                for j in range(20):
                    v = [r.randint(-9,8) for i in range(d)]
                    self.assertTrue(_value(y,v) <= _value(rows,v) <= factor*_value(y,v))

    def test_rare_disagreement(self):
        q = Q(1, 10**100)
        a = [[[Q(2,3),0],[0,Q(1,3)]], [[Q(1,3),0],[0,Q(2,3)]]]
        law = ll.WordLaw([q,-q],[a]*15,[1,1],epsilon="1/3")
        self.assertGreater(law.lower,0)
        self.assertLess(law.upper,3*q)
        for x,y in law.disagreement(16,823):
            self.assertTrue(law.amplitude(x)>0>law.amplitude(y))

    def test_varying_width_and_zero(self):
        kernel = [[[[1,2]], [[-1,-2]]], [[[2],[-1]], [[1],[1]]]]
        x = ll.WordLaw([1],kernel,[1])
        self.assertEqual(x.lower,6)
        self.assertTrue(all(w[1] == 1 for w in x.sample(100,3)[0]))
        y = ll.WordLaw([2,-1],[[[[1,0],[0,1]]]]*7,[1,2])
        self.assertEqual(y.upper,0)
        with self.assertRaises(ValueError):
            y.sample()
        with self.assertRaises(ValueError):
            ll.WordLaw([1],[],[1]).disagreement()

    def test_marginal(self):
        z = ll.WordLaw([1], [[[[1]], [[-2]], [[4]]]], [1])
        w, _ = z.sample(5600,492)
        hist = np.bincount(np.array(w).ravel())
        np.testing.assert_allclose(hist, [800,1600,3200], atol=130)


class SpectralTests(unittest.TestCase):
    def test_singular_and_hidden(self):
        t = ll.TreeModes([0]+[1]*100)
        for i in (0,1,10,99,100):
            mark = list(range(2,i+2))
            self.assertEqual(t.count(1,mark), dict(below=1, equal=99, above=1,
                             visible=min(99,i), invisible=max(0,99-i)))
        self.assertEqual(t.count(1,[1])["visible"],0)
        self.assertEqual(ll.TreeModes([0],squared_lengths=["1/4"]).stability()["jordan"],1)

    def test_dense_general(self):
        rng = random.Random(367)
        for n in range(1,21):
            p = [rng.randrange(i) for i in range(1,n+1)]
            m = [rng.randint(1,4) for _ in p]
            e = [rng.randint(1,3) for _ in p]
            D = np.eye(n+1)[1:,1:]-np.eye(n+1)[p,1:]
            A = D.T@np.diag(1/np.array(e))@D
            idx = rng.sample(range(1,n+1),n//2)
            C = ll.TreeModes(p,m,e)
            for h in (0, Q(1,3), 1, 2, 3):
                H = A-float(h)*np.diag(m)
                w = np.linalg.eigvalsh(H)
                info = C.count(h,idx)
                self.assertEqual(info["below"],(w < -1e-8).sum())
                self.assertEqual(info["above"],(w > 1e-8).sum())
                J = np.vstack((H,np.eye(n)[[i-1 for i in idx]]))
                self.assertEqual(info["invisible"],n-np.linalg.matrix_rank(J,tol=1e-8))
            lo, hi = C.bracket(n,bits=25)
            z = np.linalg.eigvalsh(A/np.sqrt(np.outer(m,m)))[-1]
            self.assertTrue(float(lo)-1e-12 <= z <= float(hi)+1e-12)


class PathTests(unittest.TestCase):
    @staticmethod
    def data(d, start=1):
        truth = [(Q(i+1,start+i), Q(2*i+7, i+8)) for i in range(d)]
        def value(x):
            t = Q(0)
            for m,r in reversed(truth):
                t = 1/(x*m+1/(r+t))
            return t
        s = [Q(i,3) for i in range(2*d+1)][::-1]
        return s,list(map(value,s)),truth

    def test_end_mass_and_order(self):
        for d in [1,2,5,7,11,41]:
            s,z,a = self.data(d,8)
            info = ll.compliance(s[1:],z[1:],end_mass=a[0][0])
            self.assertTrue(info["unconditional"])
            self.assertEqual(list(map(Q,info["masses"])),[m for m,_ in a])
            self.assertEqual(list(map(Q,ll.compliance(s,z)["resistances"])),[r for _,r in a])
            b = ll.compliance(s[2:],z[2:],end_mass=a[0][0],max_edges=d)
            self.assertFalse(b["unconditional"])
            with self.assertRaises(ValueError):
                ll.compliance(s[1:],z[1:])

    def test_bad_modulus_and_corruption(self):
        s,z,a = self.data(7,2**31-1)
        self.assertEqual(list(map(Q,ll.compliance(s,z)["masses"])), [m for m,_ in a])
        z[-1] += Q(1,10**50)
        with self.assertRaises(ValueError):
            ll.compliance(s,z)

    def test_improved_terminal_limit(self):
        p = [0]+list(range(1,18))
        self.assertEqual(ll.recover_sweep(**ll.sweep(p,range(34)))["parents"],p)
        q = ll.sweep(p,range(34))
        q["ratios"][0][0] = 0
        with self.assertRaises(ValueError):
            ll.recover_sweep(**q)

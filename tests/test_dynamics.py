import unittest
from itertools import combinations
import numpy as np
from numpy.testing import assert_allclose

from linkage_lab import Pinned, center, chain, equilibrium, deficit, liouville


def example(n=6, gravity=.5):
    # A trilaterated cycle with extra chords. X is full rank by construction.
    rng = np.random.default_rng(333)
    X = np.column_stack([np.zeros(n), np.eye(n)+.14*rng.normal(size=(n,n))])
    edges = list(combinations(range(n+1),2))
    edges = [(a,b) for a,b in edges if b-a <= 2 or a+b == n+1]
    return Pinned(np.linspace(1,2,n), edges,
                  [np.linalg.norm(X[:,i]-X[:,j]) for i,j in edges], gravity)


def cartesian_step(model, F, h):
    # Coordinate-space reference implemented with a flattened constraint Jacobian.
    n, B, m = model.n, model.B, model.m
    e = F[:, :1]
    x, v = np.split(F[:,1:], 2, axis=1)
    def jac(z):
        return np.stack([np.outer(z@b,b).ravel() for b in B.T])
    def normal(z):
        return jac(z).T/np.tile(m,len(F))[:,None]
    N = normal(x)
    y = x + h*v - h*h/2*model.g*e
    for _ in range(10):
        b = ((y@B)**2).sum(axis=0)-model.l**2
        if max(abs(b)) < 1e-14:
            break
        y -= (N@np.linalg.solve(jac(y)@N,b/2)).reshape(-1,n)
    w = (y-x)/h - h/2*model.g*e
    w -= (normal(y)@np.linalg.solve(jac(y)@normal(y),jac(y)@w.ravel())).reshape(-1,n)
    return np.column_stack([e,y,w])


class Dynamics(unittest.TestCase):
    def test_centres(self):
        for g in (0.,1.,-1.):
            c = chain([.3,3,2,8],[1,1,2,2],g)
            for E in (4.,30.):
                assert_allclose(equilibrium(c,E),center(c,E),atol=2e-9)
            for n in (4,9,18):
                model = example(n,g)
                G = equilibrium(model,n+2)
                self.assertAlmostEqual(model.energy(G),n+2,places=8)
                assert_allclose(model.derivative(G),0,atol=1e-8)
                w = G[0,1:n+1]
                P = G[1:n+1,1:n+1]-np.outer(w,w)
                assert_allclose((model.B*model.tensions(G))@model.B.T@P,
                                np.eye(n)*G[-1,-1]*model.m[-1],atol=1e-8)

    def test_reduced_vs_full(self):
        model = example()
        G = equilibrium(model,4)
        F = np.linalg.cholesky(G).T
        F[:, -1] *= 1.5
        state = model.validate(F.T@F)
        for _ in range(50):
            state,T = model.step(state,.006,transport=True)
            F = cartesian_step(model,F,.006)
            assert_allclose(state,F.T@F,atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(T),1.,places=10)

    def test_samples(self):
        rng = np.random.default_rng(71)
        mod = chain([3],[2])
        ref = equilibrium(mod,4.)
        D = [deficit(liouville(mod,4.,5,rng)[0],ref) for i in range(3000)]
        # Exact law is -log Beta((k-2)/2,1), mean 2/(k-2).
        self.assertLess(abs(np.mean(D)-2/3),.05)
        for k in (25,1000,10**9):
            mod = Pinned(np.arange(1,13),[(i//2,i) for i in range(1,13)],np.ones(12))
            ref = equilibrium(mod,1.)
            G, tries = liouville(mod,1.,k,rng)
            self.assertGreaterEqual(tries,1)
            self.assertAlmostEqual(mod.energy(G),1.)
            self.assertGreater(deficit(G,ref),0)
            assert_allclose(mod.step(mod.step(G,.003),-.003),G,atol=5e-10)

    def test_nonzero_field_and_cycles(self):
        with self.assertRaises(ValueError):
            liouville(example(),3,100)
        with self.assertRaises(ValueError):
            liouville(chain([2],[1],1),1.,6)
        with self.assertRaises(ValueError):
            liouville(chain([2],[1]),1.,2)
        with self.assertRaises(ArithmeticError):
            equilibrium(example(),1.,iterations=0)


    def test_dimension(self):
        from linkage_lab import dimension
        rng = np.random.default_rng(718)
        for k in (19, 15000, 10000000):
            n = 9
            model = chain(np.linspace(.5, 2., n), np.ones(n))
            sample = np.stack([liouville(model, 5., k, rng)[0] for _ in range(400)])
            x = dimension(sample, alpha=.01)
            self.assertLess(abs(x["reciprocal_residual"]*(k-n-1) - 1), .05)
            lo, hi = x["confidence"]
            self.assertTrue(lo <= k <= hi)
            # Orthogonal projection in ambient coordinates is an independent check.
            F = np.linalg.cholesky(sample[0]).T
            Q, _ = np.linalg.qr(F[:, :n+1])
            U = F[:, n+1:]-Q@(Q.T@F[:, n+1:])
            U /= np.linalg.norm(U, axis=0)
            values = (U.T@U)[np.triu_indices(n,1)]
            self.assertAlmostEqual(dimension(sample[0])["reciprocal_residual"],
                                   float(values@values)/len(values))
            F[:,n+1:] *= np.arange(1.,n+1)
            self.assertAlmostEqual(dimension(F.T@F)["reciprocal_residual"],
                                   float(values@values)/len(values))

    def test_dimension_invalid(self):
        from linkage_lab import dimension
        for a in (np.eye(3), np.eye(6), np.ones((5,5)), np.eye(5), [], np.full((7,7),np.nan)):
            with self.assertRaises(ValueError):
                dimension(a)


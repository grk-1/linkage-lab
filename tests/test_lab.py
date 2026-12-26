import unittest
from fractions import Fraction as F
import json
from itertools import combinations
import numpy as np
from numpy.testing import assert_allclose
from linkage_lab import planar, verify_planar, tree_spectrum, box, chain, center, Pinned, reconstruct
from examples.census import trees, encode


def rank(n, edges):
    # Slow Laman oracle examines all subsets, independent of orientations.
    accepted = []
    for i, j in edges:
        mask = 2**i | 2**j
        if all(sum(a & s == a for a in accepted) < 2*s.bit_count()-3
               for s in range(1 << n) if s & mask == mask):
            accepted.append(mask)
    return len(accepted)


class Planar(unittest.TestCase):
    def test_exhaustive(self):
        n = 5
        pairs = list(combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            edges = [a for i, a in enumerate(pairs) if mask & (1 << i)]
            for pins in ([], [0], [0, 1], [0, 1, 2]):
                report = planar(n, edges, pins)
                self.assertTrue(verify_planar(n, edges, pins, json.loads(json.dumps(report))))
                basis = list(combinations(pins, 2)) + edges
                r = rank(n, basis)
                frozen = set(pins)
                if len(pins) > 1:
                    for v in range(n):
                        if v not in pins and rank(n, basis+[(v, a) for a in pins[:2]]) == r:
                            frozen.add(v)
                self.assertEqual(sorted(frozen), report["fixed"])
                dof = sum(c["dof"]+(0 if c["pins"] else 2) for c in report["parts"])
                self.assertEqual(dof, 2*(n-len(pins))-r+max(0, 2*len(pins)-3))

    def test_graph(self):
        e = [(i, (i+1) % 5) for i in range(5)]
        r = planar(5, e, [0, 1])
        self.assertFalse(r["complete_rational"])
        self.assertFalse(r["parts"][0]["complete_meromorphic"])
        r["complete_rational"] = True
        self.assertFalse(verify_planar(5, e, [0, 1], r))
        r["complete_rational"] = False
        r["certificate"][0][0][1] = [0, 1]
        self.assertFalse(verify_planar(5, e, [0, 1], r))
        self.assertTrue(planar(4, e[:3]+[(0, 3)])["complete_rational"])
        with self.assertRaises(ValueError):
            planar(2, [(1, 1)])

    def test_petersen(self):
        e = [(i,(i+1)%5) for i in range(5)] + [(i,i+5) for i in range(5)]
        e += [(i+5,5+(i+2)%5) for i in range(5)]
        r = planar(10, e)
        self.assertEqual(r["parts"][0]["dof"], 3)
        self.assertFalse(r["parts"][0]["complete_meromorphic"])

    def test_box(self):
        self.assertTrue(box([2, 2], [1]*9)["planar"])
        self.assertFalse(box([2, 2], [1]*8+[2])["planar"])
        self.assertTrue(box([1]*3, [2,1,1,2,1,2,2,1])["spatial"])
        self.assertTrue(box([1]*2, [1,2,3,1])["planar"])
        self.assertFalse(box([1]*2, [1,2,3,1])["spatial"])


def char_coefficients(A):
    """Newton identities using Python integers, descending characteristic coefficients."""
    B = np.array(A.tolist(),dtype=object)
    power = B.copy()
    traces, coeff = [],[1]
    for j in range(1,len(B)+1):
        traces.append(power.trace())
        numerator = -sum(x*y for x,y in zip(coeff,reversed(traces)))
        assert numerator % j == 0
        coeff.append(numerator//j)
        if j < len(B):
            power = power@B
    return coeff


class Tree(unittest.TestCase):
    def test_census(self):
        count = 0
        for n in range(1, 11):
            for t in trees(n):
                p = encode(t)
                B = np.eye(n, dtype=np.int64)
                for i, v in enumerate(p):
                    if v:
                        B[i, v-1] = -1
                report = tree_spectrum(p)
                A = B.T @ B
                I = np.eye(n, dtype=np.int64)
                step = np.block([[I,B], [-B.T,I-A]])
                self.assertEqual(char_coefficients(-A), report["matching_counts"])
                self.assertEqual(char_coefficients(step)[::-1], report["step_ascending"])
                # Numerical cross-check of the classification by spectral radius.
                rho = np.linalg.eigvalsh(A)[-1]
                self.assertEqual(bool(report["period"]), rho < 4)
                x = 1.324717957244746
                above = report["parts"][0]["type"] == "above plastic"
                self.assertEqual(above, rho > x+2+1/x)
                if report["period"]:
                    power = np.eye(2*n,dtype=object)
                    for i in range(1,report["period"]+1):
                        power = power @ step
                        self.assertEqual(np.array_equal(power,np.eye(2*n)),i==report["period"])
                count += 1
        self.assertEqual(count, 1205)

    def test_lehmer(self):
        self.assertEqual(tree_spectrum([0,1,1,3,4])["step_ascending"],
                         [1,-1,0,1,-1,1,-1,1,0,-1,1])
        self.assertEqual(tree_spectrum([0,0,2])["period"], 30)
        with self.assertRaises(ValueError):
            tree_spectrum([2,1])

    def test_inverse(self):
        count = 0
        for n in range(1, 9):
            for t in trees(n):
                p = encode(t)
                sensors = sorted({0} | {i for i in range(n) if i+1 not in p})
                B = np.eye(n, dtype=object)
                for j, v in enumerate(p):
                    if v:
                        B[j, v-1] = -1
                    for i in range(n):
                        B[j,i] *= F(j+2,i+1)
                A = B.T @ B
                Z = np.eye(n, dtype=object)
                seq = []
                for _ in range(2*n):
                    seq.append(Z[np.ix_(sensors, sensors)].tolist())
                    Z = A @ Z
                r = reconstruct(seq)
                # The masses are distinct squares, so they identify vertex labels.
                ids = [int(int(x)**.5)-1 for x in r["masses"]]
                self.assertEqual(sorted(ids), list(range(n)))
                self.assertEqual(ids[:len(sensors)], sensors)
                got = {(min(i,j), max(i,j)): F(ell)
                       for (u, v), ell in zip(r["edges"], r["squared_lengths"])
                       for i, j in [(-1 if u == -1 else ids[u],ids[v])]}
                self.assertEqual(got,{(q-1,i): F(1,(i+2)**2) for i,q in enumerate(p)})
                count += 1
        self.assertEqual(count, 200)
        with self.assertRaises(ValueError):
            reconstruct([[[1]]])


class Gram(unittest.TestCase):
    def test_center(self):
        m = chain([1,2,3], [1,1,2], .5)
        G = center(m, 6)
        self.assertAlmostEqual(m.energy(G), 6)
        assert_allclose(m.derivative(G), 0, atol=1e-12)
        H, T = m.step(G, .01, transport=True)
        self.assertAlmostEqual(np.linalg.det(T), 1, places=12)
        assert_allclose(m.step(H, -.01), G, atol=1e-11)
        for _ in range(400):
            H = m.step(H, .01)
        self.assertLess(abs(np.linalg.slogdet(H)[1]-np.linalg.slogdet(G)[1]), 2e-9)
        self.assertLess(abs(m.energy(H)-6), 1e-5)

    def test_triangle(self):
        m = Pinned([2,3], [(0,1),(1,2),(2,0)], [1,np.sqrt(2),1])
        F0 = np.array([[0,1,0,0,-1],[0,0,1,1,0],[1,0,0,0,0.]],float)
        G = m.validate(F0.T@F0)
        H, T = m.step(G, .05, transport=True)
        m.validate(H)
        W = F0 @ T
        # The free rigid triangle rotates by arcsin(h) in one RATTLE step.
        c = (1-.05**2)**.5
        R = np.array([[c,-.05,0],[.05,c,0],[0,0,1]])
        assert_allclose(W, R @ F0, atol=1e-12)
        for h in [.01,.4]:
            with self.assertRaises(ArithmeticError):
                m.step(G, h, iterations=0)

    def test_gravity(self):
        # Compare the reduced solve with the ordinary one-rod Cartesian formula.
        m = chain([2], [1], 1)
        F0 = np.array([[0,1,0],[1,0,.4]])
        G = m.validate(F0.T@F0)
        for h in [.2,.1,.05]:
            H,T = m.step(G,h,transport=True)
            s = h*.4-.5*h*h
            u = np.array([(1-s*s)**.5,s])
            w = (u-F0[:,1])/h-h*F0[:,0]/2
            V = w-u*(w@u)
            assert_allclose(F0@T, np.column_stack([F0[:,0],u,V]), atol=1e-12)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Pinned([1,1], [(0,1)], [1])
        with self.assertRaises(ValueError):
            Pinned([1], [(0,1),(1,0)], [1,1])
        with self.assertRaises(ValueError):
            center(chain([1], [1], 1), -1)
        with self.assertRaises(ValueError):
            chain([1],[1]).validate(np.eye(4))


if __name__ == "__main__":
    unittest.main()

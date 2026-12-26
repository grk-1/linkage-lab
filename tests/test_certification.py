import random
import unittest
import numpy as np
from linkage_lab import certify, compare, verify_certificate, response_matrix
from linkage_lab.ambiguity import LIMBS
from linkage_lab.reduction import _mul, _det


class Certificates(unittest.TestCase):
    def test_invisible_modes_and_common_scale(self):
        # One leaf of mass 5 versus two with equal leaf frequency.
        a = dict(parents=[0, 1], masses=[1, 5], squared_lengths=[1, "1/5"], sensors=[1])
        b = dict(parents=[0, 1, 1], masses=[2, 6, 4],
                 squared_lengths=["1/2", "1/6", "1/4"], sensors=[1])
        self.assertTrue(compare(a, b)["equal"])
        witness = certify(a, b)
        self.assertTrue(witness["equal"])
        self.assertTrue(verify_certificate(a, b, witness))
        self.assertFalse(verify_certificate(a, b, dict(witness, retained=100)))

    def test_hidden_gauge(self):
        # A hidden branch with a delayed arm and a pendant substitution.
        def make(variant):
            p = [0, 1, 2, 3, 3, 4, 5, 3, 8, 9]
            p.extend([j+10 if j else 8 for j in LIMBS[variant]])
            return dict(parents=p, sensors=[6, 7, 10])
        a, b = make(0), make(1)
        self.assertTrue(certify(a, b)["equal"])
        self.assertTrue(compare(a, b)["equal"])
        b["squared_lengths"] = [1]*25+[2]
        self.assertFalse(certify(a, b)["equal"])
        self.assertFalse(compare(a, b)["equal"])

    def test_disconnected_and_dense(self):
        p = [0, 0, 2, 1, 3, 5, 2]
        a = dict(parents=p, sensors=[3, 1, 6, 7])
        self.assertTrue(certify(a, dict(a, parents=p+[0]))["equal"])
        self.assertFalse(certify(a, dict(a, sensors=[1, 3, 6, 7]))["equal"])
        rng = np.random.default_rng(127)
        n = len(p)
        D = np.eye(n)
        for i, v in enumerate(p):
            if v:
                D[i, v-1] = -1
        m, l = rng.uniform(.6, 1.5, (2, n))
        K = D.T@np.diag(2/l)@D
        idx = np.array(a["sensors"])-1
        a.update(masses=m, squared_lengths=l, theta=2)
        for t in (0., .25, 3.):
            W = np.diag(np.sqrt(m))
            G = (W@np.linalg.inv(K+t*W@W)@W)[np.ix_(idx, idx)]
            for f in (np.ones(len(idx)), rng.normal(size=(len(idx), 3))):
                np.testing.assert_allclose(response_matrix(a, t, f), G@f)

    def test_random_cross_check(self):
        rng = random.Random(357)
        for _ in range(65):
            n = rng.randint(1, 9)
            p = [rng.randrange(i) for i in range(1, n+1)]
            mark = rng.sample(range(1, n+1), rng.randint(1, n))
            a = dict(parents=p, sensors=mark, masses=[rng.randint(1, 4) for i in p],
                     squared_lengths=[rng.randint(1, 4) for i in p])
            perm = [0]+rng.sample(range(1, n+1), n)
            def reorder(x):
                return [x[perm.index(i)-1] for i in range(1, n+1)]
            b = dict(parents=reorder([perm[i] for i in p]), sensors=[perm[i] for i in mark],
                     masses=reorder(a["masses"]), squared_lengths=reorder(a["squared_lengths"]))
            self.assertTrue(certify(a, b)["equal"])
            b["squared_lengths"][rng.randrange(n)] += 1
            self.assertEqual(certify(a, b)["equal"], compare(a, b)["equal"])

    def test_packing_and_long_paths(self):
        p = list(range(60))
        a = dict(parents=p, sensors=[1, 60])
        self.assertTrue(certify(a, a)["equal"])
        x = tuple(i**10 for i in range(1, 72))
        y = tuple(2**i for i in range(36))
        self.assertEqual(_mul(x, y), tuple(np.convolve(np.array(x, object), np.array(y, object))))

    def test_principal_minor(self):
        for n in range(1, 12):
            p = [i//2 for i in range(1, n+1)]
            d = np.eye(n)
            weights = [{} for _ in p]
            for v, parent in enumerate(p[1:], 1):
                d[v, parent-1] = -1
                weights[v][parent-1] = weights[parent-1][v] = 1
            mat = d.T@d
            diag = [(int(x), 1) for x in mat.diagonal()]
            for group in (set(range(n)), set(range(1, n))):
                pol = _det(group, diag, weights)
                for t in range(3):
                    target = (mat+t*np.eye(n))[np.ix_(sorted(group), sorted(group))]
                    self.assertEqual(round(np.linalg.det(target)), sum(y*t**j for j, y in enumerate(pol)))

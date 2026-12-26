"""Independent dense powers, direct channel solves and confluence checks."""
from fractions import Fraction as F
import random
import unittest
import numpy as np

import linkage_lab as lab


def stiff(p, l2):
    d = np.eye(len(p))
    for i, v in enumerate(p):
        if v:
            d[i, v-1] = -1
    return d.T@np.diag(1/np.array(l2))@d


class Tomography(unittest.TestCase):
    def test_rational_all_weights(self):
        rng = random.Random(194)
        for n in range(1, 50):
            p = [0]+[rng.randrange(1, i) for i in range(2, n+1)]
            perm = [0]+rng.sample(range(1, n+1), n)
            p = [perm[p[perm.index(i)-1]] for i in range(1, n+1)]
            m = [rng.randint(1, 6) for _ in p]
            l = [F(rng.randint(1, 7), 3) for _ in p]
            plan = lab.moment_plan(p)
            self.assertEqual(plan["observations"], 2*n-1)
            y = lab.leaf_moments(p, m, l, theta="2/5")
            z = lab.recover_diagonal(p, y, theta="2/5")
            scale = F(m[p.index(0)])
            self.assertEqual(list(map(F, z["masses"])), [x/scale for x in m])
            self.assertEqual(list(map(F, z["squared_lengths"])), [x*scale for x in l])
            self.assertEqual(z["squared_entries"][p.index(0)], "0")

    def test_distances(self):
        for p in ([0], [0, 1, 2, 3, 4], [3, 3, 0, 2, 4, 2, 1, 4, 8, 6]):
            a = lab.moment_plan(p)
            q = lab.distance_tree(a["depths"], a["distances"])
            b = lab.moment_plan(q["parents"])
            for k in ("depths", "distances", "orders"):
                self.assertEqual(a[k], b[k])
        for d, e in [([2, 2], [1]), ([1, 1], [0]), ([1, 1], [4]), ([], [])]:
            with self.assertRaises(ValueError):
                lab.distance_tree(d, e)

    def test_indefinite_and_repeated(self):
        self.assertEqual(lab.recover_diagonal([0], [[-3]], physical=False)["diagonal"], ["-3"])
        with self.assertRaises(ValueError):
            lab.recover_diagonal([0], [[-3]])
        p = [0]+[1]*29
        rows = lab.leaf_moments(p)
        self.assertEqual(lab.recover_diagonal(p, rows)["masses"], ["1"]*30)
        rows[-1][1] = "1"
        with self.assertRaises(ValueError):
            lab.recover_diagonal(p, rows)

    def test_diagonal_dense(self):
        p = [3, 4, 4, 0, 1, 3, 3, 1]
        m = [1, 4, 25, 1, 16, 1, 9, 1]
        l2 = [5, 3, 1, 2, 3, 1, 1, 4]
        plan = lab.moment_plan(p)
        rows = lab.leaf_moments(p, m, l2)
        block = lab.moments(max(plan["orders"]), parents=p, masses=m,
                            squared_lengths=l2, sensors=plan["leaves"])
        for i, row in enumerate(rows):
            self.assertEqual(row, [block[j][i][i] for j in range(1, len(row)+1)])

    def test_matrix_noncommutation(self):
        rng = np.random.default_rng(1)
        for p in ([0], [2, 3, 4, 0], [0, 1, 1, 1, 2, 2, 3, 6, 8], [2, 0, 2, 1, 1, 3]):
            n, k = len(p), 3
            a, b = rng.normal(size=(2, n, k, k))
            a = .03*(a+a.transpose(0, 2, 1))
            b = .6*np.eye(k)+.04*(b+b.transpose(0, 2, 1))
            b[p.index(0)] = 0
            full = np.zeros((n, k, n, k))
            for i, v in enumerate(p):
                full[i, :, i] = a[i]
                if v:
                    full[i, :, v-1] = full[v-1, :, i] = -b[i]
            full = full.reshape(n*k, n*k)
            rows = lab.block_moments(p, a, b)
            plan = lab.moment_plan(p)
            for leaf, row in zip(plan["leaves"], rows):
                sl = slice((leaf-1)*k, leaf*k)
                for j, h in enumerate(row, 1):
                    np.testing.assert_allclose(np.linalg.matrix_power(full, j)[sl, sl], h, atol=1e-12)
            x = lab.recover_blocks(p, rows)
            np.testing.assert_allclose(x["diagonal"], a, atol=2e-10)
            np.testing.assert_allclose(x["bonds"], b, atol=2e-10)

    def test_block_rejection(self):
        with self.assertRaises(ValueError):
            lab.block_moments([0, 1], np.zeros((2, 2, 2)), [np.zeros((2, 2)), -np.eye(2)])
        with self.assertRaises(ValueError):
            lab.recover_blocks([0], [np.array([[[1, 2], [3, 4]]])])

    def test_shift_original_and_recovered_labels(self):
        for p in ([0, 1], [0, 1, 1], [0, 1, 2, 2, 2, 4, 4], [4, 4, 4, 0, 3, 3, 2, 2]):
            m = np.arange(1, len(p)+1)
            l = m[::-1]**2
            d = lab.channels(p, "1/4", m.tolist(), l.tolist(), theta=2)
            for shape in (None, p):
                x = lab.recover_shift(**d, theta=2, parents=shape)
                self.assertEqual(lab.channels(x["parents"], "1/4", x["masses"],
                                              x["squared_lengths"], 2), d)
                if shape is p:
                    np.testing.assert_allclose(list(map(lambda y: float(F(y)), x["masses"])),
                                               m/m[p.index(0)])

    def test_dense_two_shift(self):
        p = [0, 1, 1, 2, 2, 3, 3, 7, 7]
        n = len(p)
        m = np.linspace(.7, 1.5, n)
        l = np.linspace(.8, 1.4, n)
        s = .0625
        K = stiff(p, l)
        H = np.diag(np.sqrt(m))
        idx = np.array([1]+lab.moment_plan(p)["leaves"])-1
        y = [(H@np.linalg.inv(K+t*H@H)@H)[np.ix_(idx, idx)] for t in (0, s)]
        data = lab.compress_response(*y, s)
        own = lab.channels(p, s, m, l, exact=False)
        for k, v in data.items():
            np.testing.assert_allclose(v, own[k], atol=2e-13)
        bounds = lab.enclose_shift(p, **data, atol=1e-12, rtol=1e-10)
        for key, expected in [("masses", m/m[0]), ("squared_lengths", l*m[0])]:
            lo, hi = np.array(bounds[key]).T
            self.assertTrue(np.all((lo <= expected) & (expected <= hi)))
        with self.assertRaises(ValueError):
            lab.enclose_shift(p, **data, atol=1.)
        with self.assertRaises(ValueError):
            lab.channels([0, 1, 2], .2)

    def test_bad_data(self):
        for p in ([0, 0], [0, 3, 2], []):
            with self.assertRaises(ValueError):
                lab.moment_plan(p)
        with self.assertRaises(ValueError):
            lab.recover_diagonal([0, 1], [[1]])
        x = lab.channels([0, 1, 1, 1], 2)
        x["shifted"][0] = "2"
        with self.assertRaises(ValueError):
            lab.recover_shift(**x)

    def test_unordered_reduced(self):
        rng = np.random.default_rng(722)
        for p in ([0, 1], [0, 1, 2, 2, 2, 3, 3, 3], [0, 1, 1, 1, 2, 2, 3, 3, 6, 6],
                  [i//2 for i in range(1, 128)]):
            m, r = rng.uniform(.7, 1.4, (2, len(p)))
            s = [1]+rng.permutation(lab.moment_plan(p)["leaves"]).tolist()
            model = dict(parents=p, masses=m, squared_lengths=r, sensors=s)
            G = [lab.response_matrix(model, x, np.eye(len(s))) for x in [0., .05]]
            noisy = [g*rng.uniform(1-1e-9, 1+1e-9, g.shape) for g in G]
            fit = lab.infer_reduced(*noisy, .05, atol=1.e-6, shifted_atol=.00002)
            self.assertEqual(len(fit["parents"]), len(p))
            test = np.eye(len(s))
            for shift in (0., .05, .27):
                np.testing.assert_allclose(lab.response_matrix(model, shift, test),
                                           lab.response_matrix(fit, shift, test), rtol=.0001)

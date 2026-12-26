import unittest
import numpy as np
from linkage_lab import HingeTree, common_bar, fourbars


def setup(tree, seed=11):
    rng = np.random.default_rng(seed)
    frames, spins = [], []
    for k, r in zip(tree.sizes, tree.counts):
        q = np.linalg.qr(rng.normal(size=(k, k)))[0]
        q[:, 0] *= np.linalg.det(q)
        w = rng.normal(size=q.shape)/np.sqrt(k)
        w[r:, r:] = 0
        frames.append(q)
        spins.append(w-w.T)
    return tree.state(frames, spins)


class Mechanisms(unittest.TestCase):
    def setUp(self):
        self.tree = HingeTree([-1, 0, 0, 1, 1],
                              [[5, 4, 4, 4, 4], [3]*4, [1]*4, [1]*3, [2]*3])

    def test_matched_metric_semigroup(self):
        tree, a = self.tree, setup(self.tree)
        C = tree.cartesian()
        self.assertEqual(tree.dimension, a.joints()[0].size-len(C.B))
        for t in [-10, .1, 3.7, 50]:
            b = a.at(t)
            self.assertLess(b.residual(), 1.e-11)
            self.assertAlmostEqual(C.energy(*b.joints()), a.energy(), places=9)
            np.testing.assert_allclose(b.at(3-t).joints(), a.at(3).joints(), atol=2.e-12)
            np.testing.assert_allclose(C.momentum(*b.joints())[0],
                                       C.momentum(*a.joints())[0], atol=2.e-12)

    def test_direct_cartesian_projection_kick(self):
        a = setup(self.tree)
        x, v = a.joints()
        model = self.tree.cartesian()
        f = np.random.default_rng(44).normal(size=v.shape)
        kick = a.kick(1, lambda x: f)
        expected = model.project(x, v+np.linalg.solve(model.M, f))
        self.assertLess(kick.residual(), 1.e-12)
        np.testing.assert_allclose(kick.joints()[1], expected, atol=1.e-12)

    def test_rotating_subframes(self):
        a = setup(self.tree)
        rot = setup(self.tree, 700).frames
        blocks = [np.eye(k) for k in self.tree.sizes]
        for i, ch in enumerate(self.tree.children):
            if ch:
                r = self.tree.counts[i]
                blocks[i][r:, r:] = rot[ch[0]]
        g, w = [], []
        for i, j in enumerate(self.tree.parents):
            q = blocks[i]
            left = rot[self.tree.children[j][0]].T if i else np.eye(len(q))
            g.append(left@a.frames[i]@q)
            w.append(q.T@a._omega(i)@q)
        b = self.tree.state(g, w)
        np.testing.assert_allclose(a.at(7).joints(), b.at(7).joints(), atol=2.e-12)

    def test_anisotropic_reversibility_and_orders(self):
        t = HingeTree([-1, 0, 0], [[4, 6, 3, 3, 3], [1]*3, [2]*3])
        a = setup(t)
        self.assertFalse(t.explicit)
        with self.assertRaises(ValueError):
            a.at(1)
        g = np.arange(5)*.04
        C = t.cartesian()
        C.g = g
        def force(x):
            return C.M@np.broadcast_to(g, x.shape)
        x, v = a.joints()
        for _ in range(512):
            x, v = C.step(x, v, .18/512)
        errors = []
        for steps in (6, 12, 24):
            b = a
            for _ in range(steps):
                b = b.step(.18/steps, force)
            errors.append(np.linalg.norm(np.array(b.joints())-[x, v]))
            self.assertLess(b.residual(), 1.e-10)
            for _ in range(steps):
                b = b.step(-.18/steps, force)
            np.testing.assert_allclose(a.joints(), b.joints(), atol=2.e-11)
        self.assertGreater(errors[0]/errors[-1], 14)

    def test_incompatible_inputs(self):
        for parents, d in [([0], [[1, 1]]), ([-1, 0], [[1]*2]*2),
                           ([-1, 0], [[1, 3, 2], [1, 1]])]:
            with self.assertRaises(ValueError):
                HingeTree(parents, d)
        with self.assertRaises(ValueError):
            HingeTree([-1, 0], [[1, 2, 2], [3, 3]]).cartesian()
        with self.assertRaises(ValueError):
            self.tree.state([np.eye(2)], [np.eye(2)])

    def test_two_loop_compatibility_and_large_products(self):
        for t in [[1, 1, 1], [1, 2, 2], [3, 1, 3], [3, 7, 8]]:
            a = common_bar(1, [t, [1]*3], [1, 2], [[2, 4], [3, 6]])
            b = fourbars([1]+t+[1]*3, [1, 2, 4, 2, 6, 3])
            self.assertEqual(a["component_count"], len(b["components"]))
            self.assertEqual(a["any_integrable"], b["any_integrable"])
        g = common_bar(1, [[1]*3]*300, [2, 2], [[1, 1]]*300)
        self.assertEqual(g["component_count"], 3**300)
        self.assertFalse(g["any_integrable"])

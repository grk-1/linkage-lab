import json
from pathlib import Path
import unittest
from linkage_lab import mate, tree_spectrum, reconstruct
from linkage_lab.ambiguity import LIMBS
from linkage_lab.spectra import _children
import numpy as np


def matrix(p):
    B = np.eye(len(p), dtype=object)
    for j, i in enumerate(p):
        if i:
            B[j,i-1] = -1
    return B.T @ B


def signature(p):
    children, order = _children(p)
    rep = {}
    for v in reversed(order):
        rep[v] = tuple(sorted(rep[w] for w in children[v]))
    return rep[0]


class Mate(unittest.TestCase):
    def test_every_moment_perturbed(self):
        f = Path(__file__).resolve().parents[1] / "examples" / "mate.json"
        d = json.loads(f.read_text())
        p = d["parents"]
        q = mate(**d)["parents"]
        self.assertNotEqual(signature(p),signature(q))
        self.assertEqual(tree_spectrum(p),tree_spectrum(q))
        self.assertIsNone(mate(p,[7]))
        self.assertIsNone(mate([0,1,1]))
        self.assertIsNone(mate(LIMBS[1]))
        # Cayley-Hamilton on the direct sum needs at most 2n terms.
        A,C = matrix(p),matrix(q)
        A[:3,:3] += np.array([[4,2,1],[2,0,1],[1,1,-1]])
        C[:3,:3] += np.array([[4,2,1],[2,0,1],[1,1,-1]])
        Y = Z = np.eye(len(p), dtype=object)[:, :3]
        for _ in range(2*len(p)):
            self.assertTrue(np.array_equal(Y[:3], Z[:3]))
            Y,Z = A@Y,C@Z
        with self.assertRaises(ValueError):
            mate([0,0,1])

    def test_inverse_corruption(self):
        f = Path(__file__).resolve().parents[1] / "examples" / "inverse.json"
        d = json.loads(f.read_text())
        self.assertEqual(reconstruct(**d)["masses"], ["1"]*3)
        d["moments"][-1][0][0] += 1
        with self.assertRaises(ValueError):
            reconstruct(**d)

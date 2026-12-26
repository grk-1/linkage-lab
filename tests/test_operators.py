import unittest
from fractions import Fraction as F
from math import comb
import numpy as np
from linkage_lab import operators, terminals
from test_terminals import path


class Operators(unittest.TestCase):
    def test_shift_and_pivot(self):
        # Arbitrary diagonal, including an indefinite tree operator.
        d = path(6, 1)
        seq = [np.array(x,dtype=object) for x in d["moments"]]
        shifted = [sum(comb(i,j)*(-8)**(i-j)*seq[j] for j in range(i+1))
                   for i in range(len(seq))]
        ans = operators([a.tolist() for a in shifted])
        self.assertEqual(ans["n"],8)
        self.assertEqual(len(ans["solutions"]),3)
        self.assertEqual(len(terminals(d["moments"])["solutions"]),3)
        for sol in ans["solutions"]:
            self.assertEqual(sol["diagonal"],["0"]*8)
            self.assertTrue(all(F(c)>0 for c in sol["squared_entries"]))
            A = np.zeros((8,8))
            for (i,j),q in zip(sol["edges"],sol["squared_entries"]):
                A[i,j] = A[j,i] = -float(F(q))**.5
            for j,H in enumerate(shifted):
                np.testing.assert_allclose(np.linalg.matrix_power(A,j)[:2,:2],
                                           H.astype(float),rtol=1e-11,atol=1e-9)

    def test_known(self):
        P = [[1,0],[0,1]]
        seq = [P, [[-1,-2],[-2,3]], [[5,-4],[-4,13]]]
        sol = operators(seq)["solutions"]
        self.assertEqual(len(sol),1)
        self.assertEqual(sol[0]["squared_entries"],["4"])
        self.assertEqual(sol[0]["diagonal"],["-1","3"])
        with self.assertRaises(ValueError):
            operators(seq[:2])
        with self.assertRaises(ValueError):
            operators([P,seq[1],[[5,-3],[-3,13]]])

    def test_paths(self):
        for b in range(2,8):
            for h in range(4):
                q = path(b,h)
                ans = operators(q["moments"])
                self.assertEqual(ans["n"],b+h+1)
                self.assertEqual(len(ans["solutions"]),1+(b-2)//(h+1) if h else 1)
        with self.assertRaises(ValueError):
            operators([[[1]],[[2]],[[4]]])
        self.assertEqual(terminals([[[1]],[[2]],[[4]]])["n"],1)

import unittest
from itertools import product
from linkage_lab import unit_choices, unit_design, compare
from linkage_lab.ambiguity import LIMBS
from linkage_lab.unit import _lists, _green, _separator, _traces, _shape, _parts


def planted_copies(count):
    p = []
    for j in range(count):
        offset = len(p)
        p.append(offset-15 if j else 0)
        p += [i+offset for i in LIMBS[j%2][1:]]
    return p


class Unit(unittest.TestCase):
    def test_pair(self):
        alt = unit_choices(LIMBS[0])["alternatives"]
        self.assertEqual(len(alt), 1)
        self.assertTrue(alt[0]["same_spectrum"])
        self.assertTrue(compare(dict(parents=LIMBS[0],sensors=[1]),
                                dict(parents=alt[0]["parents"],sensors=[1]))["equal"])
        self.assertEqual(unit_choices(LIMBS[0], [2])["alternatives"], [])

    def test_repeated_pieces(self):
        result = unit_design(planted_copies(80),15,16)
        self.assertEqual(result["separating_vertices"],list(range(1,1281,16)))
        self.assertEqual(result["ambiguous_piece_copies"],80)
        self.assertEqual(len(result["sensors"]),160)
        self.assertEqual(len(unit_design(planted_copies(2),15,10)["sensors"]),32)

    def test_linear_feasibility(self):
        for rows in [[(1,2),(-2,1),(0,1)],[(1,0),(0,1),(-1,-1)],[(0,0)],[(3,2),(1,-1)]]:
            v = _separator(set(rows),2)
            def good(x,y):
                return all(a*x+b*y>0 for a,b in rows)
            self.assertEqual(v is not None,any(good(*p) for p in product(range(-9,10),repeat=2)))
            if v is not None:
                self.assertTrue(good(*v))

    def test_integer_encoding(self):
        # Matrix tests use completely separate integer powers and matrix multiplication.
        p = [0,1,1,3,4,3,6,7,7]
        names, children = _parts(p, 9)[0]
        t, order = _shape(1,children,names)
        s,_,ev = _lists({9:[t]},9)
        R = _green(t,ev)
        A = [[(1+len(children[i])) if i==j else -int(i==p[j-1] or j==p[i-1])
              for j in order] for i in order]
        def mul(X,Y):
            return [[sum(a*b for a,b in zip(r,c)) for c in zip(*Y)] for r in X]
        I = [[int(i==j) for j in order] for i in order]
        X = I
        for tr in _traces(t,s,ev,24):
            X = mul(X,A)
            self.assertEqual(sum(row[i] for i,row in enumerate(X)),tr)
        for i in range(len(A)):
            A[i][i] += s
        self.assertEqual(mul(A,R),I)

    def test_invalid(self):
        for p in ([], [0,0],[1,0]):
            with self.assertRaises(ValueError):
                unit_choices(p)
        with self.assertRaises(ValueError):
            unit_design([0,1],0)
        self.assertEqual(unit_choices([0,1,1,2,4,3,5], [1,4])["alternatives"],[])


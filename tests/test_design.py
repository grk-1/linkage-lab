from fractions import Fraction
import unittest
from itertools import combinations
from math import factorial
import numpy as np
from numpy.testing import assert_allclose

from examples.census import trees, encode
from linkage_lab import (synthesize, design, moments, compare, mate, reconstruct,
                         terminals, surfaces, verify_surfaces, verify_planar)
from linkage_lab.ambiguity import LIMBS


def spectrum(p):
    D = np.eye(len(p))
    for i, j in enumerate(p):
        if j:
            D[i, j-1] = -1
    rng = np.random.default_rng(81)
    B = D*rng.uniform(.7,1.8,len(p))[:,None]*rng.uniform(.7,1.8,len(p))
    val, vec = np.linalg.eigh(B.T@B)
    vec *= np.sign(vec[p.index(0)])
    return val, vec


class Design(unittest.TestCase):
    def test_factorials_and_minimality(self):
        for n in range(1,9):
            count = 0
            for T in trees(n):
                p = encode(T)
                info = design(p)
                count += info["cyclic_fixed_shape"]
                best = info["minimum_generic_sensors"]
                self.assertEqual(design(p,best)["generic_marked_count"],1)
                if len(best) > 1:
                    for S in combinations(range(2,n+1),len(best)-2):
                        self.assertGreater(design(p,S)["generic_marked_count"],1)
            self.assertEqual(count,factorial(n-1))

    def test_all_alternatives(self):
        # Distinguish weighted isomorphism types recursively.
        def code(model, parent=0):
            return tuple(sorted((round(model["masses"][i],10),code(model,i+1))
                                for i,p in enumerate(model["parents"]) if p == parent))
        vals = [1., 1.9, 3., 4.2, 7., 8.]
        w = np.arange(1,7)/21
        seen = set()
        for i in range(120):
            model = synthesize(vals,w,index=i)
            self.assertLess(model["residual"],1e-11)
            seen.add(code(model))
        self.assertEqual(len(seen),120)
        with self.assertRaises(ValueError):
            synthesize(vals,w,index=120)

    def test_fixed_tree(self):
        for n in range(1,9):
            for T in trees(n):
                p = encode(T)
                d = synthesize(np.arange(1,n+1),np.ones(n)/n,parents=p,theta=3.)
                self.assertEqual(d["parents"],list(p))
                self.assertLess(d["residual"],1e-10)
        model = synthesize([1,2,5],[.1,.2,.7],parents=[3,3,0])
        self.assertEqual(model["sensors"],[3])

    def test_marked_inverse(self):
        for p in ([0,1,1,2,2,3,6,6], [0,1,2,3,3,3,6,7,7], [3,1,0,3,2,4,3]):
            val, vec = spectrum(p)
            info = design(p)
            a = info["root"]
            for S in ([a],info["minimum_generic_sensors"],[a, len(p)]):
                S = [a]+[u for u in S if u != a]
                rows = vec[np.array(S[1:],int)-1]
                count = design(p,S)["generic_marked_count"]
                for i in {0,count-1}:
                    r = synthesize(val,vec[a-1]**2,marked=rows,index=i)
                    self.assertEqual(r["count"],count)
                    self.assertLess(r["residual"],1e-8)

    def test_bad_data(self):
        for vals,w in [([0],[1]),([1,1],[.5,.5]),([1],[1.01]),([1,2],[1,0])]:
            with self.assertRaises(ValueError):
                synthesize(vals,w)
        with self.assertRaises(ValueError):
            synthesize([1,2],[.5,.5],marked=[[1,0]])
        with self.assertRaises(ValueError):
            design([0,0])


class Certificates(unittest.TestCase):
    def test_replay(self):
        for n in (5,9,28):
            e = [(0,2),(2,3),(3,4),(1,4)]
            e += [(v,k) for v in range(5,n) for k in (v-2,v-1)]
            r = surfaces(n,e,[0,1])
            self.assertTrue(verify_surfaces(n,e,[0,1],r))
            self.assertEqual(len(r["witnesses"][0]["basis"]),2*n-6)
            r["witnesses"][0]["order"].reverse()
            self.assertFalse(verify_surfaces(n,e,[0,1],r))
            r["graph"]["complete_rational"] = 0
            self.assertFalse(verify_planar(n,e,[0,1],r["graph"]))

    def test_all_small(self):
        n = 6
        pairs = list(combinations(range(n),2))[1:]
        count = 0
        for edges in combinations(pairs,6):
            r = surfaces(n,edges,[0,1])
            if r["witnesses"]:
                self.assertTrue(verify_surfaces(n,edges,[0,1],r))
                count += 1
        self.assertGreater(count,200)

    def test_exact_comparison(self):
        p = [0,1,2,2]+[q+4 if q else 3 for q in LIMBS[0]]
        other = mate(p,[1,2,3,4])
        a = dict(parents=p,sensors=[1,2,3,4])
        b = dict(a,parents=other["parents"])
        self.assertTrue(compare(a,b)["equal"])
        x = compare(a,dict(b,masses=[1]*19+[2]))
        self.assertFalse(x["equal"])
        self.assertGreater(x["order"],2)

    def test_irrational(self):
        x = dict(parents=[0,1,1],sensors=[1,2],masses=[1,3,2])
        y = dict(x,masses=[7,21,14],theta=7)
        self.assertTrue(compare(x,y)["equal"])
        with self.assertRaises(ValueError):
            moments(3,**x)
        self.assertEqual(moments(3,**x,signed_squares=True)[1][0][1],"-1/3")

    def test_rational_round_trip(self):
        p = [0,1,2,3,3,1,6,7,8,6,10,11,12,13,12,15]
        m = [i*i for i in range(1,17)]
        S = [i for i in range(1,17) if i not in p]
        args = dict(parents=p,masses=m,squared_lengths=["1/3"]*16)
        x = moments(31,**args,sensors=[1]+S)
        self.assertEqual(sorted(map(int,reconstruct(x)["masses"])),m)
        models = terminals(moments(31,**args,sensors=S),n=16)
        self.assertTrue(any(sorted(map(Fraction,r["masses"]))==m for r in models["solutions"]))


        for r in models["solutions"]:
            self.assertEqual(r["masses"][r["first"]],"1")
            # Reorient edges at the candidate, then check every sensor pair
            # through a rational forward model independent of the recovery.
            adj = [[] for _ in p]
            l2 = [None]*len(p)
            par = [None]*len(p)
            for (u,v),ell in zip(r["edges"],r["squared_lengths"]):
                if u == -1:
                    par[v],l2[v] = 0,ell
                else:
                    adj[u].append((v,ell))
                    adj[v].append((u,ell))
            queue = [r["first"]]
            for i in queue:
                for k,ell in adj[i]:
                    if par[k] is None:
                        par[k],l2[k] = i+1,ell
                        queue.append(k)
            other = dict(parents=par, masses=r["masses"],squared_lengths=l2,
                         sensors=list(range(1,len(S)+1)))
            self.assertTrue(compare(dict(args,sensors=S),other)["equal"])


class Closed(unittest.TestCase):
    def test_lines(self):
        from linkage_lab import fourbars
        d = fourbars([1]*7,[2,1,3,6,5,10])
        self.assertEqual(len(d["components"]),9)
        self.assertEqual(sum(i["complete_meromorphic"] for i in d["components"]),1)
        self.assertFalse(fourbars([1]*7,[2,1,3,6,5,11])["any_integrable"])

    def test_conics(self):
        from linkage_lab import fourbars
        d = fourbars([4,9,4,9,25,4,25],[1]*6)
        self.assertEqual(len(d["components"]),4)
        self.assertTrue(d["any_integrable"])
        self.assertFalse(fourbars([4,4,9,9,25,25,4],[1]*6)["any_integrable"])
        self.assertEqual(len(fourbars(range(1,8),[1]*6)["components"]),1)


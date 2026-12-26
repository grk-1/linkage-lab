import unittest
from importlib.util import find_spec
from itertools import product
import numpy as np

import linkage_lab as ll


class Sections(unittest.TestCase):
    def test_tensor_trace_against_complement(self):
        # Independently expand in a full symmetric tangent basis.
        for g in (0., .6):
            M = ll.Pinned([1.,2.,1.], [(0,1),(0,2),(2,3),(1,2)], [1.,1.,1.,2**.5], g)
            P = ll.GramProfile(M, 4.)
            n = P.p
            x = np.eye(n*n).reshape(-1,n,n)
            U,s,V = np.linalg.svd(P.project(x).reshape(n*n,-1))
            F = V[s>.5].reshape(P.d,n,n)
            abc = np.einsum("aij,bjk,cki->abc", F,F,F,optimize=True)
            linear = np.einsum("aij,ij->a", F,P.linear)+np.einsum("abb->a",abc)
            np.testing.assert_allclose(P.coefficients(),[linear@linear,2/3*np.sum(abc**2)],
                                       atol=2e-10)

    def test_tree_closure_and_orientation_range(self):
        for p in ([0],[2,0,2,3,3,1],[0,1,1,2,4,4,4,0],list(range(6))):
            n = len(p)
            C = ll.Pinned(list(range(1,n+1)), [(a,i) for i,a in enumerate(p,1)], [1]*n)
            v = ll.GramProfile(C, 2.).profile(5*n)
            y = ll.tree_profile(p,5*n,list(range(1,n+1)))
            self.assertAlmostEqual(v["variance"],y["variance"])
            values = []
            for seq in product(*[([i,a] if a else [i]) for i,a in enumerate(p,1)]):
                values.append(sum(seq.count(j)*(seq.count(j)-1)//2 for j in set(seq)))
            self.assertEqual(max(values),y["overlap_supremum"])
            self.assertEqual(min(values),0)
        self.assertEqual(ll.tree_profile([0,1,1],10,rational=True)["overlap"],"5/4")

    def test_large_star(self):
        r = ll.tree_profile([0]+[1]*9999,10**12)
        self.assertEqual(r["overlap_supremum"],9999*5000)

    def test_scaled_coordinates(self):
        E = [(0,2),(2,3),(3,4),(4,5),(5,6),(6,1),(2,5),(3,6)]
        pins = {0:(-.5,-.5),1:(1.,1.)}
        cert = ll.surfaces(7,iter(E),[0,1])
        self.assertTrue(ll.verify_surfaces(7,iter(E),[0,1],cert))
        w, = cert["witnesses"]
        def point(z):
            return ll.short_sheet(w,pins,[2.+z,.8j],.08)
        y = point(0.)
        q = {**pins, **dict(zip(y["vertices"], y["null_coordinates"]))}
        for i,(a,b) in enumerate(w["basis"]):
            v = np.prod(np.array(q[a])-q[b])
            self.assertLess(abs(v-.08**w["squared_length_exponents"][i]),1.e-12)
        approx = (point(1.e-5)["scaled"]-point(-1.e-5)["scaled"])/2.e-5
        np.testing.assert_allclose(approx,y["scaled_derivatives"][:,0],atol=1.e-8)
        self.assertLess(ll.short_sheet(w,pins,[2.,.8j],0)["relative_residual"],1e-12)


class Tangent(unittest.TestCase):
    def setUp(self):
        self.C = ll.Constraints([[3., 1.2],[1.2, 2.]], np.eye(2), [1.,1.],
                                acceleration=[0.,0.,-.7])
        self.x = np.eye(2,3)
        self.v = self.C.velocity(self.x,1.,rng=19)

    def family(self, h):
        x,v = self.x,self.v
        c,s = np.cos(h),np.sin(h)
        U = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        return x@U,v@U

    def test_block_and_symplectic(self):
        U = np.array([[0,0,1],[0,0,0],[-1,0,0]])
        x,v,C = self.x,self.v,self.C
        dx,dv = np.stack([x@U,x*0]), np.stack([v@U,v])
        y,w,(dy,dw) = C.step(x,v,.01,tangent=(dx,dv))
        def omega(a,b):
            return np.sum(a[0]*(C.M@b[1])-a[1]*(C.M@b[0]))
        self.assertAlmostEqual(omega(dx,dv),omega(dy,dw),places=10)
        h = 2.e-6
        plus,minus = (np.asarray(C.step(*self.family(d),.01)) for d in (h,-h))
        np.testing.assert_allclose([dy[0],dw[0]],(plus-minus)/(2*h),atol=2e-8)
        z,q,(du,dp) = C.step(y,w,-.01,tangent=(dy,dw))
        np.testing.assert_allclose([du,dp],[dx,dv],atol=1.e-11)

    @unittest.skipUnless(find_spec("scipy"), "optional SciPy integration")
    def test_complex_return(self):
        C,x,v = self.C,self.x,self.v
        path = [0., .1j, .12+.13j, .2]
        R = np.array([[0,0,1],[0,0,0],[-1,0,0]])
        q = C.continue_path(x,v,path,tangent=(x@R,v@R))
        h = 2.e-6
        a,b = [C.continue_path(*self.family(j),[0.,.2]) for j in (h,-h)]
        for i,k in enumerate(("x","v")):
            np.testing.assert_allclose((a[k]-b[k])/(2*h),q["tangent"][i],atol=1e-8)
        rev = C.continue_path(q["x"],q["v"],path[::-1])
        np.testing.assert_allclose(rev["x"],x,atol=1e-10)

    def test_brackets(self):
        self.assertEqual(ll.poisson({(1,0):1},{(0,1):1},shifts=[(1,0)],scales=[-1]),
                         {(1,0):-1})
        self.assertEqual(ll.poisson({(-1,0):1},{(0,-1):1}),{(-2,-2):1})
        a,b,c = {(2,0,1,3):1}, {(1,3,0,2):2}, {(-2,0,1,-1):3}
        out = {}
        for f,g,h in [(a,b,c),(b,c,a),(c,a,b)]:
            for k,v in ll.poisson(f,ll.poisson(g,h)).items():
                out[k] = out.get(k,0)+v
        self.assertFalse(any(out.values()))

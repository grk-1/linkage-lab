"""Continuous rational verification, a separate grid LP, and an analytic half-line."""
from fractions import Fraction as Q
import json
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from linkage_lab import SpectralRecovery, RelativePredictor, optimal_shifts


def comparison(intervals, shifts, target, errors, mass):
    p = SpectralRecovery.resolvent(intervals, shifts, target, relative=errors, mass=mass)
    start = perf_counter()
    w = p.solve("1e-6")
    solve = perf_counter()-start
    start = perf_counter()
    assert p.verify(w)
    replay = perf_counter()-start
    # Independent HiGHS LP. Variables are masses of two candidate spectra.
    # Maximize their target difference with sum normalized to 1.
    x = np.unique(np.hstack([np.linspace(a,b,2001) for a,b in intervals]))
    f = np.ones_like(x) if target is None else 1/(x+target)
    F = 1/(x[None,:]+np.array(shifts)[:,None])
    e = np.array(errors,float)[:,None]*F
    A = np.block([[F-e, -F-e], [-F-e, F-e]])
    eq = [np.r_[f,f]]
    if mass:
        eq.append(np.r_[np.ones_like(x),-np.ones_like(x)])
    start = perf_counter()
    lp = linprog(np.r_[-f,f], A_ub=A, b_ub=np.zeros(len(A)), A_eq=eq,
                 b_eq=[1]+[0]*int(mass), method="highs",
                 options={"dual_feasibility_tolerance": 1.e-10, "primal_feasibility_tolerance": 1.e-10})
    grid = perf_counter()-start
    assert lp.success and -lp.fun <= float(w.upper)+1.e-8
    # Guaranteed error of the noise-free linear rule if applied blindly.
    if target is not None:
        nominal = RelativePredictor((x.min(),x.max()), [[1]], shifts, [[[0]]]*len(shifts))
        coeffs = nominal.weights([target])[0]
        baseline_grid = np.max((abs(f-coeffs[0]-coeffs[1:]@F)+abs(coeffs[1:])@e)/f)
    else:
        baseline_grid = None
    return dict(intervals=intervals, shifts=shifts, target=target, relative=errors,
                known_mass=mass, lower=float(w.lower), upper=float(w.upper),
                nominal_grid=baseline_grid, lp_grid=float(-lp.fun), size=len(x),
                seconds=dict(exact=solve, replay=replay, grid=grid),
                certificate=dict(lower=str(w.lower), upper=str(w.upper),
                                 weights=list(map(str,w.weights)),
                                 atoms=[list(map(str,t)) for t in w.atoms]))


def infinite():
    # A constant term plus fractional powers with different PSD residues.
    # The common spectrum has no finite upper bound or finite total mass.
    C = np.array([[3.,.2],[.2,.4]])
    S = np.array([[2.,1.],[1.,1.]])
    D = np.array([[1.,-1.],[-1.,1.]])
    def measure(s):
        return C+s**(-.75)*S+s**(-.34)*D
    bands, window = (0, np.inf), (1.e-6, 1.e6)
    des = optimal_shifts(bands, window, 15)
    grid = np.unique(np.r_[np.geomspace(*window,1201),des.peak_shifts])
    truth = np.stack([measure(s) for s in grid])
    L = np.linalg.inv(np.linalg.cholesky(truth))
    def score(nodes):
        predictor = RelativePredictor(bands,None,nodes,[measure(s) for s in nodes])
        eig = np.linalg.eigvalsh(L@(predictor(grid)-truth)@L.transpose(0,2,1))
        return dict(radius=max(predictor.radius(grid)), error=float(abs(eig).max()))
    out = dict(designed=score(des.shifts), geometric=score(np.geomspace(*window,15)))
    assert out["designed"]["error"] < des.upper+1.e-10
    return out


if __name__ == "__main__":
    print(json.dumps({
        "noisy": comparison([(0,8)],[1,2,3,9],4,[".0001",".02",".0002",".0001"],True),
        "gap": comparison([(0,1),(5,8)],[1,2,3,9],4,[".0001",".02",".0002",".0001"],True),
        "mass": comparison([(0,10)],[1,3,5],None,[".001"]*3,False),
        "halfline": infinite()}, indent=2))

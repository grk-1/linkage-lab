"""One budget and a common data record for all estimators, with state Galerkin separately."""
import json
import networkx as nx
from sklearn.datasets import load_digits
from time import perf_counter
from fractions import Fraction as Q
import numpy as np
from scipy.linalg import orth, eigvalsh
from linkage_lab import SchurSweep, compile_sweep, optimal_shifts, MixedBounds, RelativePredictor
from linkage_lab.ports import _arr, _solve, _eye
from .prediction import graph, err, projection, loewner


def run(A, B):
    n = len(A)
    A, B = _arr(A)/int(np.linalg.norm(A, np.inf)), _arr(B)
    opt = optimal_shifts((0, 1), (.0001, 2), 8)
    nodes = [Q(float(x)).limit_denominator(500000) for x in opt.shifts]
    grid = np.unique(np.r_[np.geomspace(.0001, 2, 401), opt.peak_shifts])
    t0 = perf_counter()
    states = [_solve(A+s*_eye(n), B) for s in nodes]
    values = [B.T@z for z in states]
    t1 = perf_counter()
    fit = MixedBounds(B.T@B, (0, 1), full=zip(nodes, values))
    t2 = perf_counter()
    X = compile_sweep(fit.first)(grid)
    Y = compile_sweep(fit.second)(grid)
    t3 = perf_counter()
    mean = 2*np.linalg.inv(np.linalg.inv(X)+np.linalg.inv(Y))
    kappa = np.array([eigvalsh(x, y) for x, y in zip(X, Y)])
    radii = np.max(abs((kappa-1)/(kappa+1)), axis=1)
    S, f = np.array(nodes, float), np.array(values, float)
    A, B = np.array(A, float), np.array(B, float)
    truth = projection(A, B, grid)
    def assess(prediction):
        return dict(held_out=err(prediction, truth),
                    compatible=max(err(prediction, X), err(prediction, Y)))
    t4 = perf_counter()
    L, _ = loewner(S, f, grid)
    L1, _ = loewner(S, B.T@B-S[:, None, None]*f, grid)
    L1 = (B.T@B-L1)/grid[:, None, None]
    t5 = perf_counter()
    nominal = RelativePredictor((0, 1), B.T@B, S, f)
    baseline = nominal(grid)
    t6 = perf_counter()
    U = orth(np.column_stack(states).astype(float))
    gal = projection(U.T@A@U, U.T@B, grid)
    t7 = perf_counter()
    sweeper = SchurSweep((0, 1), B.T@B, S, f)
    fast = sweeper(grid)
    t8 = perf_counter()
    # Compare both endpoints with the independent rational construction.
    lo, hi = sweeper.bounds(grid)
    flip = np.prod(S-grid[:, None], axis=1) < 0
    gap = max(err(lo, np.where(flip[:,None,None], X, Y)),
              err(hi, np.where(flip[:,None,None], Y, X)))
    assert gap < 1.e-7  # numerical regression threshold, not a certificate
    assert np.max(abs(mean-mean.transpose(0, 2, 1)))/np.max(abs(mean)) < 1e-9
    assert abs(assess(mean)["compatible"]-max(radii)) < 1e-9
    assert assess(mean)["held_out"] <= max(radii)+1.e-9
    return dict(shifts=list(map(str, nodes)), fit_order=fit.order,
                harmonic=assess(mean), schur=assess(fast), endpoint_difference=gap, arithmetic=assess((X+Y)/2),
                loewner=assess(L), shifted_loewner=assess(L1), linear=assess(baseline),
                state_galerkin=err(gal, truth), grid=len(grid),
                seconds=dict(rational_solves=t1-t0, exact_fit=t2-t1,
                             compile_and_sweep=t3-t2, two_loewner=t5-t4,
                             linear=t6-t5, projection=t7-t6, schur=t8-t7))


if __name__ == "__main__":
    x, y = load_digits(return_X_y=True)
    x = x.astype(int)
    print(json.dumps(dict(karate=run(*graph(nx.karate_club_graph())),
                          digits=run(x.T@x, x.T@(y[:, None] == np.arange(4)))), indent=2))

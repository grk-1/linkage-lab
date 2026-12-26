"""Matched frequency prediction on empirical graphs and an image Gram matrix.

Run with [comparisons]. Public sample datasets are loaded locally by
upstream packages. No topology, labels or images enter an estimator.
"""
from fractions import Fraction as Q
from time import perf_counter
import json
import platform
import argparse
import numpy as np
import scipy
from scipy.linalg import eigvalsh, orth
import networkx as nx
import sklearn
from sklearn.datasets import load_digits
from linkage_lab import (AdaptiveReadings, DirectionalReadings, MixedBounds,
                         ProbeBounds, optimal_shifts, relative_radius,
                         RelativePredictor, extremal_pair)
from linkage_lab.ports import _eye, _solve, _arr


def err(x, truth):
    return float(max(np.max(abs(eigvalsh((y+y.T)/2-z, z))) for y, z in zip(x, truth)))


def loewner(nodes, values, test):
    # Interlace the two sets. Loewner pencil formed from the full matrices.
    s, t = nodes[::2], nodes[1::2]
    x, y = values[::2], values[1::2]
    H = np.block([[(r-l)/(u-v) for v, r in zip(t, y)] for u, l in zip(s, x)])
    K = np.block([[(u*l-v*r)/(u-v) for v, r in zip(t, y)] for u, l in zip(s, x)])
    left, right = np.hstack(list(y)), np.vstack(list(x))
    U, d, _ = np.linalg.svd(np.column_stack((H, K)), full_matrices=False)
    V, e, _ = np.linalg.svd(np.column_stack((H.T, K.T)), full_matrices=False)
    r = min(sum(d > 1e-12*d[0]), sum(e > 1e-12*e[0]))
    U, V = U[:, :r], V[:, :r]
    L, F = left@V, U.T@right
    C, D = U.T@K@V, U.T@H@V
    pred = np.stack([L@np.linalg.solve(C+a*D, F) for a in test])
    return (pred+pred.transpose(0, 2, 1))/2, int(r)


def projection(A, B, shifts):
    d, W = np.linalg.eigh(A)
    U = W.T@B
    return np.stack([U.T@(U/(d[:, None]+s)) for s in shifts])


def compare(A, B):
    # SPD transform with spectral upper bound by max absolute row sum.
    upper = float(np.linalg.norm(A, np.inf))
    A = A/upper
    band, window = (0., 1.), (1.e-4, 2.)
    n = 8
    opt = optimal_shifts(band, window, n)
    test = np.unique(np.r_[np.geomspace(*window, 401), opt.peak_shifts])
    truth = projection(A, B, test)
    result = dict(states=len(A), p=B.shape[1], readings=n, upper=upper,
                  design_bracket=[opt.lower, opt.upper])
    for label, nodes in [("optimal", np.array(opt.shifts)), ("geometric", np.geomspace(*window, n))]:
        solves = [np.linalg.solve(A+t*np.eye(len(A)), B) for t in nodes]
        values = np.array([B.T@v for v in solves])
        pred = RelativePredictor(band, B.T@B, nodes, values)
        score = err(pred(test), truth)
        radius = np.max(relative_radius(band, nodes, test))
        assert score <= radius+1.e-9
        base, order = loewner(nodes, values, test)
        # A second realization incorporates M using M-sR as the transfer.
        shifted, rank = loewner(nodes, B.T@B-nodes[:, None, None]*values, test)
        alt = (B.T@B-shifted)/test[:, None, None]
        Qm = orth(np.column_stack(solves))
        gal = projection(Qm.T@A@Qm, Qm.T@B, test)
        pair = extremal_pair(band, nodes)
        def spectral(t):
            return np.stack([np.sum(w/(x+t[:, None]), axis=1) for x, w in pair])
        minus, plus = spectral(test)
        assert np.max(np.ptp(spectral(nodes), axis=0)/spectral(nodes)[0]) < 1e-10
        assert np.max(abs(abs(plus-minus)/(plus+minus)-pred.radius(test))) < 1e-10
        result[label] = dict(grid_radius=float(radius), grid_relative=score,
                            loewner=err(base, truth), loewner_order=order,
                            shifted_loewner=err(alt, truth), shifted_order=rank,
                            galerkin=err(gal, truth), state_basis=Qm.shape[1],
                            max_l1=float(max(np.sum(abs(pred.weights(test)), axis=1))))
    return result


def graph(G):
    A = nx.laplacian_matrix(G, nodelist=list(G)).toarray()
    return A, np.eye(len(G), dtype=int)[:, [0, 1, 2, -1]]


def identify(G, matched=False):
    A, B = map(_arr, graph(G))
    n = len(A)
    upper = int(2*max(A.diagonal())+1)
    band, M = (0, upper), B.T@B
    def direct(s):
        return B.T@_solve(A+Q(s)*_eye(n), B)
    q = AdaptiveReadings(M, band)
    count, seconds, schedule = 0, 0., []
    start = perf_counter()
    while not q.identified:
        k = count+2
        root = (k+Q(1, k))/2 if matched else Q(k)
        plan = q.next(root)
        schedule.append(plan.shift)
        start_solve = perf_counter()
        rhs = (B@plan.direction)[:, None]
        z = _solve(A+plan.shift*_eye(n), rhs)
        y = B.T@z
        seconds += perf_counter()-start_solve
        q = q.extend(plan, y[:, 0])
        count += 1
        assert count <= 2*n-B.shape[1]+1
    elapsed = perf_counter()-start
    for s in (Q(17, 13), 1234):
        assert np.all(q.fit.soft(s) == direct(s))
    # Independent observability rank via exact integer powers.
    import flint
    def rank(m):
        return flint.fmpz_mat([[int(x) for x in r] for r in m]).rank()
    Krylov, block = B, B
    depth = 1
    while True:
        block = A@block
        K = np.column_stack([Krylov, block])
        if rank(K) == rank(Krylov):
            break
        Krylov = K
        depth += 1
    true_order = rank(Krylov)
    assert q.fit.order == true_order and count == 2*true_order-len(M)+1
    score = dict(order=true_order, block_depth=depth, solves=count, p=len(M),
                 seconds=elapsed, oracle_seconds=seconds, full_rhs=2*depth*len(M))
    if matched:
        # Original fixed generic design at precisely the same physical shifts.
        rng = np.random.default_rng(606)
        start = perf_counter()
        data = []
        for k, s in enumerate(schedule, 2):
            v = _arr(rng.integers(-100, 101, len(M)))
            ans = B.T@_solve(A+s*_eye(n), (B@v)[:, None])
            data.append(((k-Q(1, k))/2, v, ans[:, 0]))
        old = DirectionalReadings(M, band, data, offset=-1)
        score["generic_seconds"] = perf_counter()-start
        score["generic_identified"] = old.identified
        if old.identified:
            assert np.all(old.fit.soft(1234) == direct(1234))
        shifts = schedule[:2*depth]
        full = [direct(s) for s in shifts]
        fit = ProbeBounds.from_values(M, band, shifts, full)
        assert fit.identified and np.all(fit.soft(1234) == direct(1234))
    return score


def mixed(G):
    A, B = map(_arr, graph(G))
    n, p = B.shape
    band = (0, 2*max(A.diagonal())+1)
    def x(s):
        return _solve(A+s*_eye(n), B)
    probes = []
    for i, s in enumerate((1, 5, 80)):
        z = x(s)[:, i]
        probes.append((s, _eye(p)[:, i], B.T@z, z@z))
    ans = []
    for k in (2, 3, 4):
        full = [(s, B.T@x(s)) for s in (2, 12, 30, 150)[:k]]
        fit = MixedBounds(B.T@B, band, full=full, probes=probes)
        test = [Q(1, 2), 8, 45, 350]
        truth = [np.array(B.T@x(s), float) for s in test]
        lo, hi = map(np.array, zip(*(fit.bounds(s) for s in test)))
        for t, l, u in zip(test, lo, hi):
            witness = fit.witness(t, (l+u)/2)
            assert np.all(witness(t) == (l+u)/2)
            assert all(np.all(witness(s) == R) for s, R in full)
            assert all(np.all(witness(s)@v == y) for s, v, y, _ in probes)
        vals = [max(eigvalsh(np.array(u,float), np.array(l,float))) for l,u in zip(lo,hi)]
        ans.append(dict(full=k, probes=3, order=fit.order, endpoints=[fit.first.order,fit.second.order],
                        conditional_relative=float((max(vals)-1)/(max(vals)+1)),
                        arithmetic_midpoint=err(np.array((lo+hi)/2, float), truth)))
    return ans


def run(quick=False):
    F, Z = nx.florentine_families_graph(), nx.karate_club_graph()
    X, y = load_digits(return_X_y=True)
    B = X.T@(y[:, None] == np.arange(4))
    result = dict(environment=[platform.python_version(), np.__version__, scipy.__version__,
                               nx.__version__, sklearn.__version__],
                  digits=compare(X.T@X, B), karate=compare(*graph(Z)),
                  families=identify(F, matched=True), conditioning=mixed(Z))
    if not quick:
        result["karate_identification"] = identify(Z)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    print(json.dumps(run(parser.parse_args().quick), indent=2))

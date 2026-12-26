"""Noisy two-port experiment with a joint prediction and rational dual replay."""
import json
from fractions import Fraction as Q
from pathlib import Path
import sys
import numpy as np

from linkage_lab import PortRegion


def problem():
    # Diagonal spectrum and signed port weights. Scalars computed over Q.
    m = 24
    B = np.array([[Q(1 if j % 2 else -1, 5), Q(j % 7-3, 11)]
                  for j in range(m)], dtype=object)
    A = [Q(1)+Q(i, 5) for i in range(m)]
    shifts = [1, 2, 3, 4, 5, 6, 1, 3]
    directions = [[1, 0], [0, 1], [1, -1], [1, 1], [0, 1], [2, 1], [1, 1], [1, 1]]
    X = np.array([(B@v)/np.array([u+s for u in A], dtype=object)
                  for v, s in zip(directions, shifts)], dtype=object).T
    H = np.column_stack((X, B))
    G = H.T@H
    observed = []
    for i in range(6):
        for j in (8, 9, i):
            if (i+j) % 7 == 0:
                continue
            center = round(G[i, j], 4)
            observed.append((i, j, center-Q(1, 20000), center+Q(1, 20000)))
    query = [(6, 8, 1), (6, 9, 1), (7, 8, -1), (7, 9, -1)]
    gold = sum(c*G[i, j] for i, j, c in query)
    return PortRegion(B.T@B, (1, 6), shifts, directions, observed), query, gold


def run(replay=False):
    region, terms, truth = problem()
    file = Path(__file__).with_name("noisy-results.json")
    saved = json.loads(file.read_text()) if replay else {}
    out = dict(true_value=str(truth), observed=len(region.boxes))
    for solver, opts in [("CLARABEL", {}), ("SCS", dict(eps=1.e-7, max_iters=100000))]:
        ends = []
        for sign in (-1, 1):
            query = [(i, j, sign*x) for i, j, x in terms]
            if replay:
                proof = saved[solver][len(ends)]["proof"]
            else:
                _, proof = region.bound(query, solver=solver, **opts)
            value = sign*region.verify(query, proof)
            assert sign*value >= sign*truth
            ends.append(dict(value=str(value), decimal=float(value), proof=proof))
        out[solver] = ends
    if replay:
        assert out == saved
    return out


if __name__ == "__main__":
    print(json.dumps(run("--replay" in sys.argv), indent=2, allow_nan=False))

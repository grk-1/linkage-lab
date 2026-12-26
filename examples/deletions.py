"""Build unit-mass near-complete sections and verify their limiting projection."""
from fractions import Fraction as Q
from itertools import combinations
import json
import numpy as np

from linkage_lab import separated_profile


def construction(b, groups, eta):
    p = b*groups
    n = 2*p+groups
    W = np.eye(n, dtype=object)
    missing = []
    for k in range(groups):
        l = n-1-(b+1)*k
        W[l, l] = Q(eta)
        pairs = []
        for i in range(k*b, (k+1)*b):
            j = l-1-i % b
            W[i, j] = W[i, l] = 1
            W[j, l] = -1
            pairs.append((i, j))
            missing.append((j, l))
        for a, c in combinations(pairs, 2):
            missing.extend([(a[0], c[1]), (a[1], c[0]), (a[1], c[1])])
    return W, missing


def run():
    for b, groups in [(1, 16), (2, 12), (4, 10), (8, 6), (16, 3)]:
        eta = Q(1, 10**8)
        W, pairs = construction(b, groups, eta)
        f = separated_profile(W.T@W, pairs)
        a = f["projection_squared"]
        p = b*groups
        lower = sum(Q((len(W)-2-2*i-i//b)**2, 2) for i in range(p))/(1+eta**2/2)
        assert lower <= a <= f["spread"]
        yield dict(vertices=len(W), pairs_per_group=b, removed=len(pairs),
                   largest_solve=max(f["solve_sizes"]), fraction_captured=float(a/f["spread"]),
                   projection_squared=str(a), lower=str(lower))


if __name__ == "__main__":
    print(json.dumps(list(run()), indent=2))

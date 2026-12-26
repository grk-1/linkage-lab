"""Rational total variation between models with conflicting quartet splits."""
import argparse
from fractions import Fraction as Q
from itertools import product
import json
from time import perf_counter

import linkage_lab as ll


def quartets(m, crossed):
    # Each hidden pair is uniform with mismatch probability 1/4.
    # Its four independent emissions have flip probability 1/8.
    n = 4*m
    leaves = [[[Q(7, 8), Q(1, 8)], [Q(1, 8), Q(7, 8)]]]*n
    copy = [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
    prior = [[[Q(3, 8), Q(1, 8)], [Q(1, 8), Q(3, 8)]]]
    joins, layer = [], []
    for i in range(0, n, 4):
        j, k = (i+2, i+1) if crossed else (i+1, i+2)
        v = n+len(joins)
        joins.extend([(i, j, copy), (k, i+3, copy), (v, v+1, prior)])
        layer.append(v+2)
    while len(layer) > 1:
        a, b = layer.pop(0), layer.pop(0)
        layer.append(n+len(joins))
        joins.append((a, b, [[[1]]]))
    return leaves, joins, [1]


def reference(m):
    # Enumerate the 16 disjoint events of a single quartet, summing over
    # both hidden variables. Under the split permutation the sign reverses.
    def joint(w):
        return sum((3 if u == v else 1)*7**sum(a == b for a, b in zip(w, (u, u, v, v)))
                   for u, v in product([0, 1], repeat=2))
    denom = 8**5
    probs, ratios = [0, 0, 0], set()
    for a, b, c, d in product([0, 1], repeat=4):
        p, q = joint([a, b, c, d]), joint([a, c, b, d])
        ratios.add(Q(max(p, q), min(p, q)))
        probs[1+(p > q)-(p < q)] += p
    assert len(ratios) == 2 and sum(probs) == denom
    counts = [1]
    for _ in range(m):
        new = [0]*(len(counts)+2)
        for i, s in enumerate(counts):
            for j, p in enumerate(probs):
                new[i+j] += s*p
        counts = new
    return Q(sum(counts[m+1:])-sum(counts[:m]), denom**m)


def compare(m):
    models = [quartets(m, c) for c in (False, True)]
    start = perf_counter()
    obj = ll.align_trees(models, epsilon="1/3", max_rank=4)
    build = perf_counter()-start
    start = perf_counter()
    data, attempts = obj.sample(3, seed=500)
    elapsed = perf_counter()-start
    start = perf_counter()
    tv = reference(m)
    ref_time = perf_counter()-start
    assert obj.lower/2 <= tv <= obj.upper/2 and all(obj.amplitude(w) for w in data)
    for v in obj.readouts:
        lo, hi = obj.bounds(v)
        assert lo <= 1 <= hi
    return dict(quartets=m, observations=4*m, records=str(16**m),
                max_rank=max(obj.ranks), rows=max(obj.sizes), build_seconds=build,
                seconds_for_three=elapsed, attempts=attempts, lower=float(obj.lower/2),
                upper=float(obj.upper/2), reference=float(tv), reference_fraction=str(tv),
                reference_seconds=ref_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(json.dumps([compare(m) for m in ([2] if args.quick else [1, 4, 16, 32])],
                     indent=2, allow_nan=False))

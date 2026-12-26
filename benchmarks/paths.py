"""Unknown order at two ends and exact longer witnesses at one end."""
import argparse
from fractions import Fraction as Q
import json
from time import perf_counter

import linkage_lab as ll


def two_end(n):
    m = [1+i % 3 for i in range(n)]
    r = [1+i % 5 for i in range(n)]
    s = range(max(2, n-1))
    z = ll.path_readings(m, r, s)
    times = []
    for _ in range(3):
        t = perf_counter()
        fit = ll.recover_path(s, z)
        times.append(perf_counter()-t)
    assert fit["masses"] == list(map(str, m)) and fit["squared_lengths"] == list(map(str, r))
    # An independent subtree-current calculation at the original shifts.
    obs = ll.sweep(list(range(n)), s, m, r)
    for (a, b, c), x, y, h in zip(z, obs["root"], obs["ratios"], obs["tips"]):
        assert a == Q(x) and b == (a+Q(h[0]))*Q(y[0]) and c == a*a*Q(y[0])
    return dict(masses=n, shifts=len(s), times=times, all_replayed=True,
                largest_denominator=max(t.denominator.bit_length() for row in z for t in row))


def one_end(n, known):
    m, r = [1+i % 3 for i in range(n)], [1+i % 2 for i in range(n)]
    s = range(2*n-int(known))
    t = perf_counter()
    a, b = ll.longer_path(m, r, s, keep_end_mass=known)
    elapsed = perf_counter()-t

    def value(mass, resistance, x):
        y = Q(0)
        for v, w in zip(reversed(mass), reversed(resistance)):
            y = 1/(x*v+1/(y+w))
        return y
    assert len(a) == n+1 and min(a+b) > 0 and (not known or a[0] == m[0])
    assert all(value(m, r, x) == value(a, b, x) for x in s)
    gap = value(m, r, len(s))-value(a, b, len(s))
    assert gap
    return dict(masses=n, same_end_mass=known, shifts=len(s), seconds=elapsed,
                competitor=len(a), all_replayed=True, different_at_next=True,
                largest_denominator=max(t.denominator.bit_length() for t in a+b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(json.dumps(dict(two_end=[two_end(n) for n in ([5] if args.quick else [8, 33, 64, 129])],
                          one_end=[one_end(n, k) for n in ([3] if args.quick else [6, 12, 24])
                                   for k in (False, True)]), indent=2, allow_nan=False))

"""Unknown-order identification with different amounts of data per solve."""
from fractions import Fraction as Q
import json
import numpy as np
from linkage_lab import DirectionalReadings, ProbeBounds, HermitianProbes


def run(n=16, p=4):
    # One long cyclic input plus p-1 simple modes. Mix the coordinates so
    # none of the given channels reveals the decomposition by itself.
    r = n-p+1
    B = np.zeros((n, p), dtype=object)
    B[:r, 0] = 1
    B[r:, 1:] = np.eye(p-1, dtype=object)
    B = B@(np.eye(p, dtype=object)+1)
    M = B.T@B
    band = (0, n+1)
    rng = np.random.default_rng(1763)

    def solution(s):
        return B/np.array([Q(i)+s for i in range(1, n+1)], dtype=object)[:, None]

    def response(s):
        return B.T@solution(s)
    shifts = list(range(1, 2*r+1))
    full = ProbeBounds.from_values(M, band, shifts, [response(t) for t in shifts])
    assert full.identified
    plain, hermite, freq = [], [], []
    for j in range(2*n-p+1):
        t = j+1
        s = t*t+1
        v = rng.integers(-20, 21, p).astype(object)
        x = solution(s)@v
        plain.append((t, v, B.T@x))
        if j < n:
            f = ProbeBounds(M, band, hermite)
            channel = f.next_channel(s)
            w = [int(i == channel) for i in range(p)]
            u = solution(s)@w
            hermite.append((s, w, B.T@u, u@u))
            c = HermitianProbes(M, band, freq)
            channel = c.next_channel((0, t))
            w = [int(i == channel) for i in range(p)]
            real = np.array([Q(i, i*i+t*t) for i in range(1, n+1)], dtype=object)
            imag = np.array([Q(-t, i*i+t*t) for i in range(1, n+1)], dtype=object)
            z = B@w
            freq.append(((0, t), (w, [0]*p), (B.T@(z*real), B.T@(z*imag))))
    bare = DirectionalReadings(M, band, plain)
    f = ProbeBounds(M, band, hermite)
    c = HermitianProbes(M, band, freq)
    assert bare.identified and f.identified and c.identified
    assert all(g.order == n for g in (bare.fit, f, c, full))
    assert bare.kernel.shape == (len(plain), 1) and all(bare.kernel[:, 0])
    for (t, v, _), h in zip(plain, bare.slopes):
        x = solution(t*t+1)@v
        assert x@x == h
    for g in (full, f, bare.fit):
        assert np.array_equal(g.soft(149), response(149))
    t = 149
    x, y = c.response((0, t))
    for a, oracle in ((lambda i: i, x), (lambda i: -t, y)):
        assert np.array_equal(oracle, B.T@np.diag([Q(a(i), i*i+t*t) for i in range(1, n+1)])@B)
    return dict(order=n, inputs=p, block_krylov_index=r,
                full_readings=len(shifts), full_right_sides=len(shifts)*p,
                directional_only=len(plain), directional_and_slope=len(hermite),
                imaginary_axis=len(freq), all_slopes_recovered=True,
                real_and_imaginary_replay=149)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

"""Reproducible comparisons on finite-band systems, rotations and signed trees."""
import argparse
from fractions import Fraction as Q
import json
from platform import python_version, machine
from time import perf_counter
import numpy as np
import scipy
from scipy.integrate import solve_ivp

from linkage_lab import HingeTree, ProbeBounds, PowerLaw, common_bar


def modal(quick=False, variant="focused"):
    # Repeated eigenvalues, no eigenvector input to ProbeBounds. The generating
    # sums group coincident poles. The reference explicitly forms state columns.
    k, copies, p, probes = (48, 12, 3, 7) if quick else (64, 1024, 5, 20)
    if not quick and variant == "large":
        k, copies = 256, 256
    rng = np.random.default_rng(33119)
    blocks = rng.integers(-5, 6, (k, copies, p))
    masses = blocks.transpose(0, 2, 1)@blocks
    assert min(np.linalg.eigvalsh(masses)[:, 0]) > 0
    M = masses.sum(0).tolist()
    A = np.repeat(np.arange(1., k+1), copies)
    B = blocks.reshape(-1, p)
    def H(s, h=1):
        return sum(u.astype(object)*Q(1, (i+s)**h) for i, u in enumerate(masses, 1))
    probe_shifts = [1, 3, 4, 5, 6, 51, 61, 71, 81, 91, 11, 13, 15,
                    17, 19, 7, 8, 10, 12, 14]
    if variant != "focused":
        probe_shifts = [1, 31, 301, 11, 501, 3, 51, 701, 71, 7, 23, 803, 93,
                        15, 211, 107, 53, 911, 41, 127]
    test = [0, 2, 9, 45, 145, 1200]
    records, states, channels, table = [], [], [], []
    true = [H(s) for s in test]
    prep = 0.
    for i, s in enumerate(probe_shifts[:probes]):
        t = perf_counter()
        f = ProbeBounds(M, ("1/2", k+1), records)
        j = f.next_channel(s)
        prep += perf_counter()-t
        v = [int(a == j) for a in range(p)]
        records.append((s, v, H(s)[:, j], H(s, 2)[j, j]))
        channels.append(j)
        states.append(B[:, j]/(A+s))
        if i+1 not in (p, 2*p, 3*p, probes):
            continue
        t = perf_counter()
        f = ProbeBounds(M, ("1/2", k+1), records)
        envelope = [f.bounds(tau) for tau in test]
        elapsed = perf_counter()-t
        t = perf_counter()
        U, _ = np.linalg.qr(np.column_stack(states), mode="reduced")
        K = U.T@(A[:, None]*U)
        L = U.T@B
        proj = [L.T@np.linalg.solve(K+tau*np.eye(len(K)), L) for tau in test]
        baseline = perf_counter()-t
        norm = lambda x: np.linalg.norm(x, 2)
        radius, miderr, proerr = [], [], []
        for (low, high), y, pred in zip(envelope, true, proj):
            assert min(np.linalg.eigvalsh(np.asarray(y-low, float))) >= -2.e-9
            assert min(np.linalg.eigvalsh(np.asarray(high-y, float))) >= -2.e-9
            a, b, c = (np.asarray(w, float) for w in (low, high, y))
            radius.append(norm(b-a)/(2*norm(c)))
            miderr.append(norm((a+b)/2-c)/norm(c))
            proerr.append(norm(pred-c)/norm(c))
        # Exact inverse construction for a body point, using the true target.
        if i+1 == p:
            g = f.witness(test[0], true[0])
            assert g(test[0]).tolist() == true[0].tolist()
        t = perf_counter()
        sweep = f.soft.compile()
        setup = perf_counter()-t
        fast = sweep(test)
        error = max(norm(row-np.asarray(f.soft(tau), float))/norm(row)
                    for row, tau in zip(fast, test))
        assert error < 1.e-10
        t = perf_counter()
        grid = sweep(np.linspace(0., 1200., 10001))
        batch = perf_counter()-t
        assert np.isfinite(grid).all()
        table.append(dict(compile_seconds=setup, batch_10001_seconds=batch, validation_relative_error=error, solves=i+1, witness_order=f.order, free_rank=f.width_rank,
                          max_relative_radius=max(radius), max_relative_midpoint_error=max(miderr),
                          max_relative_galerkin_error=max(proerr), per_shift_relative_radii=radius,
                          exact_fit_and_six_bounds_seconds=elapsed,
                          float_qr_project_and_predict_seconds=baseline))
    return dict(ambient=len(A), observable=k*p, channels=p, chosen=channels,
                shifts=probe_shifts[:probes], heldout=test, results=table,
                adaptive_design_seconds=prep)


def identification(n):
    # Distinct poles and a nonzero row at each eigenvalue imply cyclicity.
    p = 4
    rng = np.random.default_rng(106)
    B = rng.integers(1, 8, (n, p)).astype(object)
    H = B.T@B
    def solve(s):
        return B/np.array([Q(i+s) for i in range(1, n+1)], dtype=object)[:, None]
    record = []
    chosen = []
    start = perf_counter()
    for i in range(n+1):
        f = ProbeBounds(H, (0, n+1), record)
        assert f.solved_rank == i and f.identified == (i == n)
        if i < n:
            j = f.next_channel(i+1)
            x = solve(i+1)[:, j]
            record.append((i+1, [int(k == j) for k in range(p)], B.T@x, x@x))
            chosen.append(j)
    assert np.array_equal(f.soft(421), B.T@solve(421))
    return dict(observable=n, probes=chosen, replay_at_421=True, seconds=perf_counter()-start)


def hinge(quick=False):
    # Three levels of frames, with one new direction at each internal vertex.
    def build(children):
        parents = [-1]+[0]*children+[i for i in range(1, children+1) for _ in range(2)]
        T = HingeTree(parents, [[3]+[2*children]*4]+[[2]*4]*children+[[1]*3]*(2*children))
        rng = np.random.default_rng(169)
        gs, ws = [], []
        for k, r in zip(T.sizes, T.counts):
            q = np.linalg.qr(rng.normal(size=(k, k)))[0]
            q[:, 0] *= np.linalg.det(q)
            w = rng.normal(size=q.shape)*.2
            w[r:, r:] = 0
            gs.append(q)
            ws.append(w-w.T)
        return T.state(gs, ws)
    a = build(2 if quick else 5)
    c = a.tree.cartesian()
    x, v = a.joints()
    # DOP853 on the acceleration constraints, independently of RATTLE.
    def rhs(t, y):
        z, u = y.reshape(2, *x.shape)
        r, w = c.B@z+c.offsets, c.B@u
        f = np.linalg.solve(c.C*(r@r.T), np.sum(w*w, axis=1))
        return np.array([u, -c.W@(f[:, None]*r)]).ravel()
    t = perf_counter()
    truth = solve_ivp(rhs, (0, 2.), np.array([x, v]).ravel(), method="DOP853",
                      rtol=2.e-12, atol=2.e-13)
    reference = perf_counter()-t
    assert truth.success
    t = perf_counter()
    state = np.array(a.at(2.).joints()).ravel()
    analytic = perf_counter()-t
    err = np.max(abs(truth.y[:, -1]-state))
    assert err < 5.e-10
    table = []
    for count in (32, 64, 128):
        t = perf_counter()
        u, w = x, v
        for _ in range(count):
            u, w = c.step(u, w, 2./count)
        elapsed = perf_counter()-t
        table.append(dict(steps=count, seconds=elapsed,
                          max_error=np.max(abs(np.array([u, w]).ravel()-state))))
    big = build(10 if quick else 512)
    t = perf_counter()
    z = big.at(100.).joints()
    elapsed = perf_counter()-t
    zback = big.at(100.).at(-100.).joints()
    back = np.max(abs(np.array(zback)-big.joints()))
    assert back < 1.e-9
    return dict(small_dof=a.tree.dimension, small_bars=len(c.B), direct_seconds=analytic,
                dop853_seconds=reference, dop853_max_error=err, rattle=table,
                large_dof=big.tree.dimension, large_joints=len(z[0]), large_seconds=elapsed,
                large_roundtrip_max_error=back)


def signed(quick=False):
    # Amplitude prod_i (2+sign_i) - 2^n. Reference via binomial moments.
    n = 32 if quick else 512
    nodes = list(range(n))
    T = [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
    joins = []
    while len(nodes) > 1:
        pairs = list(zip(nodes[::2], nodes[1::2]))
        nodes = list(range(n+len(joins), n+len(joins)+len(pairs)))
        joins.extend((i, j, T) for i, j in pairs)
    out = []
    from math import comb
    for power in (2, 4, 6):
        t = perf_counter()
        f = PowerLaw([[[1, 2], [3, 2]]]*n, joins, [1, -1], power)
        row = f.marginals()
        draws, attempts = f.sample(8, 112)
        elapsed = perf_counter()-t
        def direct(n, k):
            return sum(comb(n, i)*(3**(i+k)-2**(n+k))**power for i in range(n+1))
        total = direct(n, 0)
        assert total == f.lower == f.upper and row[0][1]*total == direct(n-1, 1)
        assert len(set(row)) == 1 and attempts == len(draws)
        out.append(dict(power=power, bits=total.bit_length(), highest_width=max(f.widths),
                        prob_one=float(row[0][1]), seconds=elapsed))
    return dict(labels=n, draws=8, results=out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--variant", choices=["focused", "wide", "large"], default="focused")
    args = parser.parse_args()
    q = args.quick
    result = dict(python=python_version(), processor=machine(), numpy=np.__version__,
                  scipy=scipy.__version__, quick=q, modal=modal(q, args.variant),
                  adaptive=identification(8 if q else 32),
                  hinge=hinge(q), signed=signed(q),
                  components=common_bar(1, [[1]*3]*100, [1, 1], [[1, 1]]*100)["component_count"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

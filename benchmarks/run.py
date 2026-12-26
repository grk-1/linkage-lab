"""Run from the repository root. Write one JSON report to stdout."""
import argparse
import json
import os
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
import linkage_lab as lab
from linkage_lab.ambiguity import LIMBS
from . import reference as ref


def measure(fn, reps=3):
    times = []
    for _ in range(reps):
        start = perf_counter()
        result = fn()
        times.append(perf_counter()-start)
    return result, dict(seconds=times, median=float(np.median(times)))


def binary(n):
    return [i//2 for i in range(1, n+1)]


def inverse(small):
    for n in ([31] if small else [63, 4095, 16383]):
        p = binary(n)
        plan = lab.moment_plan(p)
        args = dict(parents=p, masses=[1]+[1+(j % 3) for j in range(n-1)],
                    squared_lengths=[1+j % 5 for j in range(n)])
        if n <= 63:
            args["masses"] = [1]*n
        rows, generation = measure(lambda: lab.leaf_moments(**args), 1)
        out, solve = measure(lambda: lab.recover_diagonal(p, rows))
        for k in ("masses", "squared_lengths"):
            assert list(map(int, out[k])) == args[k]
        record = dict(n=n, moments=plan["observations"], highest=max(plan["orders"]),
                      exact_inverse=solve, data_generation=generation)
        if n <= 63:
            block = lab.moments(max(plan["orders"]), sensors=[1]+plan["leaves"], **args)
            for i, row in enumerate(rows, 1):
                assert row == [block[j][i][i] for j in range(1, len(row)+1)]
            original, oldtime = measure(lambda: lab.reconstruct(block))
            assert sorted(map(int, original["squared_lengths"])) == sorted(args["squared_lengths"])
            record.update(block_inverse=oldtime, block_entries=len(block)*len(block[0])**2)
        yield record


def blocks(small):
    for n in ([31] if small else [63, 1023, 4095]):
        p = binary(n)
        rng = np.random.default_rng(n)
        a, b = rng.normal(size=(2, n, 3, 3))
        a = .02*(a+a.transpose(0, 2, 1))
        b = .48*np.eye(3)+.015*(b+b.transpose(0, 2, 1))
        b[0] = 0.
        rows = lab.block_moments(p, a, b)
        result, elapsed = measure(lambda: lab.recover_blocks(p, rows, tol=1.e-7))
        error = max(np.max(abs(result[k]-v)) for k, v in (("diagonal", a), ("bonds", b)))
        assert error < 2e-5
        yield dict(n=n, size=3, solve=elapsed, parameter_error=error, residual=result["residual"])


def shift(small):
    for n in ([31] if small else [255, 1023, 65535]):
        rng = np.random.default_rng(301+n)
        p = binary(n)
        m, r = rng.uniform(.65, 1.35, (2, n))
        m[0] = 1.
        s = .03
        data = lab.channels(p, s, m, r, exact=False)
        leaves = np.array(lab.moment_plan(p)["leaves"])-1
        hidden = np.arange(1, n//2)
        if n <= 1023:
            K = ref.stiffness(p, r)
            marked = [1]+list(leaves+1)
            raw = [ref.solve_response(K, m, marked, x, np.eye(len(marked))) for x in (0., s)]
            measured = lab.compress_response(*raw, s)
            for k in data:
                np.testing.assert_allclose(data[k], measured[k], atol=1e-10, rtol=1e-10)
            # Avoid tiny nonzero residuals on known root splits.
            measured["joins"][(len(leaves)-1)//2] = 0.
            measured["shifted"][(len(leaves)-1)//2] = 0.
            data = measured
        out, tim = measure(lambda: lab.recover_shift(**data, exact=False))
        # Compare in original labelling, then also check the inferred shape.
        assert out["parents"] == p
        estimated = np.array(out["masses"])
        er = np.max(abs(estimated/m-1))
        assert er < 1.e-6
        record = dict(n=n, direct=tim, max_relative_mass_error=er, shift=s)
        if n <= 1023:
            dense = K.toarray()
            ix = np.flatnonzero(data["joins"])
            known = m.copy()
            known[hidden] = 1.
            for amp in (0., 1.e-7, 1.e-5):
                d = np.array(data["shifted"])
                d[ix] *= rng.uniform(1-amp, 1+amp, len(ix))
                pert = dict(data, shifted=d)
                estimate = np.array(lab.recover_shift(**pert, exact=False, parents=p)["masses"])
                (fitted, calls), ls = measure(lambda: ref.fit_hidden(
                    dense, known, hidden, leaves, ix, s, d[ix]), 3 if not amp else 1)
                box = lab.enclose_shift(p, **pert, rtol=1.01*amp+2.e-10, atol=2.e-10)
                lo, hi = np.array(box["masses"]).T
                assert np.all((lo <= m) & (m <= hi))
                record.setdefault("fits", []).append(dict(relative_noise=amp, reference=ls,
                    evaluations=calls, max_relative_fit_error=max(abs(fitted/m[hidden]-1)),
                    max_relative_direct_error=max(abs(estimate/m-1)),
                    max_relative_interval_width=max((hi-lo)/m)))
        yield record


def models(copies):
    # All sensor vertices are on the spine. Each of its hanging subtrees
    # contributes an invisible 16-vertex replacement at its own socket.
    def build(which):
        p = list(range(copies))
        for j in range(copies):
            v = len(p)
            p += [j+1 if not w else v+w for w in LIMBS[(which+j)%2]]
        return dict(parents=p, sensors=list(range(1, copies+1)))
    return build(0), build(1)


def certification(small):
    for copies in ([2] if small else [6, 512, 4096]):
        a, b = models(copies)
        n = len(a["parents"])
        verdict, elapsed = measure(lambda: lab.certify(a, b))
        assert verdict["equal"]
        changed = dict(b, masses=[1]*(n-1)+[2])
        fail = lab.certify(a, changed)
        assert not fail["equal"]
        record = dict(n=n, certificate=verdict, solve=elapsed, altered_witness=fail)
        if copies <= 6:
            full, tm = measure(lambda: lab.compare(a, b))
            assert full["equal"]
            record["cayley_hamilton"] = tm
        # Finite-frequency test with sparse SuperLU, plus the tree substitution.
        f = np.random.default_rng(118).normal(size=(copies, 4))
        ka, kb = [ref.stiffness(model["parents"], np.ones(n)) for model in (a, b)]
        m = np.ones(n)
        x, sparse = measure(lambda: ref.solve_response(ka, m, a["sensors"], .15, f))
        y = ref.solve_response(kb, m, b["sensors"], .15, f)
        z, tree = measure(lambda: lab.response_matrix(a, .15, f))
        assert np.max(abs(x-y)) < 5e-12 and np.max(abs(z-x)) < 5e-12
        record.update(one_shift_tree=tree, one_shift_sparse_lu=sparse,
                      max_shift_difference=float(np.max(abs(z-x))))
        yield record


def sampling(small):
    for n, k in ([(32, 2)] if small else [(48, 2), (1024, 2), (4096, 2), (4096, 3), (32768, 3)]):
        count = 128 if small else (512 if n < 4096 else 128 if n <= 4096 else 16)
        proposals = 1024 if small or n > 4096 else 8192
        m = 1+.22*np.cos(.27*np.arange(n))
        rng = np.random.default_rng(219)
        (c, stats), tm = measure(lambda: lab.chain_cosines(m, k, count, rng))
        obs = (c*c).mean(axis=1)
        importance, imp = measure(lambda: ref.importance(m, k, proposals, rng))
        # An independent upper bound for the global acceptance, via Jensen.
        inv = np.r_[0., 1/m]
        d = inv[1:]+inv[:-1]
        q = (inv[1:-1]/d[:-1])*(inv[1:-1]/d[1:])
        pivot, ld = 1., 0.
        for v in q:
            pivot = 1-v/(k*pivot)
            ld += np.log10(pivot)
        yield dict(n=n, dimension=k, iid_samples=count, iid_join_time=tm,
                   trials=sum(stats["trials"]), per_rod=sum(stats["trials"])/(n*count),
                   iid_estimate=float(obs.mean()), iid_se=float(obs.std(ddof=1)/np.sqrt(count)),
                   importance_proposals=proposals, importance=importance, importance_time=imp,
                   global_log10_upper=.5*ld)


def hub(small):
    for n, k, kind in ([(32, 2, "hub")] if small else
                       [(1024, 2, "hub"), (1024, 3, "hub"), (255, 3, "binary")]):
        p = [0]+[1]*(n-1) if kind == "hub" else binary(n)
        m = np.ones(n)
        if kind == "hub":
            m[0] = 1.e-4
        tree = lab.CartesianTree(p, m)
        sampler, init = measure(lambda: lab.VolumeSampler(tree, k))
        inv = np.r_[0., 1/m]
        ld = np.log(inv[1:]+inv[p]).sum()
        rng = np.random.default_rng(220)
        proposals = 64 if small else 512
        values, tm = measure(lambda: np.array([sampler.propose(rng)[1] for _ in range(proposals)]), 1)
        x, v, trials = sampler.draw(n, rng)
        yield dict(n=n, k=k, shape=kind, init=init, proposals=proposals, elapsed=tm,
                   acceptance=values.mean(), se=values.std(ddof=1)/np.sqrt(proposals),
                   bound=np.exp(sampler.log_acceptance_bound),
                   log10_global_upper=(sampler.log_mean_det-ld)/(2*np.log(10)),
                   shell_error=abs(tree.energy(x, v)-n),
                   tangency=max(abs(tree.residual(x, v)[1])))


def dynamics(small):
    for n, kind in ([(31, "binary")] if small else [(1024, "hub"), (16383, "binary"),
                                                    (32768, "hub"), (16384, "chain")]):
        p = {"hub": [0]+[1]*(n-1), "binary": binary(n), "chain": list(range(n))}[kind]
        rng = np.random.default_rng(5)
        m = rng.uniform(.7, 1.5, n)
        t = lab.CartesianTree(p, m)
        u, v = rng.normal(size=(2, n, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        setup = ref.projector_inputs(p, m, u)
        (y, ld), runtime = measure(lambda: t.project(v, u))
        record = dict(n=n, shape=kind, cartesian=runtime, logdet=ld)
        others = {"sparse_kkt": ref.kkt}
        if kind != "hub" or n <= 1024:
            others.update(sparse_schur=ref.sparse_schur)
        if kind == "chain":
            others.update(banded=lambda _, v: ref.banded(m, u, v))
        for label, fn in others.items():
            z, tm = measure(lambda: fn(setup, v))
            err = np.max(abs(z-y))
            assert err < 5.e-10
            record[label] = dict(**tm, max_error=err)
        yield record


def main():
    parser = argparse.ArgumentParser()
    suites = [inverse, blocks, shift, certification, sampling, hub, dynamics]
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", choices=[f.__name__ for f in suites])
    arg = parser.parse_args()
    result = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  machine=platform.machine(), platform=platform.system(), quick=arg.quick,
                  openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))
    for fn in suites:
        if not arg.only or arg.only == fn.__name__:
            result[fn.__name__] = []
            for item in fn(arg.quick):
                result[fn.__name__].append(item)
                print(fn.__name__, item["n"], file=sys.stderr, flush=True)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

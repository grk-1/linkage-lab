"""Comparisons for equilibrium, signed word laws, inertias and interpolation."""
from fractions import Fraction as Q
from math import sqrt, pi, log, exp
import argparse
import json
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse.linalg import eigsh

import linkage_lab as ll
from .interpolation import _chain as old
from .reference import stiffness
from linkage_lab.sweep import _chain


def call(f, repeat=1):
    times = []
    for _ in range(repeat):
        t = perf_counter()
        result = f()
        times.append(perf_counter()-t)
    return result, times


def paths(d):
    nodes = [Q(i) for i in range(2*d+1)]
    truth = [(Q(1+j % 3), Q(1+(7*j) % 5)) for j in range(d)]
    def value(x):
        y = 0
        for m, r in reversed(truth):
            y = 1/(x*m+1/(r+y))
        return y
    data = list(map(value, nodes))
    new, time = call(lambda: _chain(nodes, data, d), 3)
    assert new == truth
    baseline = []
    if d <= 24:
        previous, baseline = call(lambda: old(nodes, data, d), 3)
        assert previous == truth
    return dict(edges=d, reduced=time, repeated_elimination=baseline,
                largest_denominator_bits=max(z.denominator.bit_length() for z in data))


def branches(m, count):
    # Every old edge is bisected by a light mass. The moving vertices
    # are deliberately outside parent order. First row ends at joint 1.
    parents = list(range(m+1, 2*m+1))+[i//2 for i in range(1, m+1)]
    tree = ll.CartesianTree(parents, [1]*m+[1.e-6]*m)
    sampler, setup = call(lambda: ll.BranchSampler(tree, 2))
    old_sampler, old_setup = call(lambda: ll.VolumeSampler(tree, 2))
    (u, work), elapsed = call(lambda: sampler.draw(count, rng=431, limit=None))
    _, dense_ld = tree.project(u[0]*0, u[0])
    # Independent check of the log determinant via the Gram matrix.
    D = np.eye(2*m+1)[1:]-np.eye(2*m+1)[parents]
    C = ((D*np.r_[0., 1/tree.m])@D.T)*(u[0]@u[0].T)
    sign, ref = np.linalg.slogdet(C)
    assert sign > 0
    err = max(abs(dense_ld-ref), abs(sampler.logdet(u[0])-ref))
    assert err < 2.e-6 and abs(sampler.log_mean_det-old_sampler.log_mean_det) < 2.e-6
    beta = ((2/pi+sqrt(2.e-6+1.e-12))*sqrt(2))**m
    rng = np.random.default_rng(146)
    probs, cost = call(lambda: [old_sampler.propose(rng)[1] for _ in range(64)])
    obs = ((u[:, :m]*u[:, m:]).sum(-1)**2).mean(axis=1)
    return dict(rods=2*m, count=count, setup=setup, seconds=elapsed, work=work,
                logdet_absolute_error=float(err), mean_cos2=float(obs.mean()),
                sample_standard_error=float(obs.std(ddof=1)/sqrt(count)),
                previous_setup=old_setup, previous_64_trials=cost,
                previous_mean_conditional_acceptance=float(np.mean(probs)),
                previous_acceptance_upper_bound=beta, previous_mean_trials_lower_bound=1/beta)


def modes(n):
    p = [i//2 for i in range(1, n+1)]
    m = [1+j % 5 for j in range(n)]
    ell = [1+j % 3 for j in range(n)]
    obj = ll.TreeModes(p, m, ell)
    z, t = call(lambda: obj.stability(), 3)
    W = scipy.sparse.diags(1/np.sqrt(m))
    K = W@stiffness(p, ell)@W
    largest, t2 = call(lambda: eigsh(K, k=1, which="LA", v0=np.ones(n),
                                      return_eigenvectors=False)[0], 3)
    # Independent floating point reference inside a narrow interval.
    bounds = [Q(str(float(largest)+d)) for d in (-1.e-8, 1.e-8)]
    assert [obj.count(x)["above"] > 0 for x in bounds] == [True, False]
    return dict(n=n, unit_step=z, count_seconds=t,
                scipy_largest=float(largest), scipy_seconds=t2, queries=list(map(str, bounds)))


def words(n):
    # Two starting states, common stochastic kernel, exponentially close
    # initial distributions. Distance scales linearly in their separation.
    mat = [[[38, 7], [10, 42]], [[49, 6], [13, 35]]]
    layer = [[[Q(v, 100) for v in row] for row in a] for a in mat]
    delta = Q(1, 10**40)
    obj, t = call(lambda: ll.WordLaw([delta, -delta], [layer]*n, [1, 1], epsilon="1/5"))
    (data, count), t2 = call(lambda: obj.sample(12, seed=834))
    assert all(obj.amplitude(w) for w in data)
    exact, seconds = None, []
    if n <= 18:
        def reference():
            rows = [(1, 1)]
            for _ in range(n):
                rows = [(u*a+v*b, w*a+x*b) for (u, v), (w, x) in mat for a, b in rows]
            return Q(sum(abs(a-b) for a, b in rows), 2*100**n)*delta
        exact, seconds = call(reference)
        assert obj.lower/2 <= exact <= obj.upper/2
    return dict(n=n, records=str(2**n), rows_peak=max(obj.sizes), seconds=t,
                lower=float(obj.lower/2), upper=float(obj.upper/2),
                direct=None if exact is None else float(exact), direct_seconds=seconds,
                attempts_for_12=count, draw_seconds=t2)



def latent(n):
    # Each hidden bit jointly emits its two child bits. The two models
    # fix opposite root states. Leaves are independently misclassified.
    leaves = [[[Q(7, 10), Q(2, 10)], [Q(3, 10), Q(8, 10)]]]*n
    maps = (((12, 3), (1, 4)), ((2, 1), (4, 13)))
    t = [[[Q(x, 20) for x in row] for row in mat] for mat in maps]
    joins = [(2*j, 2*j+1, t) for j in range(n-1)]
    law, build = call(lambda: ll.TensorLaw(leaves, joins, [1, -1], epsilon="1/2"))
    (w, count), draws = call(lambda: law.sample(1, seed=52))
    assert law.amplitude(w[0])
    exact, seconds = None, []
    if n <= 16:
        def direct():
            rows = [(7, 2), (3, 8)]
            while len(rows) < 2**n:
                rows = [(12*a*c+3*a*d+b*c+4*b*d, 2*a*c+a*d+4*b*c+13*b*d)
                        for a, b in rows for c, d in rows]
            return Q(sum(abs(a-b) for a, b in rows), 2*10**n*20**(n-1))
        exact, seconds = call(direct)
        assert law.lower/2 <= exact <= law.upper/2
    return dict(leaves=n, records=str(2**n), rows_peak=max(law.sizes),
                lower=float(law.lower/2), upper=float(law.upper/2),
                direct=None if exact is None else float(exact), direct_seconds=seconds,
                seconds=build, attempts=count, draw_seconds=draws,
                observed="".join(map(str, w[0])), signed_amplitude=str(law.amplitude(w[0])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    q = parser.parse_args().quick
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                          scipy=scipy.__version__, linkage_lab=ll.__version__,
                          trees=[branches(n, 32 if q else 128) for n in ([7] if q else [15, 63, 255, 1023])],
                          interpolation=[paths(n) for n in ([5] if q else [8, 16, 24, 48, 80, 256])],
                          inertia=[modes(n) for n in ([127] if q else [4095, 65535])],
                          latent_tree=[latent(n) for n in ([8] if q else [8, 16, 32, 64, 128])],
                          words=[words(n) for n in ([8] if q else [12, 18, 80, 160])]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

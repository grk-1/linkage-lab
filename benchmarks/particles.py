"""Independent samples versus adaptive SMC with a matched cosine budget.

The observable is an average of consecutive squared cosines, globally
or over the first eight joints. The filter accumulates them online.
"""
import json
from time import perf_counter
import numpy as np

from linkage_lab import chain_cosines


def particle(masses, k, count, rng):
    inv = np.r_[0., 1/masses]
    diag = inv[1:]+inv[:-1]
    beta = (inv[1:-1]/diag[:-1])*(inv[1:-1]/diag[1:])
    pivot = np.ones(count)
    weight = np.full(count, 1/count)
    acc = np.zeros((2, count))
    ancestors = np.arange(count)
    resamples = 0
    for j, q in enumerate(beta):
        if k == 2:
            sq = np.cos(rng.uniform(-np.pi, np.pi, count))**2
        elif k == 3:
            sq = rng.uniform(-1, 1, count)**2
        else:
            raise ValueError("Reference uses k=2 or k=3")
        pivot = 1-q*sq/pivot
        weight *= np.sqrt(pivot)
        weight /= weight.sum()
        acc[0] += sq
        if j < 8:
            acc[1] += sq
        if weight@weight > 2/count and j+1 < len(beta):
            c = np.cumsum(weight)
            c[-1] = 1.
            u = (np.arange(count)+rng.random(count))/count
            ix = np.searchsorted(c, u)
            pivot, acc, ancestors = pivot[ix], acc[:, ix], ancestors[ix]
            weight.fill(1/count)
            resamples += 1
    mean = (acc@weight)/[len(beta), min(8, len(beta))]
    return mean, resamples, len(set(ancestors)), 1/(weight@weight)


def run(n, k, draws, reps=12):
    m = 1+.22*np.cos(.27*np.arange(n))
    pool = {"independent": [], "particle": []}
    for seed in np.random.SeedSequence(834+n+k).spawn(reps):
        a, b = map(np.random.default_rng, seed.spawn(2))
        t = perf_counter()
        c, w = chain_cosines(m, k, draws, a)
        elapsed = perf_counter()-t
        q = c**2
        trials = sum(w["trials"])
        pool["independent"].append(dict(seconds=elapsed, global_mean=q.mean(),
                                        early_mean=q[:, :8].mean(), cosines=trials))
        # Only use the trial count to set the independent filter budget.
        count = max(1, round(trials/(n-1)))
        t = perf_counter()
        mean, res, ancestors, ess = particle(m, k, count, b)
        pool["particle"].append(dict(seconds=perf_counter()-t, global_mean=mean[0],
                                     early_mean=mean[1], cosines=count*(n-1), particles=count,
                                     resamplings=res, ancestors=ancestors, terminal_ess=ess))
    summary = {}
    for key, group in pool.items():
        mat = {name: np.array([item[name] for item in group]) for name in group[0]}
        summary[key] = dict(medians={name: np.median(col) for name, col in mat.items()},
                            means={name: mat[name].mean() for name in ("global_mean", "early_mean")},
                            between_run_sd={name: mat[name].std(ddof=1)
                                            for name in ("global_mean", "early_mean")})
    return dict(n=n, k=k, draws=draws, repetitions=reps, summary=summary, runs=pool)


if __name__ == "__main__":
    print(json.dumps([run(n, k, count) for n, k, count in
                      [(128, 2, 256), (4096, 2, 128), (4096, 3, 128)]], indent=2, allow_nan=False))

"""End-to-end experiments with known truth. Run python -m examples.fieldwork."""
from fractions import Fraction
import json

import numpy as np
import linkage_lab as ll


def unknown_tree():
    # Preserve a 7-deep branching order while hiding 1 to 3 edge segments.
    rng = np.random.default_rng(203)
    parents, labels = [0], [0, 1]
    for vertex in range(2, 256):
        v = labels[vertex//2]
        for _ in range(1+int(rng.integers(3))):
            parents.append(v)
            v = len(parents)
        labels.append(v)
    n = len(parents)
    model = dict(parents=parents, masses=[1]+[int(i) for i in rng.integers(1, 6, n-1)],
                 squared_lengths=[int(i) for i in rng.integers(1, 5, n)])
    # The inverse receives no parent list, count or segment bound.
    data = ll.sweep(**model, shifts=range(7))
    fit = ll.recover_sweep(**data)
    assert len(fit["parents"]) == n and max(fit["path_sizes"]) == 3
    keys = ("parents", "sensors", "masses", "squared_lengths")
    model["sensors"] = [1]+ll.moment_plan(parents)["leaves"]
    proof = ll.certify(model, {k: fit[k] for k in keys})
    assert proof["equal"]
    return dict(masses=n, shifts=len(data["shifts"]), leaves=len(fit["leaves"]), proof=proof)


def shuffled():
    # Independent dense two-shift simulation, hidden topology and held-out shift.
    n = 255
    rng = np.random.default_rng(417)
    p = [v//2 for v in range(1, n+1)]
    m, r = rng.uniform(.8, 1.2, (2, n))
    sensors = [1]+rng.permutation(np.arange(128, 256)).tolist()
    d = np.eye(n)
    d[np.arange(1, n), np.array(p[1:])-1] = -1
    A = d/np.sqrt(m)[None, :]/np.sqrt(r)[:, None]
    idx = np.array(sensors)-1

    def observed(s):
        return np.linalg.inv(A.T@A+s*np.eye(n))[np.ix_(idx, idx)]

    observations = [observed(s)*rng.uniform(1-1e-9, 1+1e-9, (129, 129)) for s in (0., .02)]
    fit = ll.infer_reduced(*observations, .02, atol=5.e-7, shifted_atol=5.e-6)
    y = ll.response_matrix(fit, .12, np.eye(len(sensors)))
    error = np.max(abs(y-observed(.12)))
    assert len(fit["parents"]) == n and error < 2e-5
    return dict(masses=n, marked=len(sensors), held_out_shift=.12, max_absolute_error=float(error))


def projection():
    n, k = 512, 3
    m = 1+.23*np.sin(np.arange(n))
    lengths = .85+.17*np.cos(np.arange(n))
    rng = np.random.default_rng(643)
    tree = ll.CartesianTree(list(range(n)), m, lengths)
    u, work = ll.chain_directions(m, k, 1, rng)
    x, v = tree.state(u[0], n/2, rng)
    peak = drift = 0.
    start = np.array([x, v])
    steps = 250
    for h in (.001, -.001):
        for _ in range(steps):
            x, v = tree.step(x, v, h)
            drift = max(drift, abs(tree.energy(x, v)-n/2)/(n/2))
            peak = max(peak, np.max(np.abs(tree.residual(x, v))))
    error = np.max(np.abs(np.array([x, v])-start))
    assert peak < 1e-9 and error < 1e-8 and drift < .001
    return dict(rods=n, k=k, forward_steps=steps, reverse_steps=steps, peak_relative_energy=drift,
                peak_constraint=peak, reversal=error, join_trials=sum(work["trials"]))


def light_hub():
    p = [0]+[1]*1023
    m = ["1/10000"]+[1]*1023
    out = {}
    for k in (2, 3):
        q = ll.volume_bounds(p, k, m)
        cost = Fraction(q["expected_trials_squared_upper"])
        # A rational assertion on the mean number of proposals.
        assert cost < Fraction(1001, 1000)**2
        out[str(k)] = dict(expected_trials_upper=float(cost)**.5,
                           exact_squared_bound=str(cost))
    return out


if __name__ == "__main__":
    print(json.dumps(dict(sweep=unknown_tree(), unordered=shuffled(),
                          orbit=projection(), star=light_hub()), indent=2, allow_nan=False))

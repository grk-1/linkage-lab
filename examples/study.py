"""Run with python -m examples.study. Deterministic inputs and JSON report."""
import json
import platform
import numpy as np

from linkage_lab import (synthesize, design, surfaces, verify_surfaces, Pinned, equilibrium,
                         liouville, deficit, dimension, unit_design, tree_spectrum, mate, compare)
from linkage_lab.ambiguity import LIMBS


def study():
    # 48-mode prescribed tree. The physical normalization can be ill-conditioned
    # even when the input spectrum is well separated.
    n = 48
    p = [i//2 for i in range(1,n+1)]
    rng = np.random.default_rng(20261226)
    w = rng.uniform(1.,2.,n)
    w /= w.sum()
    lam = np.linspace(1,3,n)
    solution = synthesize(lam,w,parents=p)
    other = synthesize(lam,w,index=10**38+98)
    plan = design(p,[17,26,38,41])
    assert design(p,plan["minimum_generic_sensors"])["generic_marked_count"] == 1
    report = dict(python=platform.python_version(), numpy=np.__version__,
                  synthesis=dict(modes=n, fixed_error=solution["residual"],
                                 free_error=other["residual"], sensors=plan))
    # Exact certificate across a 64-mass perturbed topology.
    p = list(range(48))+[j+48 if j else 15 for j in LIMBS[0]]
    s = [1,11,30,48]
    q = mate(p,s)["parents"]
    test = compare(dict(parents=p,sensors=s),dict(parents=q,sensors=s))
    assert test["equal"] and tree_spectrum(p)["step_ascending"] == tree_spectrum(q)["step_ascending"]
    report["unit_trees"] = dict(masses=len(p), **test)
    # Each 16-vertex piece admits a separate invisible substitution.
    p = []
    for j in range(256):
        start = len(p)
        p.append(start-15 if j else 0)
        p.extend(start+i for i in LIMBS[j%2][1:])
    marks = unit_design(p, cutoff=15, bound=16)
    assert marks["ambiguous_piece_copies"] == 256 and len(marks["sensors"]) == 512
    report["unit_design"] = dict(masses=len(p), pieces=len(marks["separating_vertices"]),
                                 identifying_marks=len(marks["sensors"]))
    # A grounded surface extended by successive triangles.
    e = [(0,2),(2,3),(3,4),(1,4)]
    e += [(v,j) for v in range(5,100) for j in (v-2,v-1)]
    r = surfaces(100,e,[0,1])
    assert verify_surfaces(100,e,[0,1],r)
    proof = r["witnesses"][0]
    report["surface"] = dict(vertices=100,bars=len(e),
                             largest_exponent=max(proof["squared_length_exponents"]))
    # Cyclic graph with 36 independent edge constraints.
    n = 18
    edges = [(0,i) for i in range(1,n+1)]+[(i,i%n+1) for i in range(1,n+1)]
    model = Pinned(np.linspace(.5,2.,n),edges,[1]*n+[2**.5]*n, .4)
    ref = equilibrium(model,20.)
    G = ref.copy()
    G[-1,-1] *= 1.25
    start = G.copy()
    E = model.energy(start)
    max_energy = max_length = max_drift = 0.
    h, steps = .002, 2000
    for _ in range(steps):
        G = model.step(G,h)
        max_energy = max(max_energy,abs(model.energy(G)-E))
        max_length = max(max_length,np.max(abs(model.residual(G)[0])))
        max_drift = max(max_drift,abs(deficit(G,start)))
    for _ in range(steps):
        G = model.step(G,-h)
    report["orbit"] = dict(vertices=n+1, constraints=len(edges),
        equilibrium_residual=float(np.max(abs(model.derivative(ref)))),
        h=h, forward_steps=steps, peak_energy_error=max_energy,
        peak_squared_length_error=float(max_length), peak_logdet_error=max_drift,
        reversal_error=float(np.max(abs(G-start))))
    # Independent samples, including a star near the worst acceptance limit.
    n = 12
    star = Pinned([1e-4]+[1.]*(n-1),[(0,1)]+[(1,i) for i in range(2,n+1)],[1]*n)
    ref = equilibrium(star,n/2)
    d = (2*n+1)*(n+1)-2*n-2
    report["samples"] = []
    for k in (50,500,50000,10**7):
        count = 500
        vals, draws = [], []
        proposals = 0
        for _ in range(count):
            G,j = liouville(star,n/2,k,rng)
            proposals += j
            draws.append(G)
            vals.append(k*deficit(G,ref)/d)
        report["samples"].append(dict(k=k,d=d,count=count, inferred=dimension(draws),acceptance=count/proposals,
                                  mean_kD_over_d=float(np.mean(vals)),
                                  sd_kD_over_d=float(np.std(vals,ddof=1))))
    return report


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))


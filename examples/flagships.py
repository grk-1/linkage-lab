"""Reproduce the constructions named in docs/flagships.md. Requires SciPy."""
from fractions import Fraction as Q
import json
import math

import numpy as np
import linkage_lab as ll
from linkage_lab.ambiguity import LIMBS


def norm(x):
    return float(np.max(np.abs(x)))


def rotor():
    # x=u+ha, a=1, u=0. Separate exp(-2x) in a^-1 exp(-2x) S(x).
    from numpy.polynomial import Polynomial as P
    h = P(np.array([Q(0), Q(1)], dtype=object))
    S = h**2*(3+5*h)
    T = S.deriv()-2*S
    R = T.deriv()-2*T
    columns = [-S+h*T, T, 2*S-2*h*T+h*h*R, -T+h*R, R]
    matrix = [[Q(c.coef[i]) if i <= c.degree() else Q(0)
               for c in columns] for i in range(6)]
    # A rational elimination on the integer coefficient array.
    pivots = []
    i = 0
    for j in range(5):
        k = next(v for v in range(i, 6) if matrix[v][j])
        matrix[i], matrix[k] = matrix[k], matrix[i]
        p = matrix[i][j]
        pivots.append(str(p))
        for v in range(i+1, 6):
            m = matrix[v][j]/p
            matrix[v] = [x-m*y for x, y in zip(matrix[v], matrix[i])]
        i += 1
    return dict(jet_rank=i, pivots=pivots)


def pendulum():
    # Odd planar chain, different mass and length at each joint.
    n = 9
    rng = np.random.default_rng(256)
    m, l = rng.uniform(.7, 1.6, (2, n))
    phi, speed = rng.normal(size=(2, n))
    g, dt = 1.7, .0004
    T = ll.CartesianTree(list(range(n)), m, l, g)
    P = ll.chain(m, l, g)
    C = ll.Constraints(m, P.B.T, l, acceleration=[0, -g])
    def state(delta):
        p = phi+delta
        u = np.array([np.cos(p), np.sin(p)]).T
        v = np.cumsum((l*speed)[:, None]*np.stack((-u[:, 1], u[:, 0]), axis=1), axis=0)
        return T.positions(u), v
    x, v = state(0.)
    d = np.ones(n)
    tangent = (x@np.array([[0, 1], [-1, 0]]), v@np.array([[0, 1], [-1, 0]]))
    x1, v1, var = C.step(x, v, dt, tangent=tangent)
    step = 1.e-5
    fp, fm = (C.step(*state(h*d), dt) for h in (step, -step))
    err = norm((np.array(fp)-np.array(fm))/(2*step)-np.array(var))
    a, b = x, v
    G = T.gram(x, v)
    energy = T.energy(x, v)
    for _ in range(160):
        x, v = T.step(x, v, dt, tol=3.e-14)
        a, b = C.step(a, b, dt, tol=3.e-14)
        G = P.step(G, dt)
    check = norm(G-T.gram(x, v))
    assert err < 1e-7 and check < 2e-7 and norm(v-b) < 2e-8
    return dict(**rotor(), tangent_vs_difference=err, Gram_difference=check,
                other_velocity_difference=norm(v-b), energy_drift=abs(T.energy(x,v)-energy))


def rods():
    data = []
    for k in (3, 4, 11):
        C = ll.Constraints([[4, 1.25], [1.25, 3]], np.eye(2), [1, 1])
        x = np.eye(2, k)
        v = C.velocity(x, 2., rng=45)
        J = C.momentum(x, v)[0]
        for _ in range(600):
            x, v = C.step(x, v, .002)
        error = norm(J-C.momentum(x, v)[0])
        assert error < 2.e-10
        data.append(dict(k=k, angular_error=error, energy_error=abs(C.energy(x, v)-2)))
    masses = [3+(-1)**i.bit_count() for i in range(2**10)]
    clean = ll.box([1]*10, masses)
    masses[-1] += 1
    perturbed = ll.box([1]*10, masses)
    assert clean["spatial"] and not perturbed["planar"]
    return dict(spatial_pairs=data, parity_edges=len(clean["off_diagonal"]),
                perturbed_edges=len(perturbed["off_diagonal"]))


def closed():
    # Unit rods with ground length 2.2 from the topology example.
    edges = [(-1, 0), (0, 1), (1, 2), (2, -2)]
    C = ll.Constraints.graph([1, 2, 3], edges, [1]*4, fixed={-1: [0, 0], -2: [2.2, 0]})
    x = np.array([[.6, .8], [1.1, .8+np.sqrt(.75)], [1.6, .8]])
    u = C.velocity(x, 1, rng=43)
    start = np.array([x, u])
    for h in [.001, -.001]:
        for _ in range(240):
            x, u = C.step(x, u, h, tol=2e-14)
    rev = norm(start-[x, u])
    ok = ll.fourbars([1]*7, [2, 1, 3, 6, 5, 10])
    bad = ll.fourbars([1]*7, [2, 1, 3, 6, 5, 11])
    good = [x for x in ok["components"] if x["complete_meromorphic"]]
    assert len(good) == 1 and not bad["any_integrable"] and rev < 2.e-8
    # Six freely moving vertices on the parallel component, centre at rest.
    A, B, U, V = np.array([[0., 0.], [1., 0.], [.6, .8], [.8, -.6]])
    q = np.array([A, B, B+U, A+U, B+V, A+V])
    G = ll.Constraints.graph([2, 1, 3, 6, 5, 10],
                             [(0,1), (0,3), (3,2), (2,1), (0,5), (5,4), (4,1)], [1]*7)
    p = G.velocity(q, 1., 56, centred=True)
    for _ in range(200):
        q, p = G.step(q, p, .001)
    parallel = norm([q[2]-q[3]-q[1]+q[0], q[4]-q[5]-q[1]+q[0]])
    assert parallel < 1.e-9
    return dict(five_bar_reversal=rev, components=len(ok["components"]), complete=good,
                parallel_error=parallel, linear_error=norm(G.momentum(q, p)[1]))


def sheet(n, edges, fixed):
    proof = ll.surfaces(n, edges, fixed)
    assert ll.verify_surfaces(n, edges, fixed, proof)
    w, = proof["witnesses"]
    r, rank = w["root"], 1+np.argsort(w["order"])
    pins = {f: (1.7*np.exp(2.2j*f), 1.7*np.exp(-1.9j*f)) for f in fixed}
    X, K, q, u = .3+4j, 5-3j, .8+.3j, -.5+.6j
    b = np.exp(.9j*np.arange(len(edges)))
    init = ll.short_sheet(w, pins, (X, K), 0., b)
    parent = [{}, {}]
    uses = {}
    for j, ((x, y), c) in enumerate(zip(init["orientation"], w["colors"])):
        parent[c][y] = (x, j)
        if x in pins:
            uses.setdefault(x, (y, j))
    terms = []
    for f in sorted(uses)[:2]:
        v, h = uses[f]
        a = v
        while parent[0][a][0] != r:
            a = parent[0][a][0]
        g = parent[0][a][1]
        while a not in pins:
            a = parent[1][a][0]
        y = (K-pins[a][1])*q-(X-pins[f][0])*u
        prediction = -2j*np.pi*b[g]*b[h]*(q*u)**2/y**3
        terms.append((f, init["vertices"].index(v), int(rank[h]+rank[g]), prediction))
    assert len(terms) == 2
    records = []
    for theta in [.02, .01, .005]:
        worst = 0.
        errors = []
        for f, _, _, prediction in terms:
            total = 0j
            for z in .35/abs(q)*np.exp(2j*np.pi*(np.arange(64)+.5)/64):
                time = (pins[f][0]-X)/q+z
                a = ll.short_sheet(w, pins, (X+q*time, K+u*time), theta, b, steps=2)
                worst = max(worst, a["relative_residual"])
                rate = a["derivative_correction"]@np.array([q, u])
                # The constant q term multiplies a total derivative.
                total -= 1j*np.pi*z*sum(np.prod(rate[i])/theta**e for _, i, e, _ in terms)/64
            errors.append(float(abs(total/prediction-1)))
        records.append(dict(theta=theta, residual=worst, relative_errors=errors))
    assert max(records[-1]["relative_errors"]) < .15
    return dict(joints=n, root=r, squared_exponents=w["squared_length_exponents"], data=records)


def surfaces():
    return [sheet(5, [(0,2), (2,3), (3,4), (4,1)], [0,1]),
            sheet(7, [(0,2), (2,3), (3,4), (4,5), (5,6), (6,1), (2,5), (3,6)], [0,1]),
            sheet(9, [(0,3), (1,4), (3,6), (4,7), (5,8), (6,7), (7,8), (6,8), (2,5), (3,5)], [0,1,2]),
            sheet(8, [(0,3), (3,4), (4,5), (5,1), (4,6), (6,7), (7,2), (5,7)], [0,1,2])]


def hinge():
    # Unit outer radii and hinge. Dot constraints t.u=1/2 and t.v=0.
    # At zero hinge mass, c=cos(1+s). The first root is pi/6-1.
    data = []
    for mass in [.004, .002, .001, .0005]:
        model = ll.Constraints.graph([1., 2., mass],
                                     [(-1,0), (-1,1), (-1,2), (0,2), (1,2)],
                                     [1,1,1,1,np.sqrt(2)], fixed={-1: [0.,0.,0.]})
        d = 1.
        f, g = .5*np.cos(d)/np.sin(d), -.5/np.sin(d)**2
        z = np.sqrt(.75-f*f)
        x = np.array([[1,0,0], [np.cos(d),-np.sin(d),0], [.5,f,z]])
        rate = 1+np.sqrt(.5)
        v = np.array([[0,rate,0], [(rate-1)*np.sin(d),(rate-1)*np.cos(d),0],
                      [-rate*f,g+.5*rate,-f*g/z]])
        t = np.pi/6-d
        loop = np.r_[0,t+.16*np.exp(1j*np.linspace(0,2*np.pi,13)),0]
        q = model.continue_path(x, v, np.r_[loop,loop[1:]], rtol=1.e-12, atol=1.e-14)
        y = q["vertices"][len(loop)-1,0]
        assert y[-1,2].real < 0 < q["x"][-1,2].real and q["vertex_residual"] < 2e-8
        data.append(dict(mass=mass, residual=q["vertex_residual"], energy=q["energy_error"],
                         one_turn_flip_error=float(abs(y[-1,2]+z)),
                         two_turn_position=norm(q["x"]-x), two_turn_velocity=norm(q["v"]-v)))
    # The separate right-angle degeneration has reciprocal linear forms.
    left, right = {(-1, 0): 1}, {(0, -1): 1}
    for _ in range(500):
        new = ll.poisson(left, right)
        key, = new
        left, right = right, {key: 1}
    return dict(interior_root=data, right_angle_brackets=500, last_powers=key)


def geometry():
    results = []
    rng = np.random.default_rng(600)
    for n in (4, 8, 16, 32):
        graph = ll.Pinned(np.linspace(.6, 1.1, n), [(i//2, i) for i in range(1, n+1)],
                          np.linspace(.8, 1.2, n))
        profile = ll.GramProfile(graph, n/2)
        k = n**3
        v = profile.profile(k)
        formula = ll.tree_profile([i//2 for i in range(1, n+1)], k, graph.m)
        assert abs(formula["variance"]-v["variance"]) < 1.e-10
        var = np.concatenate([profile.statistic(profile.gaussian(100,rng), k)
                              for _ in range(20)]).var()
        assert abs(var-v["variance"]) < .27*v["variance"]
        out = dict(N=n, k=k, **v, sampled_variance=float(var), tree_formula=formula)
        if n <= 16:
            G = np.stack([ll.liouville(graph,n/2,k,rng)[0] for _ in range(96)])
            estimate = ll.dimension(G)
            out.update(inferred_dimension=estimate,
                       scaled_deficit=float(np.mean([ll.deficit(a,profile.centre)*k/v["d"]
                                                     for a in G])))
        results.append(out)
    return results


def spectra():
    pairs = ([0,1,1,3,4,3,6,7,7], [0,1,2,1,4,5,5,7,7])
    counts = [ll.tree_spectrum(p)["matching_counts"] for p in pairs]
    assert counts[0] == counts[1] == [1,17,117,421,856,996,643,211,29,1]
    forks = []
    for j in (1, 2, 3, 4, 32):
        p = [0, 1, 1]+list(range(3, j+2))
        n = len(p)
        B = np.eye(n+1)[1:, 1:]-np.eye(n+1)[p, 1:]
        U = np.block([[np.eye(n), B], [-B.T, np.eye(n)-B.T@B]])
        r = float(max(abs(np.linalg.eigvals(U))))
        spec = ll.tree_spectrum(p)
        info = ll.TreeModes(p).stability()
        assert info["hyperbolic"] == int(j >= 3)
        if j < 3:
            assert norm(np.linalg.matrix_power(U, spec["period"])-np.eye(2*n)) == 0
        if j == 3:
            assert spec["step_ascending"] == [1,-1,0,1,-1,1,-1,1,0,-1,1]
            assert ll.TreeModes(p).stability(growth="117628/100000")["growth_above"] == 1
            assert ll.TreeModes(p).stability(growth="117629/100000")["growth_above"] == 0
        forks.append(dict(arm=2*j, radius=r, **spec["parts"][0]))
    def specimen(limb, j=128):
        p = list(range(j+17))
        for i in range(1, j+1):
            offset = len(p)
            p += [offset+q if q else i for q in limb]
        return dict(parents=p, sensors=list(range(1, j+18)))
    a, b = map(specimen, LIMBS)
    certificate = ll.certify(a, b)
    assert certificate["equal"] and ll.verify_certificate(a,b,certificate)
    defect = ll.certify(a, dict(b,masses=[1]*(len(b["parents"])-1)+[2]))
    assert not defect["equal"]
    # Reconstruct the actual sixteen-mass limbs from boundary sweeps.
    rebuilt = []
    for limb in LIMBS:
        p = list(limb)
        counts = list(range(1, len(p)+1))
        z = ll.sweep(p, range(11), masses=counts)
        fit = ll.recover_sweep(**z)
        marks = [1]+ll.moment_plan(p)["leaves"]
        new = {k: fit[k] for k in ("parents","masses","squared_lengths","sensors")}
        test = ll.certify(dict(parents=p, masses=counts, sensors=marks), new)
        assert test["equal"]
        rebuilt.append(dict(path_sizes=fit["path_sizes"], proof=test))
    # Same simple cyclic probability measure on several unrelated realizations.
    n = 15
    models = [ll.synthesize(np.arange(1,n+1), np.ones(n)/n, index=i)
              for i in [0, 37254, math.factorial(n-1)-1]]
    return dict(nine_vertex_counts=ll.tree_spectrum(pairs[0])["matching_counts"], forks=forks,
                vertices=len(a["parents"]), sites=128, distinct=str(2**128),
                identity=certificate, changed_mass=defect, reconstructed=rebuilt,
                cyclic_count=models[0]["count"], max_residual=max(q["residual"] for q in models))


def main():
    output = dict(version=ll.__version__, planar_pendulum=pendulum(), open_rods=rods(),
                  closed_linkages=closed(), grounded_surfaces=surfaces(),
                  hinge=hinge(), Gram=geometry(), tree_spectra=spectra())
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

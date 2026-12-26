"""Spectral design, cyclic inverse problems and optimal generic sensor layouts."""
from math import factorial, prod
from collections import Counter
import numpy as np

from .spectra import _children


def design(parents, sensors=()):
    """Count root and generic marked alternatives, up to scale and relabelling."""
    ch, order = _children(parents)
    n = len(parents)
    if len(ch[0]) != 1 or any(type(v) is not int or not 1 <= v <= n for v in sensors):
        raise ValueError("Expected a planted tree, with marked vertices in 1..n")
    root = ch[0][0]
    hull = set(sensors) | {root}
    optimal = {root}
    sizes, types, classes, free = {}, {}, {}, {}
    aut = 1
    for i in reversed(order[1:]):
        sizes[i] = 1 + sum(sizes[j] for j in ch[i])
        key = tuple(sorted(types[j] for j in ch[i]))
        aut *= prod(factorial(t) for t in Counter(key).values())
        types[i] = classes.setdefault(key, len(classes))
        leaves = [j for j in ch[i] if not ch[j]]
        optimal.update(leaves[:-1])
        if i != root and len(ch[i]) == len(leaves) == 1:
            optimal.add(leaves[0])
        if i in hull:
            if i != root:
                hull.add(parents[i-1])
            free[i] = sum(sizes[j] for j in ch[i] if j not in hull)
    total = factorial(n-1)
    fixed = total//(aut*prod(sizes[i] for i in sizes if i != root))
    return dict(root=root, cyclic_count=total, cyclic_fixed_shape=fixed,
                generic_marked_count=prod(factorial(v) for v in free.values()),
                hidden_sizes={str(k): free[k] for k in sorted(free)},
                minimum_generic_sensors=sorted(optimal))


def _cycles(items, code):
    """Lehmer unranking, followed by disjoint cycle decomposition."""
    live = list(items)
    perm = {}
    for i in items:
        pos, code = divmod(code, factorial(len(live)-1))
        perm[i] = live.pop(pos)
    for first in items:
        if first not in perm:
            continue
        group = []
        i = first
        while i in perm:
            group.append(i)
            i = perm.pop(i)
        # The order after the least element is a permutation on b-1 letters.
        rest = sorted(group[1:])
        rank = 0
        for x in group[1:]:
            j = rest.index(x)
            rank = rank*len(rest)+j
            rest.pop(j)
        yield sorted(group), rank


def _split(lam, q):
    # Compress diag(lam) to the orthogonal complement of the cyclic vector.
    v = q.copy()
    v[0] += np.copysign(1., q[0])
    Q = (np.eye(len(v))-2*np.outer(v, v)/(v@v))[:, 1:]
    mu, basis = np.linalg.eigh(Q.T @ (lam[:, None]*Q))
    U = Q @ basis
    b = -(lam*q) @ U
    U *= np.where(b < 0, -1., 1.)
    if np.min(abs(b)) < np.finfo(float).eps*max(lam)*32:
        raise ArithmeticError("A cyclic projection is numerically unresolved")
    return mu, U, abs(b)


def synthesize(eigenvalues, weights, theta=1., *, parents=None, index=0,
               marked=(), tol=1e-9):
    """Realize a simple positive spectrum and the root spectral probability.

    Supply either a prescribed planted tree, or a zero-based index into the
    free-topology solutions. With free topology, optional marked rows give
    additional sensor coordinates in the eigenbasis with positive root row.
    Support detection for these rows assumes generic data. See README.
    """
    lam = np.asarray(eigenvalues, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (lam.ndim != 1 or not len(lam) or lam.shape != w.shape or
            not np.isfinite(np.r_[lam, w, theta, tol]).all() or
            theta <= 0 or not 0 < tol < .01 or min(lam) <= 0 or
            np.any(np.diff(lam) <= 0) or min(w) <= 0 or abs(w.sum()-1) > tol or
            type(index) is not int or index < 0):
        raise ValueError("Expected increasing positive eigenvalues, positive probability weights and nonnegative integer index")
    n = len(lam)
    if parents is not None:
        if len(parents) != n or index or len(marked):
            raise ValueError("For a prescribed tree use index 0, root only, one parent per mode")
        design(parents)
        ch, order = _children(parents)
        size = {}
        for i in reversed(order[1:]):
            size[i] = 1+sum(size[j] for j in ch[i])
    q = np.sqrt(w/w.sum())
    rows = np.array(marked, dtype=float) if len(marked) else np.zeros((0, n))
    if rows.ndim != 2 or rows.shape[1] != n or len(rows) >= n or not np.isfinite(rows).all():
        raise ValueError("Expected additional marked rows in the eigenbasis")
    obs = np.vstack([q, rows])
    if np.max(abs(obs @ obs.T-np.eye(len(obs)))) > tol:
        raise ValueError("Root and marked rows must be orthonormal")
    A = np.zeros((n, n))
    labels = np.zeros(len(obs), dtype=int)
    tree = []
    quotient = index

    def grow(d, axis, marks, parent, coupling, vertex=None, local=None):
        nonlocal quotient
        if vertex is None:
            vertex = len(tree)+1
        tree.append(parent)
        i = vertex-1
        A[i, i] = d @ (axis**2)
        if parent:
            A[i, parent-1] = A[parent-1, i] = -coupling
        pending = {}
        for s, row in marks.items():
            proj = axis @ row
            if abs(proj-1) <= tol:
                labels[s] = vertex
            elif abs(proj) <= tol:
                pending[s] = row
            else:
                raise ValueError("A marked vector does not match a tree axis")
        if len(d) == 1:
            if pending:
                raise ValueError("Unassigned mark")
            return
        mu, U, b = _split(d, axis)

        def add(group, submarks, child, rank):
            strength = np.linalg.norm(b[group])
            grow(mu[group], b[group]/strength, submarks, vertex, strength, child, rank)

        if parents is not None:
            start = 0
            for j in ch[vertex]:
                add(list(range(start, start+size[j])), {}, j, None)
                start += size[j]
            return
        groups = {}
        taken = set()
        for s, row in pending.items():
            x = row @ U
            key = tuple(np.flatnonzero(abs(x) > tol))
            if not key or (key not in groups and taken.intersection(key)):
                raise ValueError("Ambiguous or incompatible sensor supports")
            taken.update(key)
            groups.setdefault(key, {})[s] = x[list(key)]
        for key in sorted(groups):
            add(list(key), groups[key], None, None)
        unused = sorted(set(range(len(mu)))-taken)
        if local is None:
            quotient, local = divmod(quotient, factorial(len(unused)))
        for group, rank in _cycles(unused, local):
            add(group, {}, None, rank)

    root = 1 if parents is None else ch[0][0]
    labels[0] = root
    grow(lam, q, dict(enumerate(rows, 1)), 0, 0., root)
    if quotient:
        raise ValueError("Solution index exceeds the number of alternatives")
    if parents is not None:
        tree = list(parents)
    selector = np.eye(n)[root-1]
    x = np.linalg.solve(A, selector)
    scale = x[root-1]
    x /= scale
    conduct = np.array([(-A[i, p-1]*x[i]*x[p-1] if p else 1/scale)
                        for i, p in enumerate(tree)])
    if min(x) <= 0 or min(conduct) <= 0:
        raise ArithmeticError("Loss of positivity in mass recovery")
    # Independent round trip through physical parameters, including sensor signs.
    D = np.eye(n)
    for i, p in enumerate(tree):
        if p:
            D[i, p-1] = -1
    lengths2 = theta/conduct
    masses = x*x
    B = (D/np.sqrt(masses))*np.sqrt(theta/lengths2)[:, None]
    values, vectors = np.linalg.eigh(B.T @ B)
    vectors *= np.sign(vectors[root-1])
    err = max(np.max(abs(values-lam)/lam), np.max(abs(vectors[labels-1]-obs)))
    if not np.isfinite(err) or err > 50*tol:
        raise ArithmeticError("Failed spectral round trip. Check conditioning and sensor supports.")
    plan = design(tree, labels.tolist())
    return dict(parents=tree, masses=masses.tolist(), squared_lengths=lengths2.tolist(),
                theta=theta, sensors=labels.tolist(), index=index,
                count=plan["cyclic_fixed_shape" if parents is not None else "generic_marked_count"],
                residual=float(err))


"""First two moments of the constraint determinant, over the rationals."""
from collections import defaultdict
from fractions import Fraction as F

from .spectra import _children


def volume_bounds(parents, dimension, masses=None):
    """A priori bounds for independent Liouville sampling, with unit normals.

    All returned values are rational strings. Ratio E[D^2]/E[D]^2 bounds
    the square of the mean proposal count of VolumeSampler. The normalized
    mean D bounds the squared acceptance of ordinary Hadamard rejection.
    For continuous nonintegral masses use fraction strings when possible.
    """
    children, order = _children(parents)
    n, k = len(parents), dimension
    if type(k) is not int or k < 2:
        raise ValueError("Expected an integer dimension >= 2")
    m = [F(1)]*n if masses is None else list(map(F, masses))
    if len(m) != n or min(m) <= 0:
        raise ValueError("Expected a positive mass per moving vertex")
    mu = [F(0)]+[1/x for x in m]
    cap = min(k, 1+max(map(len, children[1:])))
    gram, overlap = [F(1)], [F(1)]
    for h in range(cap):
        gram.append(gram[-1]*F(k-h, k))
        overlap.append(overlap[-1]*F(k*(k-h+2), (k+2)*(k-h)))

    def traverse(pair):
        # Two bits on a cut edge indicate whether the child owns that
        # edge in each copy. For a single copy the second bit is zero.
        choices = [(0, 0), (1, 0)]
        if pair:
            choices.extend([(0, 1), (1, 1)])
        table = {}
        for v in reversed(order[1:]):
            dp = {(0, 0, 0): F(1)}
            for w in children[v]:
                nxt = defaultdict(F)
                for (i, j, h), a in dp.items():
                    for x, y in choices:
                        if i+x <= k and j+y <= k:
                            t = (1-x, int(pair)-y)
                            nxt[i+x, j+y, h+x*y] += a*table[w][t]
                dp = nxt
                del table[w]
            g = [a*mu[v]**i for i, a in enumerate(gram[:len(children[v])+2])]
            table[v] = {(x, y): sum(
                a*g[i+x]*g[j+y]*overlap[h+x*y] for (i, j, h), a in dp.items()
                if i+x <= k and j+y <= k) for x, y in choices}
        z = F(1)
        for v in children[0]:
            z *= table[v][1, int(pair)]
        return z

    mean = traverse(False)
    second = traverse(True)
    hadamard = F(1)
    for v, p in enumerate(parents, 1):
        hadamard *= mu[v]+mu[p]
    return dict(mean_det=str(mean), second_moment=str(second),
                expected_trials_squared_upper=str(second/mean**2),
                hadamard_acceptance_squared_upper=str(mean/hadamard))

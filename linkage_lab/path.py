"""Sharp two-end inversion at arbitrary nonnegative shifts, over the rationals."""
from fractions import Fraction as Q
from math import isqrt, prod

from .sweep import _strip, _at


def path_readings(masses, resistances, shifts):
    """Each triple is (R_11, R_nn, R_1n squared) for the normalized resolvent.

    Input order starts at the first moving mass. The first resistance
    connects it to ground. All outputs are Fractions.
    """
    m, r, s = (list(map(Q, seq)) for seq in (masses, resistances, shifts))
    n = len(m)
    if n < 2 or len(r) != n or min(m+r) <= 0 or not s or min(s) < 0:
        raise ValueError("Expected at least two masses, positive weights and nonnegative shifts")
    c = [1/x for x in r]+[Q(0)]
    num = m[0]*m[-1]*prod(c[1:-1])**2
    output = []
    for x in s:
        def minor(start, end):
            a, b = Q(0), Q(1)
            for j in range(start, end):
                a, b = b, (x*m[j]+c[j]+c[j+1])*b-c[j]**2*a
            return b
        det = minor(0, n)
        output.append((m[0]*minor(1, n)/det, m[-1]*minor(0, n-1)/det, num/det**2))
    return output


def _interp(s, values):
    row = list(values)
    for h in range(1, len(s)):
        for j in range(len(s)-1, h-1, -1):
            row[j] = (row[j]-row[j-1])/(s[j]-s[j-h])
    while len(row) > 1 and row[-1] == 0:
        row.pop()
    p = [row.pop()]
    while row:
        x = s[len(row)-1]
        p = [a-x*b for a, b in zip([row.pop()]+p, p+[0])]
    return p


def _sqrt(x):
    y = Q(isqrt(x.numerator), isqrt(x.denominator))
    if y*y != x:
        raise ValueError("Off-diagonal ratios have no rational square root")
    return y


def recover_path(shifts, readings, *, theta=1):
    """Identify a mechanical path, including its unknown number of masses.

    Uses any t>=2 distinct nonnegative shifts. A path with D edges between
    sensors is identified for t>=D even among all longer paths. The first
    mass is normalized to one. Input order agrees with path_readings.
    """
    s = list(map(Q, shifts))
    obs = [tuple(map(Q, a)) for a in readings]
    theta = Q(theta)
    if (len(s) != len(obs) or len(s) < 2 or min(s) < 0 or len(s) != len(set(s))
            or theta <= 0 or any(len(v) != 3 or min(v) <= 0 or v[0]*v[1] <= v[2] for v in obs)):
        raise ValueError("Check shifts, stiffness scale and positive definite responses")
    scale = obs[0][2]
    f = [_sqrt(scale/c) for a, b, c in obs]
    h = [(a*b-c)*u for (a, b, c), u in zip(obs, f)]
    U = _interp(s, h)
    d = len(U)
    if min(U) <= 0:
        raise ValueError("Need more data or a valid path")
    def diagonal(index):
        w = _interp(s, [v[index]*u-x*y for v, u, x, y in zip(obs, f, s, h)])
        if len(w) > d:
            raise ValueError("Inconsistent diagonal degree")
        return [a+b for a, b in zip(w+[Q(0)]*(d+1-len(w)), [Q(0)]+U)]
    left, right = diagonal(0), diagonal(1)
    rem = [Q(0)]*(2*d+1)
    for j, a in enumerate(left):
        for k, b in enumerate(right):
            rem[j+k] += a*b
    rem[0] -= scale
    den = [Q(0)]*(d+2)
    for j in reversed(range(d+2)):
        den[j] = rem[j+d-1]/U[-1]
        for k, a in enumerate(U):
            rem[j+k] -= den[j]*a
    if any(rem) or any(_at(den, x) != z for x, z in zip(s, f)):
        raise ValueError("No path within the data threshold")
    pairs = _strip(right, den)[::-1]
    norm = pairs[0][0]
    masses = [m/norm for m, _ in pairs]
    resistance = [r*norm for _, r in pairs]
    if path_readings(masses, resistance, s) != obs:
        raise ValueError("Failed path replay")
    return dict(parents=list(range(d+1)), masses=list(map(str, masses)),
                squared_lengths=[str(theta*r) for r in resistance],
                theta=str(theta), sensors=[1, d+1], leaves=[d+1], path_sizes=[d])

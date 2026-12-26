"""Previous release. Repeated square rational interpolation as reference."""
from fractions import Fraction as F
from linkage_lab.sweep import _at, _strip

def _linear(a):
    """Solve a square augmented system. Singular interpolation is skipped."""
    n = len(a)
    for i in range(n):
        j = next((j for j in range(i, n) if a[j][i]), None)
        if j is None:
            return None
        a[i], a[j] = a[j], a[i]
        pivot = a[i][i]
        a[i] = [x/pivot for x in a[i]]
        for j in range(n):
            if j != i and a[j][i]:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
    return [row[-1] for row in a]


def _chain(s, z, maximum):
    for d in range(1, maximum+1):
        # Monic denominator of degree d, numerator of degree d-1.
        system = []
        for x, y in zip(s[:2*d], z):
            p = [x**j for j in range(d)]
            system.append(p+[-y*v for v in p]+[y*x**d])
        ans = _linear(system)
        if ans is None:
            continue
        num, den = ans[:d], ans[d:]+[F(1)]
        if any(_at(den, x) == 0 or _at(num, x) != y*_at(den, x) for x, y in zip(s, z)):
            continue
        return _strip(num, den)
    raise ValueError("Insufficient shifts or inconsistent data on a hidden path")

"""Sparse canonical and log-canonical Poisson brackets of Laurent polynomials."""


def poisson(left, right, *, shifts=None, scales=None):
    """Bracket of sparse Laurent sums with coordinates (q1,p1,...).

    Keys are exponent tuples. Coefficients may be arbitrary exact scalars.
    Optional shifts[i]=(a,b) and scales[i]=c encode {q_i,p_i}=c q_i^a p_i^b.
    """
    if not left or not right:
        return {}
    n = len(next(iter(left)))
    if n < 2 or n % 2 or any(len(key) != n or any(type(x) is not int for x in key)
                           for table in (left, right) for key in table):
        raise ValueError("Use integer exponent pairs")
    d = n//2
    shifts = [(0, 0)]*d if shifts is None else shifts
    scales = [1]*d if scales is None else scales
    if (len(shifts) != d or len(scales) != d or
            any(len(pair) != 2 or any(type(x) is not int for x in pair) for pair in shifts)):
        raise ValueError("One pair of shifts and one scale per coordinate pair")
    out = {}
    for a, u in left.items():
        for b, v in right.items():
            for i, ((j, k), c) in enumerate(zip(shifts, scales)):
                t = 2*i
                det = a[t]*b[t+1]-a[t+1]*b[t]
                if det:
                    h = [x+y for x, y in zip(a, b)]
                    h[t] += j-1
                    h[t+1] += k-1
                    key = tuple(h)
                    out[key] = out.get(key, 0)+c*u*v*det
    return {a: v for a, v in out.items() if v != 0}

"""Rational certificates for equality of full transfer matrices."""
from fractions import Fraction as F
from math import isqrt

from .spectra import _children


def _prepare(parents, sensors, masses=None, squared_lengths=None, theta=1):
    _children(parents)
    n = len(parents)
    m = list(map(F, [1]*n if masses is None else masses))
    l2 = list(map(F, [1]*n if squared_lengths is None else squared_lengths))
    if len(m) != n or len(l2) != n or min(m+l2+[F(theta)]) <= 0:
        raise ValueError("Provide positive physical parameters for every mass")
    if (not sensors or len(set(sensors)) != len(sensors) or
            any(type(i) is not int or not 1 <= i <= n for i in sensors)):
        raise ValueError("Expected distinct sensor labels 1..n")
    sensors = [v-1 for v in sensors]
    # C=M^(-1)D^T diag(theta/l^2)D, A=M^(1/2) C M^(-1/2)
    C = [{i:F(0)} for i in range(n)]
    for i, p in enumerate(parents):
        b = F(theta)/l2[i]
        C[i][i] += b/m[i]
        if p:
            j = p-1
            C[j][j] += b/m[j]
            C[j][i], C[i][j] = -b/m[j], -b/m[i]
    return m, sensors, C


def _stream(data):
    m, S, C = data
    X = [[F(i == j) for j in S] for i in range(len(m))]
    while True:
        yield [[(X[i][a]*abs(X[i][a]))*m[i]/m[j] for a, j in enumerate(S)]
               for i in S]
        X = [[sum(v*X[j][a] for j, v in row.items()) for a in range(len(S))]
             for row in C]


def moments(orders, *, signed_squares=False, **model):
    """Generate orders 0..orders inclusive. Optionally return h*abs(h) per entry."""
    if type(orders) is not int or orders < 0:
        raise ValueError("Expected nonnegative maximum order")
    gen = _stream(_prepare(**model))

    def encode(x):
        if signed_squares:
            return str(x)
        a, b = isqrt(abs(x.numerator)), isqrt(x.denominator)
        if a*a != abs(x.numerator) or b*b != x.denominator:
            raise ValueError("Irrational entry. Use signed_squares=True or compare directly.")
        return str(F(-a if x < 0 else a, b))
    return [[[encode(x) for x in row] for row in next(gen)] for _ in range(orders+1)]


def compare(left, right):
    """Certify every moment by Cayley-Hamilton, or exhibit the first mismatch."""
    a, b = _prepare(**left), _prepare(**right)
    if len(a[1]) != len(b[1]):
        raise ValueError("Match the numbers of sensors")
    m = len(a[1])
    bound = len(a[0])+len(b[0])
    stream, other = _stream(a), _stream(b)
    for h in range(bound):
        x, y = next(stream), next(other)
        if x != y:
            i, j = next((i,j) for i in range(m) for j in range(i+1) if x[i][j] != y[i][j])
            return dict(equal=False, order=h, sensor_indices=[i,j],
                        signed_squares=[str(x[i][j]), str(y[i][j])])
    return dict(equal=True, orders_checked=bound, sensors=m)


"""Full-matrix spectral prediction and optimal sampling on a shift interval.

The error bound is a mathematical measurement bound in exact arithmetic.
The evaluators here use floating point. No eigensolves or state data.
"""
from dataclasses import dataclass
import numpy as np


def _parameters(band):
    a, b = map(float, band)
    if not np.isfinite([a, b, b-a]).all() or not a < b:
        raise ValueError("Expected a finite spectral interval")
    return a, b


def _interval(band):
    a, b = map(float, band)
    if np.isfinite(a) and b == np.inf:
        return a, b
    return _parameters((a, b))


def _coords(s, band):
    a, b = _interval(band)
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(a+s <= 0):
        raise ValueError("Need a vector of finite admissible shifts")
    if b == np.inf:
        return -.25*np.log(a+s)
    return .25*np.log1p((b-a)/(s+a))


def _error(product):
    return 2*abs(product)/(1+product*product)


def relative_radius(band, nodes, targets, *, moment_degree=0):
    """Sharp worst relative operator error. A repeated node denotes a jet."""
    if type(moment_degree) is not int or moment_degree < -1:
        raise ValueError("Use -1 for unknown normalization or the highest known moment degree")
    a, b = _interval(band)
    points = _coords(nodes, (a, b))
    if b != np.inf:
        points = np.r_[np.zeros(moment_degree+1), points]
    return _error(np.prod(np.tanh(_coords(targets, band)[:, None]-points), axis=1))


def _peaks(lo, hi, u, multiplicity):
    # Derivative of log absolute product is sum of 2/sinh(2 distance).
    # It is strictly decreasing on every gap, including the two end gaps.
    roots = np.r_[np.zeros(multiplicity), u]
    l, r = np.r_[lo, u], np.r_[u, hi]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for _ in range(58):
            x = (l+r)*.5
            pos = (1/np.sinh(2*(x[:, None]-roots))).sum(axis=1) > 0
            l, r = np.where(pos, x, l), np.where(pos, r, x)
        x = (l+r)*.5
        logs = np.log(np.abs(np.tanh(x[:, None]-roots))).sum(axis=1)
    return x, logs


@dataclass(frozen=True)
class ShiftDesign:
    """Nodes and near-alternation check. Numbers use floating point."""
    shifts: tuple
    peak_shifts: tuple
    lower: float
    upper: float
    iterations: int


def optimal_shifts(band, window, count, *, tolerance=1e-10, max_iter=70, moment_degree=0):
    """Minimize the maximum relative radius over a compact shift interval.

    Uses damped Newton iteration on log peak heights and a separate
    alternation test. Raises on loss of resolution or failed convergence.
    """
    a, b = _interval(band)
    if type(moment_degree) is not int or moment_degree < -1:
        raise ValueError("Use -1 for unknown normalization or the highest known moment degree")
    multiplicity = 0 if b == np.inf else moment_degree+1
    if type(count) is not int or count < 0:
        raise ValueError("Use a nonnegative integer count")
    if type(max_iter) is not int or max_iter < 1 or not 0 < tolerance < 1:
        raise ValueError("Check tolerance and iteration limit")
    hi, lo = _coords(window, band)
    if not lo < hi or (b != np.inf and lo <= 0):
        raise ValueError("Use an increasing window with resolved endpoints")
    def invert(x):
        if b == np.inf:
            return tuple(float(y) for y in (np.exp(-4*x[::-1])-a))
        return tuple(float(y) for y in ((b-a)/np.expm1(4*x[::-1])-a))
    alpha = (np.arange(count)+.5)/max(1, count)
    length = hi-lo
    u = lo+length*((1-np.cos(np.pi*alpha))*.5+length*alpha)/(1+length)
    for iteration in range(max_iter):
        x, z = _peaks(lo, hi, u, multiplicity)
        if not np.isfinite(z).all():
            break
        spread = np.ptp(z)
        if spread <= tolerance:
            nodes = invert(u)
            u = _coords(nodes, band)[::-1]
            x, z = _peaks(lo, hi, u, multiplicity)
            if (np.ptp(z) > tolerance*5 or not np.isfinite(z).all()
                    or np.any(np.diff(np.r_[lo, u, hi]) <= 0)
                    or not np.exp(z.min()) > 0):
                break
            return ShiftDesign(nodes, invert(x), float(_error(np.exp(z.min()))),
                               float(_error(np.exp(z.max()))), iteration+1)
        with np.errstate(over="ignore"):
            jac = -2/np.sinh(2*(x[:, None]-u))
        delta = np.linalg.solve(np.diff(jac, axis=0), -np.diff(z))
        for damping in range(30):
            candidate = u+delta*(.5**damping)
            if np.min(np.diff(np.r_[lo, candidate, hi])) <= 0:
                continue
            if np.ptp(_peaks(lo, hi, candidate, multiplicity)[1]) < spread:
                u = candidate
                break
        else:
            break
    raise ArithmeticError("Did not resolve equioscillation in floating point")


class RelativePredictor:
    """Reusable linear minimax predictor of symmetric full responses.

    An evaluator returns a stack (number of targets, p, p). weights()
    gives the coefficients on [normalization, *values]. Absolute weights
    propagate componentwise error budgets. No consistency test on data.
    Set normalization=None when unknown, or b=np.inf for a half-line.
    In both cases the first weight is zero. Supply at least one value
    when normalization=None.
    """

    def __init__(self, band, normalization, shifts, values):
        self.band = a, b = _interval(band)
        self.shifts = np.array(shifts, float, copy=True)
        self._u = _coords(self.shifts, self.band)
        self._normalized = normalization is not None and b != np.inf
        self._r = r = np.tanh(self._u) if self._normalized else self._u
        if normalization is None:
            values = list(values)
            if not values:
                raise ValueError("Unknown normalization requires a full reading")
            normalization = np.zeros_like(values[0], dtype=float)
        if len(np.unique(r)) != len(r) or (self._normalized and np.any((r <= 0) | (r >= 1))):
            raise ValueError("Need distinct nodes resolved in floating point")
        v = np.asarray([normalization, *values], dtype=float)
        if (v.ndim != 3 or v.shape[0] != 1+len(r) or v.shape[1] != v.shape[2]
                or not v.shape[1] or not np.isfinite(v).all()
                or not np.allclose(v, v.transpose(0, 2, 1), rtol=1e-10, atol=1e-13)):
            raise ValueError("One finite symmetric matrix per shift and a normalization required")
        self._data = (v+v.transpose(0, 2, 1))/2
        t = np.tanh(self._u[:, None]-self._u)
        np.fill_diagonal(t, 1.)
        self._den = np.prod(t, axis=1)
        self._scale = np.sqrt(a+self.shifts)
        if b != np.inf:
            self._scale *= np.sqrt(b+self.shifts)
        if np.any(self._den == 0) or (self._normalized and np.prod(r) == 0):
            raise ArithmeticError("Node products underflow. Reduce the design size.")

    def weights(self, targets):
        a, b = self.band
        s = np.asarray(targets, dtype=float)
        u = _coords(s, self.band)
        r, x = self._r, np.tanh(u)
        if self._normalized and np.any(x >= 1):
            raise ArithmeticError("Target too close to the lower pole for floating evaluation")
        factors = np.tanh(u[:, None]-self._u)
        n = len(r)
        left = np.cumprod(np.column_stack((np.ones(len(x)), factors)), axis=1)
        right = np.cumprod(np.column_stack((factors, np.ones(len(x))))[:, ::-1], axis=1)[:, ::-1]
        prod = left[:, -1]
        phi = np.sqrt(a+s)
        if b != np.inf:
            phi *= np.sqrt(b+s)
        if self._normalized:
            h = (1-x*x)/(1+(x*prod)**2)/phi
            norm = h*prod/np.prod(-r)
            w = ((x*h)[:, None] * (1-r*r) * left[:, :-1]*right[:, 1:]
                 /((1-x[:, None]*r)**2*r*self._den))*self._scale
        else:
            norm = np.zeros(len(x))
            # Evaluate sech^2 without cancellation at far-away shifts.
            t = np.exp(-2*abs(u[:, None]-self._u))
            w = 4*t/(1+t)**2 * left[:, :-1]*right[:, 1:]/self._den
            w *= self._scale / (phi*(1+prod**2))[:, None]
        result = np.column_stack((norm, w))
        for i in range(n):
            mask = s == self.shifts[i]
            result[mask] = 0.
            result[mask, i+1] = 1.
        if not np.isfinite(result).all():
            raise ArithmeticError("Ill-conditioned node products")
        return result

    def __call__(self, targets):
        return np.einsum("ij,jkl->ikl", self.weights(targets), self._data, optimize=True)

    def radius(self, targets):
        return relative_radius(self.band, self.shifts, targets, moment_degree=0 if self._normalized else -1)



def extremal_pair(band, nodes, *, moment_degree=0):
    """Two positive finite measures witnessing the relative lower bound.

    Returns two (spectral points, weights) pairs. The two transforms agree
    on all nodes including repetitions (jets) and the specified moments.
    Pass -1 for unknown mass. Otherwise the measures are probabilities.
    Roots on the unit circle are obtained by monotone phase bisection.
    """
    a, b = _parameters(band)
    if type(moment_degree) is not int or moment_degree < -1:
        raise ValueError("Use -1 or a nonnegative integer moment degree")
    if not len(nodes) and moment_degree == -1:
        raise ValueError("Need a moment or a shift")
    u = np.r_[np.zeros(1+moment_degree), _coords(nodes, band)]
    r = np.tanh(u)
    if np.any(r >= 1):
        raise ArithmeticError("Node too close to a band pole")
    k = np.arange(len(r)+1)
    low, high = np.zeros(len(k)), np.full(len(k), np.pi)
    for _ in range(60):
        t = ((low+high)*.25)[:, None]
        angle = 2*np.arctan2((1+r)*np.sin(t), (1-r)*np.cos(t)).sum(axis=1)
        mask = angle < np.pi*k
        low, high = np.where(mask, t[:, 0]*2, low), np.where(mask, high, t[:, 0]*2)
    theta = (low+high)*.5
    theta[0], theta[-1] = 0., np.pi
    x = a+(b-a)*np.sin(theta*.5)**2
    dp = ((1-r*r)/((1-r)**2+4*r*np.sin(theta[:, None]*.5)**2)).sum(axis=1)
    weights = np.where((k == 0) | (k == len(r)), 1., 2.)/dp
    p0 = np.prod(-r)
    if abs(p0) >= 1:
        raise ArithmeticError("Insufficient precision for extremal masses")
    masses = [(1+p0)/(1-p0), (1-p0)/(1+p0)]
    if not np.allclose([weights[i::2].sum() for i in (0, 1)], masses, atol=1e-10, rtol=1e-12):
        raise ArithmeticError("Insufficient precision to compute extremal weights")
    return tuple((x[j::2].copy(), weights[j::2].copy()) for j in (0, 1))

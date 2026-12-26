"""Fast floating response intervals for strict full-matrix data on a band."""
import numpy as np
from .minimax import _coords, _parameters


def _sym(a):
    return (a+a.swapaxes(-1, -2))/2


def _divide(x, y):
    return np.linalg.solve(y.swapaxes(-1, -2), x.swapaxes(-1, -2)).swapaxes(-1, -2)


class SchurSweep:
    """Matrix Schur recursion. Use MixedBounds for singular or exact data.

    This is a numerical evaluator, not a verified bound for rounded data.
    Inputs must be independent with positive definite normalization, and
    all successive Schur parameters must be strict contractions. Order is
    the supplied order. No observations are used after fitting.
    """
    def __init__(self, band, normalization, shifts, values, *, margin=1e-11):
        self.band = a, b = _parameters(band)
        if not 0 <= margin < 1:
            raise ValueError("Use a defect margin between zero and one")
        M = np.array(normalization, dtype=float)
        if (M.ndim != 2 or not M.shape[0] or M.shape[0] != M.shape[1]
                or not np.isfinite(M).all() or not np.allclose(M, M.T, rtol=1e-12, atol=0)):
            raise ValueError("Expected a positive definite normalization")
        self._C = np.linalg.cholesky(M)
        self._I = np.eye(len(M))
        C = np.linalg.solve(self._C, self._I)
        s = np.array(shifts, dtype=float)
        u = _coords(s, self.band)
        if len(np.unique(u)) != len(s):
            raise ValueError("Distinct resolved shifts required")
        values = list(values)
        if len(values) != len(u):
            raise ValueError("One full value per shift required")
        self._params = []
        self.defects = []
        if not len(u):
            return
        Y = np.array(values, float)
        if (Y.shape != (len(u), *M.shape) or not np.isfinite(Y).all()
                or not np.allclose(Y,Y.transpose(0,2,1),rtol=1.e-8,atol=1.e-13)):
            raise ValueError("Expected finite symmetric readings")
        F = (C @ _sym(Y) @ C.T)*(np.sqrt(a+s)*np.sqrt(b+s))[:, None, None]
        if np.any(np.linalg.eigvalsh(F) <= 0):
            raise ValueError("Nonpositive full reading")
        values = _sym(_divide(F-self._I, F+self._I))/np.tanh(u)[:, None, None]
        for j, t in enumerate(u):
            A = values[0]
            evals, Q = np.linalg.eigh(A)
            diag = 1-evals**2
            if not diag.min() > margin:
                raise ValueError(f"Step {j} is not strictly resolved. Use MixedBounds or check data.")
            self.defects.append(float(diag.min()))
            D = (Q*np.sqrt(diag))@Q.T
            self._params.append((t, A, D))
            if j+1 < len(u):
                Di = (Q/np.sqrt(diag))@Q.T
                Z = Di@(values[1:]-A)@Di
                values = _sym(_divide(Z, self._I-A@Z))/np.tanh(u[j+1:]-t)[:, None, None]

    def bounds(self, targets):
        """Sorted, approximate lower and upper matrices per target."""
        s = np.asarray(targets, float)
        u = _coords(s, self.band)
        a, b = self.band
        C, I = self._C, self._I
        def endpoint(sign):
            g = np.broadcast_to(sign*I, (len(s), *I.shape))
            for t, A, D in reversed(self._params):
                v = np.tanh(u-t)[:, None, None]*g
                g = _sym(A+D@_divide(v, I+A@v)@D)
            v = np.tanh(u)[:, None, None]*g
            return _sym(C@_divide(I+v, I-v)@C.T)/(np.sqrt(a+s)*np.sqrt(b+s))[:, None, None]
        left, right = endpoint(-1.), endpoint(1.)
        reverse = np.zeros(len(s), dtype=bool)
        for t, _, _ in self._params:
            reverse ^= u < t
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ArithmeticError("Failed evaluation. Use a higher precision model.")
        tmp = left[reverse].copy()
        left[reverse] = right[reverse]
        right[reverse] = tmp
        return left, right

    def __call__(self, targets):
        """The simultaneous conditional minimax relative prediction."""
        l, u = self.bounds(targets)
        return _sym(2*l@np.linalg.solve(l+u, u))

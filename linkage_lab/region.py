"""Joint, noisy port observations. Optional SDP search, rational dual replay."""
from fractions import Fraction as Q

import numpy as np

from .ports import _arr, _q, _pivots, _eye


def _sym(a):
    return (a+a.T)*Q(1, 2)


def _pairs(rows, cols):
    """Frobenius pairing."""
    return sum((rows*cols).flat, Q(0))



class PortRegion:
    """Finite-band linear observations of a joint state/input Gram matrix.

    directions[i] is the load at shifts[i]. Observations (i,j,low,high)
    constrain G[i,j], ordering all m states followed by all p inputs.
    Use (i,m+k,...) for output k and (i,i,...) for a scalar slope.
    Objectives are lists (i,j,coefficient). Use the negative objective
    for lower bounds. All public indices are zero based.
    """
    def __init__(self, normalization, band, shifts, directions, observations):
        self.M = M = _arr(normalization)
        if M.ndim != 2 or not len(M):
            raise ValueError("Use a square, nonempty normalization")
        _pivots(M, "Normalization")
        a, b = map(_q, band)
        shifts = list(map(_q, shifts))
        if not 0 <= a < b or not shifts or min(shifts) <= -a:
            raise ValueError("Check the spectral band and shifts")
        self.m, self.p = m, p = len(shifts), len(M)
        self.size = m+p
        V = _arr(directions, (m, p)).T
        self.matrices = tuple(np.vstack((np.diag([s+t for s in shifts]), -V))
                              for t in (a, b))
        self.trace_limit = sum(M.diagonal())+sum((v@M@v)/(a+s)**2
                                                for v, s in zip(V.T, shifts))
        self.boxes = []
        for i, j, low, high in observations:
            self._check(i, j)
            u, w = _q(low), _q(high)
            if w < u:
                raise ValueError("Reversed interval")
            self.boxes.append((i, j, u, w))

    def _check(self, i, j):
        if any(type(x) is not int or x < 0 or x >= self.size for x in (i, j)):
            raise ValueError("Invalid Gram index")

    def _objective(self, terms):
        c = _eye(self.size)*0
        for i, j, w in terms:
            self._check(i, j)
            c[i, j] += _q(w)
        return _sym(c)

    def _residual(self, terms, proof):
        n, m, p = self.size, self.m, self.p
        C = self._objective(terms)
        E = _arr(proof["equations"], (n, m))
        Z = _sym(_arr(proof["normalization"], (p, p)))
        total = _pairs(Z, self.M)
        C[m:, m:] -= Z
        prices = proof["prices"]
        if len(prices) != len(self.boxes):
            raise ValueError("Wrong price count")
        for (i, j, l, h), y in zip(self.boxes, prices):
            y = _q(y)
            total += max(y*l, y*h)
            C[i, j] -= y
        return total, [_sym(C-E@D.T) for D in self.matrices]

    def verify(self, terms, proof):
        """Check the proposed certificate over Q and return its upper bound.

        Proves an implication for every feasible model. Feasibility of
        the data is a separate assertion. No optimizer is used here.
        """
        total, residuals = self._residual(terms, proof)
        delta = _q(proof["allowance"])
        if delta < 0:
            raise ValueError("Negative allowance")
        for r in residuals:
            _pivots(delta*_eye(self.size)-r, "Dual certificate")
        return total+delta*self.trace_limit

    def bound(self, terms, *, solver="CLARABEL", **options):
        """Search with CVXPY. Return (verified Fraction upper bound, JSON proof).

        Solver tolerances affect tightness. The signed direction and all
        input observations are independently reapplied during verification.
        """
        import cvxpy as cp
        terms = list(terms)
        C = self._objective(terms)
        A, B = [np.asarray(x, float) for x in self.matrices]
        n, m = self.size, self.m
        P, Qm = (cp.Variable((n, n), PSD=True) for _ in range(2))
        G = P+Qm
        cons = [P@A+Qm@B == 0, G[m:, m:] == np.asarray(self.M, float)]
        for i, j, low, high in self.boxes:
            cons.extend((G[i, j] <= float(high), G[i, j] >= float(low)))
        problem = cp.Problem(cp.Maximize(cp.sum(cp.multiply(np.asarray(C, float), G))), cons)
        problem.solve(solver=solver, **options)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise ArithmeticError(f"No candidate certificate from optimizer ({problem.status})")
        prices = [cons[i].dual_value-cons[i+1].dual_value for i in range(2, len(cons), 2)]
        # Dyadic rounding gives small common denominators in the PSD replay.
        def encode(a):
            return [[str(Q(float(x))) for x in row] for row in a]
        proof = dict(equations=encode(cons[0].dual_value),
                     normalization=encode(cons[1].dual_value), prices=encode([prices])[0])
        _, residuals = self._residual(terms, proof)
        max_ev = max(np.linalg.eigvalsh(np.asarray(r, float))[-1] for r in residuals)
        delta = max(Q(1, 2**46), Q(float(max_ev))*Q(101, 100))
        while True:
            proof["allowance"] = str(delta)
            try:
                return self.verify(terms, proof), proof
            except ValueError:
                delta *= 2

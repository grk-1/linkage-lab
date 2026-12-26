"""Rational mode counts, marked visibility and drift-kick stability."""
from fractions import Fraction as Q

from .spectra import _children


class TreeModes:
    """Positive masses and squared lengths. Vertex 0 is fixed.

    Tests are exact for rational data. Use decimal or fraction strings to
    avoid the exact binary values of floating point inputs.
    """

    def __init__(self, parents, masses=None, squared_lengths=None, theta=1):
        self.p = list(parents)
        self.ch, order = _children(self.p)
        self.order = order[:0:-1]
        n = len(self.p)
        self.m = [Q(0)]+list(map(Q, [1]*n if masses is None else masses))
        ell = list(map(Q, [1]*n if squared_lengths is None else squared_lengths))
        if len(self.m) != n+1 or len(ell) != n or min(self.m[1:]+ell+[Q(theta)]) <= 0:
            raise ValueError("Expected positive parameters, one per moving vertex")
        self.c = [Q(0)]+[Q(theta)/l for l in ell]
        self.d = [c+sum(self.c[w] for w in children) for c, children in zip(self.c, self.ch)]

    def count(self, squared_frequency, sensors=()):
        """Inertia of K-s M and rank of the marked spectral residue at s."""
        s = Q(squared_frequency)
        marks = list(sensors)
        if any(type(v) is not int or v < 1 or v > len(self.p) for v in marks):
            raise ValueError("Check marked indices")
        marks = set(marks)
        # Maintain independent scalar pivots and a second set of constrained
        # messages. A free child with zero pivot forces the parent to zero.
        diag = [d-s*m for d, m in zip(self.d, self.m)]
        piv = diag.copy()
        lo = hi = zero = 0
        forced = set()
        # When imposing the marked zeros, the possible interface (p,x) is
        # x=r*p, p=0 with x free, or p=x=0. Count extra internal nullity
        # with (p,x) fixed. The child equations never prescribe p alone
        # without a homogeneous subspace of one of these forms.
        free = object()
        both = object()
        msg = {}
        invisible = 0
        for v in self.order:
            p, c, h = self.p[v-1], self.c[v], piv[v]
            if v in forced:
                # Congruence on the zero child and its parent removes both.
                lo += 1
                hi += 1
            elif h:
                lo += int(h < 0)
                hi += int(h > 0)
                if p:
                    piv[p] -= c*c/h
            elif not p or p in forced:
                zero += 1
            else:
                forced.add(p)
            if marks:
                here = diag[v]
                fixed = v in marks
                nf = 0
                for w in self.ch[v]:
                    t = msg.pop(w)
                    if t is free:
                        fixed = True
                        nf += 1
                    elif t is both:
                        fixed = True
                    else:
                        here -= self.c[w]*t
                if nf:
                    # A single equation fixes the sum of these free coordinates.
                    invisible += nf-1
                    msg[v] = Q(0)
                elif fixed:
                    msg[v] = both
                else:
                    msg[v] = c/here if here else free
                if not p and msg[v] is free:
                    invisible += 1
        if not marks:
            invisible = zero
        return dict(below=lo, equal=zero, above=hi, invisible=invisible, visible=zero-invisible)

    def bracket(self, index, *, bits=32):
        """Enclose the one-based ordered squared frequency by a dyadic search."""
        if (type(index) is not int or not 1 <= index <= len(self.p)
                or type(bits) is not int or bits < 0):
            raise ValueError("Invalid index or precision")
        lo = Q(0)
        hi = max(2*self.d[i]/self.m[i] for i in self.order)
        for _ in range(bits):
            x = (lo+hi)/2
            r = self.count(x)
            if r["below"] >= index:
                hi = x
            elif r["below"]+r["equal"] < index:
                lo = x
            else:
                return x, x
        return lo, hi

    def stability(self, step=1, growth=1, sensors=()):
        """Count reciprocal multiplier pairs by spectral radius of the frozen step."""
        h, r = Q(step), Q(growth)
        if h == 0 or r < 1:
            raise ValueError("Nonzero drift and growth threshold at least one required")
        threshold = (r+1)**2/(h*h*r)
        cut = self.count(threshold, sensors)
        edge = cut if r == 1 else self.count(4/(h*h), sensors)
        return dict(elliptic=edge["below"], jordan=edge["equal"], hyperbolic=edge["above"],
                    growth_above=cut["above"], threshold_squared_frequency=str(threshold),
                    at_threshold=cut["equal"], invisible_at_threshold=cut["invisible"])

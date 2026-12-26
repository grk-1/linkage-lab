"""Cartesian mechanics on trees. All edge rows are indexed by their child.

Mass solves use k by k blocks at joints, even on a hub with thousands of
incident rods. Chains take a tridiagonal route. The pivot is never a row.
"""
import numpy as np

from .spectra import _children


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(norm > 0):
        raise ArithmeticError("Zero direction")
    return x/norm


def _tridiagonal(diag, lo, hi, rhs):
    """Eliminate odd vertices at each level and accumulate log pivots."""
    a, b = diag, rhs
    levels = []
    ld = 0.
    while len(a) > 1:
        d, h = a[1::2], b[1::2]
        if np.any(d <= 0):
            raise ArithmeticError("Nonpositive constraint pivot")
        u, w = lo[::2], hi[1::2]
        levels.append((d, h, u, w))
        ld += np.log(d).sum()
        x, y = a[::2].copy(), b[::2].copy()
        left = hi[::2]/d
        right = lo[1::2]/d[:len(w)]
        x[:len(d)] -= left*u
        x[1:] -= right*w
        y[:len(d)] -= left*h
        y[1:] -= right*h[:len(w)]
        lo, hi = -right*u[:len(w)], -left[:len(w)]*w
        a, b = x, y
    if not a[0] > 0:
        raise ArithmeticError("Nonpositive constraint pivot")
    x = b/a
    ld += np.log(a[0])
    for d, h, u, w in reversed(levels):
        y = np.empty(len(x)+len(d))
        y[::2] = x
        r = h-u*x[:len(d)]
        r[:len(w)] -= w*x[1:]
        y[1::2] = r/d
        x = y
    return x, float(ld)


class CartesianTree:
    """Positions and velocities have shape (n, k). Up is the last coordinate."""

    def __init__(self, parents, masses=None, lengths=None, gravity=0.):
        self.parents = list(parents)
        self.children, order = _children(self.parents)
        self.n = n = len(parents)
        self.m = np.ones(n) if masses is None else np.array(masses, dtype=float)
        self.lengths = np.ones(n) if lengths is None else np.array(lengths, dtype=float)
        self.gravity = float(gravity)
        if (self.m.shape != (n,) or self.lengths.shape != (n,) or
                not np.isfinite(np.r_[self.m, self.lengths, self.gravity]).all()
                or min(self.m) <= 0 or min(self.lengths) <= 0):
            raise ValueError("Expected finite positive lengths and masses")
        self.p = np.array(parents)-1
        self.order = np.array(order[1:])-1
        self.path = self.parents == list(range(n))
        self.levels = []
        if not self.path:
            layer = self.children[0]
            while layer:
                self.levels.append(np.array(layer)-1)
                layer = [w for v in layer for w in self.children[v]]

    def _array(self, data):
        a = np.asarray(data, dtype=float)
        if (a.ndim != 2 or len(a) != self.n or a.shape[1] < 2 or not np.isfinite(a).all()):
            raise ValueError("Expected finite rows of dimension k >= 2")
        return a

    def differences(self, x):
        """Form the edge vectors or velocity differences."""
        x = self._array(x)
        return x-np.vstack((x, np.zeros((1, x.shape[1]))))[self.p]

    def positions(self, directions):
        u = self._array(directions)
        if not np.allclose(_dot(u, u), 1, rtol=0., atol=2e-10):
            raise ValueError("Expected unit vectors")
        x = u*self.lengths[:, None]
        if self.path:
            return x.cumsum(axis=0)
        for v in self.levels[1:]:
            x[v] += x[self.p[v]]
        return x

    def project(self, vectors, normals, target=None, *, along=None):
        """Return the corrected vectors and log determinant of the normal solve.

        The desired dot of normals with vertex differences is target (zero
        by default). Impulses act along the old normals if along is given.
        This oblique solve requires positive local pivots.
        """
        r, x = self._array(normals), self._array(vectors)
        a = r if along is None else self._array(along)
        b = np.zeros(self.n) if target is None else np.asarray(target, dtype=float)
        if x.shape != a.shape or x.shape != r.shape or b.shape != (self.n,) or not np.isfinite(b).all():
            raise ValueError("Mismatched constraint data")
        if self.path:
            mu = 1/self.m
            diag = (mu+np.r_[0., mu[:-1]])*_dot(r, a)
            lo = -mu[:-1]*_dot(r[1:], a[:-1])
            hi = -mu[:-1]*_dot(r[:-1], a[1:])
            z, ld = _tridiagonal(diag, lo, hi, _dot(r, self.differences(x))-b)
            j = z[:, None]*a
            j[:-1] -= j[1:]
            y = x-j*mu[:, None]
        else:
            y, ld = self._blocks(x, r, a, b)
        if not np.isfinite(y).all() or not np.isfinite(ld):
            raise ArithmeticError("Nonfinite projection")
        return y, ld

    def _blocks(self, x, r, a, b):
        n, k = x.shape
        H = self.m[:, None, None]*np.eye(k)
        z = x*self.m[:, None]
        free, gain = np.empty_like(x), np.empty_like(x)
        ld = -k*np.log(self.m).sum()
        for v in reversed(self.levels):
            h = H[v]
            sign, log = np.linalg.slogdet(h)
            # Explicit final column axis for both NumPy 1.x and 2.x.
            sol = np.linalg.solve(h, np.stack((z[v], a[v]), axis=2))
            f, u = sol[:, :, 0], sol[:, :, 1]
            d = _dot(r[v], u)
            if np.any(sign <= 0) or np.any(d <= 0):
                raise ArithmeticError("Step exceeds local projection chart")
            ld += np.sum(log+np.log(d))
            gain[v] = u/d[:, None]
            residual = _dot(r[v], f)-b[v]
            free[v] = f-gain[v]*residual[:, None]
            p = self.p[v]
            if p[0] != -1:
                scaled = a[v]/d[:, None]
                np.add.at(H, p, scaled[:, :, None]*r[v, None, :])
                np.add.at(z, p, scaled*residual[:, None])
        for v in self.levels[1:]:
            free[v] += gain[v]*_dot(r[v], free[self.p[v]])[:, None]
        return free, float(ld)

    def state(self, directions, energy, rng=None):
        """Lift given directions by drawing a uniform kinetic sphere velocity."""
        rng = np.random.default_rng(rng)
        u = self._array(directions)
        x = self.positions(u)
        kinetic = energy-self.gravity*(self.m@x[:, -1])
        if not np.isfinite(kinetic) or kinetic <= 0:
            raise ValueError("Energy must exceed current potential")
        v, _ = self.project(rng.normal(size=x.shape)/np.sqrt(self.m[:, None]), u)
        return x, v*np.sqrt(2*kinetic/(self.m@_dot(v, v)))

    def gram(self, x, v):
        """Convert Cartesian data to the Pinned model, with e pointing up."""
        x, v = self._array(x), self._array(v)
        F = np.column_stack((np.eye(1, x.shape[1], x.shape[1]-1).ravel(), x.T, v.T))
        return F.T@F

    def energy(self, x, v):
        x, v = self._array(x), self._array(v)
        return float(self.m@(.5*_dot(v, v)+self.gravity*x[:, -1]))

    def residual(self, x, v):
        r = self.differences(x)
        return (_dot(r, r)/self.lengths**2-1, _dot(r, self.differences(v))/self.lengths**2)

    def step(self, x, v, h, *, tol=2e-12, iterations=20):
        """RATTLE with displacement updates. The input must be a valid state."""
        x, v = self._array(x), self._array(v)
        if (x.shape != v.shape or not np.isfinite([h, tol]).all() or not h or tol <= 0
                or type(iterations) is not int or iterations < 1):
            raise ValueError("Check state, signed step, tolerance and iteration count")
        old = self.differences(x)
        u = v.copy()
        u[:, -1] -= self.gravity*h/2
        for _ in range(iterations):
            r = old+h*self.differences(u)
            err = _dot(r, r)-self.lengths**2
            if np.max(np.abs(err)/self.lengths**2) <= tol:
                break
            correction, _ = self.project(np.zeros_like(u), r, -err/(2*h), along=old)
            u += correction
        else:
            raise ArithmeticError("Position projection failed. Reduce the step.")
        if np.any(_dot(old, r) <= 0):
            raise ArithmeticError("Step exceeds local projection chart")
        y = x+h*u
        u[:, -1] -= self.gravity*h/2
        return y, self.project(u, r)[0]

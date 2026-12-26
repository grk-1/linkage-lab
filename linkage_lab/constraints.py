"""Affine rod constraints with a coupled kinetic metric and tangent transport."""
import numpy as np


def _dot(x, y):
    return np.sum(x*y, axis=-1)


class Constraints:
    """||B x + offsets|| = lengths row by row. M is SPD on the joint index.

    Constant acceleration is the unconstrained acceleration, in shape (N,k)
    or broadcast from (k,). Row vectors x and v are the moving coordinates.
    Includes coupled directions (B=I), free, fixed, and multiply pinned graphs.
    The algorithm requires independent constraints at the input configuration.
    """
    def __init__(self, metric, incidence, lengths, *, offsets=None, acceleration=None):
        m = np.array(metric, float)
        if m.ndim == 1:
            m = np.diag(m)
        B = np.array(incidence, float)
        l = np.array(lengths, float)
        if (B.ndim != 2 or min(B.shape) < 1 or m.shape != (B.shape[1],)*2 or
                l.shape != (len(B),) or min(l) <= 0 or
                not all(np.isfinite(a).all() for a in (B, m, l)) or
                not np.allclose(m, m.T, rtol=1.e-13, atol=0)):
            raise ValueError("Check metric, incidence and lengths")
        self.M = (m+m.T)*.5
        self.L = np.linalg.cholesky(self.M)
        self.B, self.lengths = B, l
        self.W = np.linalg.solve(self.M, B.T)
        self.C = B@self.W
        self.offsets = np.array(0. if offsets is None else offsets, float)
        self.g = np.array(0. if acceleration is None else acceleration, float)
        if not np.isfinite(self.offsets).all() or not np.isfinite(self.g).all():
            raise ValueError("Check offsets and acceleration")

    @classmethod
    def graph(cls, masses, edges, lengths, *, fixed=None, acceleration=None):
        """Move vertices 0,...,N-1. Other integer labels need fixed positions."""
        m = np.asarray(masses, float)
        if m.ndim != 1 or not len(m):
            raise ValueError("Use a list of masses")
        pins = {} if fixed is None else dict(fixed)
        n = len(m)
        B = np.zeros((len(edges), n))
        offsets = None
        for v, u in pins.items():
            a = np.asarray(u, float)
            if (type(v) is not int or 0 <= v < n or a.ndim != 1 or len(a) < 2 or
                    (offsets is not None and len(a) != offsets.shape[1])):
                raise ValueError("Check fixed labels and coordinates")
            if offsets is None:
                offsets = np.zeros((len(B), len(a)))
        for i, (v, w) in enumerate(edges):
            for h, sign in [(v, -1), (w, 1)]:
                if type(h) is not int:
                    raise ValueError("Use integer labels")
                if h in pins:
                    offsets[i] += sign*np.asarray(pins[h])
                elif 0 <= h < n:
                    B[i, h] += sign
                else:
                    raise ValueError("Missing vertex")
            if not np.any(B[i]):
                raise ValueError("A bar needs distinct ends and at least one moving joint")
        return cls(m, B, lengths, offsets=offsets, acceleration=acceleration)

    def _check(self, x, *rest):
        a = np.asarray(x, float)
        r = tuple(np.asarray(y, float) for y in rest)
        if (a.ndim != 2 or len(a) != len(self.M) or a.shape[1] < 2 or
                self.offsets.shape not in [(), (len(self.B), a.shape[1])] or
                self.g.shape not in [(), (a.shape[1],), a.shape] or
                any(y.shape != a.shape or not np.isfinite(y).all() for y in (a,)+r)):
            raise ValueError("Check finite joint arrays and coordinate dimension")
        return (a,)+r

    def _correct(self, r, a, v, target=0.):
        G = self.C*(r@a.T)
        rhs = _dot(r, self.B@v)-target
        mu = np.linalg.solve(G, rhs)
        return v-self.W@(mu[:, None]*a), mu

    def project(self, x, v):
        """Mass-orthogonal velocity projection."""
        x, v = self._check(x, v)
        r = self.B@x+self.offsets
        return self._correct(r, r, v)[0]

    def residual(self, x, v):
        x, v = self._check(x, v)
        r = self.B@x+self.offsets
        return (_dot(r, r)/self.lengths**2-1, _dot(r, self.B@v)/self.lengths**2)

    def energy(self, x, v):
        x, v = self._check(x, v)
        return float(.5*np.sum((self.M@v)*v)-np.sum((self.M@x)*self.g))

    def momentum(self, x, v):
        """Angular momentum matrix and total linear momentum in joint coordinates."""
        x, v = self._check(x, v)
        p = self.M@v
        J = x.T@p
        return J-J.T, p.sum(0)

    def velocity(self, x, energy, rng=None, *, centred=False):
        """Draw uniformly on the kinetic sphere at a given feasible position."""
        x, = self._check(x)
        if centred and (np.any(self.offsets) or np.any(self.B.sum(1))):
            raise ValueError("Centred velocities require translation symmetry")
        if np.max(np.abs(self.residual(x, x*0)[0])) > 1e-9:
            raise ValueError("Position violates lengths")
        e = float(energy)-self.energy(x, x*0)
        if not np.isfinite(e) or e <= 0:
            raise ValueError("Energy must exceed potential")
        z = np.random.default_rng(rng).standard_normal(x.shape)
        v = self.project(x, np.linalg.solve(self.L.T, z))
        if centred:
            v -= (self.M@v).sum(0)/self.M.sum()
        q = np.sum((self.M@v)*v)
        if (x.size <= len(self.B)+int(centred)*x.shape[1] or q <= 0):
            raise ValueError("Empty kinetic sphere")
        return v*np.sqrt(2*e/q)

    def step(self, x, v, h, *, tangent=None, tol=2e-13, iterations=24):
        """One RATTLE step, optionally with one direction or a block of directions.

        tangent=(dx,dv) has arrays of shape (N,k) or (batch,N,k). Returns
        (y,w) or (y,w,(dy,dw)). Inputs must satisfy the constraints and
        variations their linearizations. Differentiate the converged equations.
        """
        x, v = self._check(x, v)
        h = float(h)
        if (not np.isfinite([h, tol]).all() or not h or not 0 < tol < .01
                or type(iterations) is not int or iterations < 1):
            raise ValueError("Check step size, tolerance or iteration count")
        r = self.B@x+self.offsets
        a = v+h*.5*self.g
        mu = np.zeros(len(r))
        for _ in range(iterations):
            s = r+h*(self.B@a)
            err = _dot(s, s)-self.lengths**2
            if np.max(np.abs(err)/self.lengths**2) <= tol:
                break
            inc = np.linalg.solve(self.C*(s@r.T), err/(2*h))
            mu += inc
            a -= self.W@(inc[:, None]*r)
        else:
            raise ArithmeticError("Position solve failed. Reduce step size.")
        if np.any(_dot(s, r) <= 0):
            raise ArithmeticError("Exceeded local chart")
        y = x+h*a
        w, nu = self._correct(s, s, a+h*.5*self.g)
        if not np.isfinite(y).all() or not np.isfinite(w).all():
            raise ArithmeticError("Nonfinite output")
        if tangent is None:
            return y, w
        dx, dv = [np.asarray(z, float) for z in tangent]
        if (dx.shape != dv.shape or dx.ndim not in (2, 3) or dx.shape[-2:] != x.shape or
                not np.isfinite(dx).all() or not np.isfinite(dv).all()):
            raise ValueError("Check tangent arrays")

        def correct(base, normal, along, rhs):
            G = self.C*(normal@along.T)
            mult = np.linalg.solve(G, rhs.T).T
            return base-self.W@(mult[..., None]*along)
        dr = self.B@dx
        da = dv-self.W@(mu[:, None]*dr)
        da = correct(da, s, r, _dot(s, self.B@da+dr/h))
        dy = dx+h*da
        ds = self.B@dy
        dw = da-self.W@(nu[:, None]*ds)
        dw = correct(dw, s, s, _dot(s, self.B@dw)+_dot(ds, self.B@w))
        return y, w, (dy, dw)

    def continue_path(self, x, v, times, *, tangent=None, rtol=2e-11, atol=1e-13):
        """Continue the ODE along a polygonal path in complex time (SciPy).

        All products are complex bilinear, including those in the reaction
        solve. Return the endpoint, diagnostics and optional transported
        directions. The initial data must be consistent and regular.
        """
        from scipy.integrate import solve_ivp
        grid = np.asarray(times, complex)
        x, v = np.asarray(x, complex), np.asarray(v, complex)
        if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or x.ndim != 2
                or v.shape != x.shape or len(x) != len(self.M) or x.shape[1] < 2 or
                self.offsets.shape not in [(), (len(self.B), x.shape[1])] or
                self.g.shape not in [(), (x.shape[1],), x.shape] or
                not 0 < rtol < 1 or not 0 < atol < 1):
            raise ValueError("Check complex path and state dimensions")
        batch = []
        if tangent is not None:
            dx, dv = (np.asarray(a, complex) for a in tangent)
            if (dx.shape != dv.shape or dx.ndim not in (2, 3)
                    or dx.shape[-2:] != x.shape):
                raise ValueError("Check tangent arrays")
            batch = [*dx.reshape(-1, *x.shape), *dv.reshape(-1, *x.shape)]
        initial = np.array([x, v]+batch)
        if not np.isfinite(initial).all():
            raise ValueError("Nonfinite data")
        num = len(batch)//2
        offset = self.offsets
        B, C, W = self.B, self.C, self.W
        bg = B@np.broadcast_to(self.g, x.shape)

        def field(y):
            a = y.reshape(initial.shape)
            r, u = B@a[0]+offset, B@a[1]
            H = C*(r@r.T)
            z = np.linalg.solve(H, _dot(u, u)+_dot(r, bg))
            out = np.empty_like(a)
            out[0] = a[1]
            out[1] = self.g-W@(z[:, None]*r)
            if num:
                A, V = a[2:2+num], a[2+num:]
                R, U = B@A, B@V
                h = R@r.T
                rhs = 2*_dot(u, U)+_dot(R, bg)-(C*(h+h.swapaxes(1, 2)))@z
                dz = np.linalg.solve(H, rhs.T).T
                out[2:2+num] = V
                out[2+num:] = -W@(z[:, None]*R+dz[..., None]*r)
            return out.ravel()

        def diagnostics(y):
            a, b = y.reshape(initial.shape)[:2]
            r = B@a+offset
            residual = max(np.max(abs(_dot(r, r)/self.lengths**2-1)),
                           np.max(abs(_dot(r, B@b)/self.lengths**2)))
            energy = .5*np.sum((self.M@b)*b)-np.sum((self.M@a)*self.g)
            return residual, energy
        y = initial.ravel()
        error, E = diagnostics(y)
        neval, drift = 0, 0.
        states = [initial[:2]]
        for dt in np.diff(grid):
            if dt != 0:
                sol = solve_ivp(lambda t, z: dt*field(z), (0., 1.), y, method="DOP853",
                                atol=atol, rtol=rtol)
                if not sol.success:
                    raise ArithmeticError(sol.message)
                y = sol.y[:, -1]
                neval += sol.nfev
            res, value = diagnostics(y)
            error = max(error, res)
            drift = max(drift, abs(value-E))
            states.append(y.reshape(initial.shape)[:2].copy())
        a = y.reshape(initial.shape)
        out = dict(x=a[0], v=a[1], vertices=np.asarray(states), evaluations=neval,
                   vertex_residual=float(error), energy_error=float(drift))
        if tangent is not None:
            out["tangent"] = (a[2:2+num].reshape(dx.shape), a[2+num:].reshape(dv.shape))
        return out

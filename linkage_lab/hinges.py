"""Rotations on a tree of shared faces, with the frame symmetries retained."""
import numpy as np
from .constraints import Constraints


def _skew(x):
    return (x-x.T)*.5


def _exp(x):
    """Exponential of a real skew matrix by Hermitian diagonalization."""
    if len(x) == 2:
        c, s = np.cos(x[1, 0]), np.sin(x[1, 0])
        return np.array([[c, -s], [s, c]])
    w, u = np.linalg.eigh(1j*x)
    return ((u*np.exp(-1j*w))@u.conj().T).real


def _check_time(t):
    t = float(t)
    if not np.isfinite(t):
        raise ValueError("Time must be finite")
    return t


class HingeTree:
    """Root first, parent indices smaller than their children. Use -1 at root.

    inertia[v] lists the positive radial second moments d_i. If all children
    of v have frame size q, the last q coefficients must coincide. Each
    vertex contributes n-q new unit columns, n=len(inertia[v]).
    """
    def __init__(self, parents, inertia):
        self.parents = tuple(parents)
        d = self.inertia = tuple(np.array(a, float) for a in inertia)
        n = len(d)
        if not n or len(parents) != n or parents[0] != -1:
            raise ValueError("Use one root -1 and one inertia vector per vertex")
        self.sizes = tuple(x.size for x in d)
        children = self.children = [[] for _ in d]
        for i, (p, a) in enumerate(zip(parents, d)):
            if (type(p) is not int or (i and not 0 <= p < i) or a.ndim != 1 or len(a) < 2
                    or not np.isfinite(a).all() or min(a) <= 0):
                raise ValueError("Invalid parent or inertia vector")
            if i:
                children[p].append(i)
        self.counts, self.terms, self.rates = [], [], []
        self.dimension = 0
        for i, a in enumerate(d):
            k = len(a)
            q = len(d[children[i][0]]) if children[i] else 0
            r = k-q
            if (r < 1 or any(len(d[j]) != q for j in children[i]) or
                    (q and np.any(a[r:] != a[-1]))):
                raise ValueError("Children must share a smaller residual frame with scalar inertia")
            self.counts.append(r)
            self.dimension += (k*(k-1)-q*(q-1))//2
            terms = []
            for j in range(r):
                for l in range(j+1, r):
                    terms.append(([j, l], 1/(a[j]+a[l])))
                if q:
                    terms.append(([j, *range(r, k)], 1/(a[j]+a[-1])))
            self.terms.append(terms)
            self.rates.append(terms[0][1] if all(t == terms[0][1] for _, t in terms) else None)
        self.explicit = all(x is not None for x in self.rates)

    def state(self, frames, spins, *, tolerance=1.e-10):
        """Specify local frames in SO(n) and horizontal body velocities."""
        if len(frames) != len(self.parents) or len(spins) != len(frames) or not 0 < tolerance < .01:
            raise ValueError("Check number of frames and tolerance")
        g, R = [], []
        for i, (f, w, d, r) in enumerate(zip(frames, spins, self.inertia, self.counts)):
            f, w = np.array(f, float), np.array(w, float)
            n = len(d)
            if (f.shape != (n, n) or w.shape != f.shape or
                    not np.isfinite(f).all() or not np.isfinite(w).all() or
                    np.linalg.norm(f.T@f-np.eye(n)) > tolerance or np.linalg.det(f) <= 0 or
                    np.linalg.norm(w+w.T) > tolerance or np.linalg.norm(w[r:, r:]) > tolerance):
                raise ValueError(f"Invalid frame or horizontal spin at vertex {i}")
            g.append(f)
            R.append(_skew(w)*(d+d[:, None]))
            R[-1][r:, r:] = 0.
        for i in reversed(range(len(g))):
            r = self.counts[i]
            for j in self.children[i]:
                R[i][r:, r:] += g[j]@R[j]@g[j].T
            R[i] = _skew(R[i])
        return HingeState(self, g, R)

    def cartesian(self):
        """Independent bar constraints for the positive point-mass realization.

        Joints are unit columns in vertex order. A physical realization by
        this construction needs isotropic child second moments with the
        indicated sums. The quotient solver also accepts other metrics.
        """
        masses, edges, lengths, paths = [], [], [], []
        for i, (d, r) in enumerate(zip(self.inertia, self.counts)):
            if i and np.any(d != d[0]):
                raise ValueError("A nonroot subtree must be isotropic")
            if self.children[i] and not np.isclose(
                    sum(self.inertia[j][0] for j in self.children[i]), d[-1], atol=0, rtol=1.e-13):
                raise ValueError("Residual coefficient differs from child total")
            path = list(paths[self.parents[i]]) if i else []
            for value in d[:r]:
                j = len(masses)
                masses.append(value)
                edges.append((-1, j))
                lengths.append(1.)
                for h in path:
                    edges.append((h, j))
                    lengths.append(np.sqrt(2.))
                path.append(j)
            paths.append(path)
        return Constraints.graph(masses, edges, lengths, fixed={-1: np.zeros(self.sizes[0])})


class HingeState:
    """A lifted phase point. All evolution methods return new states."""
    def __init__(self, tree, frames, momenta):
        self.tree = tree
        self.frames = tuple(frames)
        self.momenta = tuple(momenta)

    def _omega(self, i):
        d = self.tree.inertia[i]
        r = self.tree.counts[i]
        o = self.momenta[i]/(d+d[:, None])
        o[r:, r:] = 0.
        return o

    def energy(self):
        """Kinetic energy only."""
        return sum(float(np.sum(p*self._omega(i)))/4 for i, p in enumerate(self.momenta))

    def residual(self):
        """Maximum frame, skew and matching residual in Frobenius norm."""
        e = 0.
        for i, (g, p, r) in enumerate(zip(self.frames, self.momenta, self.tree.counts)):
            S = p[r:, r:].copy()
            for j in self.tree.children[i]:
                S -= self.frames[j]@self.momenta[j]@self.frames[j].T
            e = max(e, np.linalg.norm(S), np.linalg.norm(g.T@g-np.eye(len(g))),
                    np.linalg.norm(p+p.T))
        return float(e)

    def _blocks(self):
        F, V = [], []
        for i, (j, g) in enumerate(zip(self.tree.parents, self.frames)):
            if i:
                a = self.tree.counts[j]
                f, v = F[j][:, a:]@g, V[j][:, a:]@g
            else:
                f, v = g, np.zeros_like(g)
            F.append(f)
            V.append(v+f@self._omega(i))
        return F, V

    def joints(self):
        """Rows of unit directions and their velocities in ambient coordinates."""
        return tuple(np.vstack([x[:, :r].T for x, r in zip(group, self.tree.counts)])
                     for group in self._blocks())

    def at(self, time):
        """Free solution at a signed time, for equal charged pair coefficients."""
        t = _check_time(time)
        if not self.tree.explicit:
            raise ValueError("Unequal pair sums require step()")
        frames, momenta = [], []
        for g, p, r, rate in zip(self.frames, self.momenta, self.tree.counts, self.tree.rates):
            b = np.eye(len(g))
            if r < len(g):
                b[r:, r:] = _exp(-t*rate*p[r:, r:])
            frames.append(g@_exp(t*rate*p)@b)
            momenta.append(_skew(b.T@p@b))
        return HingeState(self.tree, frames, momenta)

    def _drift(self, h):
        if self.tree.explicit:
            return self.at(h)
        frames, momenta = [], []
        for i, terms in enumerate(self.tree.terms):
            g, p, r = self.frames[i], self.momenta[i], self.tree.counts[i]
            for indices, rate in terms+terms[::-1]:
                ix = np.ix_(indices, indices)
                rot = np.eye(len(p))
                rot[ix] = _exp(.5*h*rate*p[ix])
                if indices[-1] >= r:
                    rot[:, r:] = rot[:, r:]@_exp(-.5*h*rate*p[r:, r:])
                g, p = g@rot, _skew(rot.T@p@rot)
            frames.append(g)
            momenta.append(p)
        return HingeState(self.tree, frames, momenta)

    def kick(self, h, forces):
        """Apply joint forces for time h with the configuration fixed.

        forces(x) returns negative potential gradients, one ambient vector
        per direction in joints(). For a potential this is a symplectic map.
        """
        h = _check_time(h)
        blocks, _ = self._blocks()
        x = np.vstack([g[:, :r].T for g, r in zip(blocks, self.tree.counts)])
        f = np.asarray(forces(x), float)
        if f.shape != x.shape or not np.isfinite(f).all():
            raise ValueError("Expected one finite force per joint")
        grad = [np.zeros_like(g) for g in blocks]
        n = 0
        for a, r in zip(grad, self.tree.counts):
            a[:, :r] = f[n:n+r].T
            n += r
        R = list(self.momenta)
        for i in reversed(range(len(blocks))):
            u = blocks[i].T@grad[i]
            R[i] = R[i]+h*(u-u.T)
            if i:
                j = self.tree.parents[i]
                grad[j][:, self.tree.counts[j]:] += grad[i]@self.frames[i].T
        return HingeState(self.tree, self.frames, R)

    def step(self, h, forces=None):
        """Reversible second-order splitting with optional potential kicks."""
        h = _check_time(h)
        if forces is None:
            return self._drift(h)
        return self.kick(h/2, forces)._drift(h).kick(h/2, forces)

"""Mass-metric RATTLE for a connected simple graph pinned at vertex zero."""
import numpy as np


class Pinned:
    """Lengths ordered as edges. Positive masses refer to vertices 1,...,N."""
    def __init__(self, masses, edges, lengths, gravity=0.0):
        self.m = np.array(masses, dtype=float)
        self.l = np.array(lengths, dtype=float)
        self.g = float(gravity)
        self.n = len(self.m)
        if (self.n == 0 or self.m.ndim != 1 or self.l.shape != (len(edges),)
                or not len(edges) or np.min(self.m) <= 0 or np.min(self.l) <= 0
                or not np.isfinite(np.r_[self.m, self.l, self.g]).all()):
            raise ValueError("Finite positive lengths and masses required")
        self.B = np.zeros((self.n, len(edges)))
        seen = set()
        for j, (a, b) in enumerate(edges):
            key = tuple(sorted((a, b)))
            if (type(a) is not int or type(b) is not int or a == b or key in seen
                    or min(a, b) < 0 or max(a, b) > self.n):
                raise ValueError("Edges must be simple on vertices 0,...,N")
            seen.add(key)
            if a:
                self.B[a-1, j] = -1
            if b:
                self.B[b-1, j] = 1
        self.W = self.B.T / self.m
        self.J = self.W @ self.B
        if np.linalg.matrix_rank(self.B) != self.n:
            raise ValueError("Each vertex must be connected to the pin")
        eye = np.eye(2*self.n+1)
        self.e, self.x, self.v = np.split(eye, [1, self.n+1], axis=1)
        self.r = self.x @ self.B
        self.gravity = self.g * self.e @ np.ones((1, self.n))

    def residual(self, G):
        """Errors in squared lengths and their half-derivatives."""
        R = self.r.T @ G
        return np.diag(R @ self.r) - self.l**2, np.diag(R @ self.v @ self.B)

    def validate(self, G, tol=1e-9):
        G = np.asarray(G, dtype=float)
        d = 2*self.n+1
        if G.shape != (d, d) or not np.isfinite(G).all():
            raise ValueError("Invalid Gram matrix")
        if abs(G[0, 0]-1) > tol or np.max(abs(G-G.T)) > tol or np.linalg.eigvalsh(G)[0] < -tol:
            raise ValueError("Expected PSD symmetric Gram matrix with unit vertical")
        if any(np.max(abs(a)/self.l**2) > tol for a in self.residual(G)):
            raise ValueError("Inconsistent lengths or velocity constraints")
        np.linalg.cholesky((self.r.T @ G @ self.r) * self.J)
        return G

    def energy(self, G):
        return float((np.diag(self.v.T @ G @ self.v)/2 + self.g*(G[0] @ self.x)) @ self.m)

    def tensions(self, G):
        """Return force divided by length for each edge."""
        R = self.r.T @ G
        V = self.v @ self.B
        rhs = np.diag(V.T @ G @ V - R @ self.gravity @ self.B)
        return np.linalg.solve((R @ self.r) * self.J, rhs)

    def derivative(self, G):
        a = -self.gravity - (self.r * self.tensions(G)) @ self.W
        N = np.hstack((self.e*0, self.v, a))
        V = G @ N
        return V + V.T

    def step(self, G, h, *, transport=False, tol=3e-14, iterations=20):
        """One signed RATTLE step. Call validate once for an external state."""
        if h == 0 or not np.isfinite(h) or tol <= 0:
            raise ValueError("Invalid step size or tolerance")
        x = self.x + h*self.v - (0.5*h*h)*self.gravity
        for _ in range(iterations):
            r = x @ self.B
            rt = r.T @ G
            err = np.diag(rt @ r) - self.l**2
            if np.max(abs(err)/self.l**2) <= tol:
                break
            correction = np.linalg.solve((rt @ self.r)*self.J, err/2)
            x = x - (self.r * correction) @ self.W
        else:
            raise ArithmeticError("Position projection failed. Try a smaller step.")
        if np.min(np.diag(rt @ self.r)) <= 0:
            raise ArithmeticError("Step exceeds local projection chart")
        v = (x - self.x)/h - (h/2)*self.gravity
        impulse = np.linalg.solve((rt @ r)*self.J, np.diag(rt @ v @ self.B))
        v = v - (r * impulse) @ self.W
        T = np.hstack((self.e, x, v))
        G1 = T.T @ G @ T
        G1 = (G1+G1.T)/2
        if not np.isfinite(G1).all():
            raise ArithmeticError("Non-finite state")
        return (G1, T) if transport else G1


def chain(masses, lengths, gravity=0.0):
    return Pinned(masses, [(j, j+1) for j in range(len(masses))], lengths, gravity)


def center(model, energy):
    """Gram maximizer for a path. Uses vertex positions, not rod directions."""
    n, L, m, g = model.n, model.l, model.m, model.g
    if not np.array_equal(model.B, np.eye(n) - np.eye(n, k=1)):
        raise ValueError("Expected consecutive chain() edges")
    b = L * m[::-1].cumsum()[::-1]
    if not np.isfinite(energy) or energy <= -abs(g)*sum(b):
        raise ValueError("Energy must exceed the potential minimum")
    high = 2*(energy+abs(g)*sum(b))/n + 1
    low = 0.
    for _ in range(90):
        theta = (high+low)/2
        w = -2*g*b / (theta+np.hypot(theta, 2*g*b))
        if n*theta/2 + g*(b @ w) < energy:
            low = theta
        else:
            high = theta
    C = np.triu(np.ones((n, n))) * L[:, None]
    u = C.T @ w
    G = np.zeros((1+2*n, 1+2*n))
    G[0, 0] = 1
    G[0, 1:n+1] = G[1:n+1, 0] = u
    G[1:n+1, 1:n+1] = C.T @ np.diag(1-w*w) @ C + np.outer(u, u)
    G[n+1:, n+1:] = np.diag(theta/m)
    return model.validate(G)

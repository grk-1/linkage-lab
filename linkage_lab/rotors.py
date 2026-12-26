"""Rational three-dimensional inertia tests for a common moving axis."""
from dataclasses import dataclass
from .ports import _arr, _eye, _pivots, _q


@dataclass(frozen=True)
class RotorDecision:
    verdict: str
    criterion: str
    checks: tuple = ()


def rotor_test(tensors, end_inertia):
    """Tensors about the pin, shared bar along local coordinate 3.

    Bodies are marked and spin independently. The scalar end inertia is
    the end mass times squared bar length. Integrable refers to free motion.
    Nonintegrable rules out rational completeness also under rational
    potentials and closed rational magnetic fields. An inconclusive test
    has no implication for integrability.
    """
    bodies = [_arr(t, (3, 3)) for t in tensors]
    h = _q(end_inertia)
    if h <= 0 or not bodies:
        raise ValueError("Positive end inertia and a nonempty body list required")
    principal, round_count, plates, positive = True, 0, True, True
    for t in bodies:
        positive &= len(_pivots(t, "Inertia")) == 3
        if t[2, 2] <= 0:
            raise ValueError("Each axial moment must be positive")
        second = _eye(3)*(sum(t.diagonal())/2)-t
        _pivots(second, "Second moment")
        plates &= len(_pivots(second[:2, :2], "Transverse second moment")) == 1
        aligned = (t[0, 2] == t[1, 2] == 0)
        principal &= aligned
        round_count += int(aligned and t[0, 0] == t[1, 1] and t[0, 1] == 0)

    if round_count >= len(bodies)-1:
        return RotorDecision("integrable", "cyclic angles")
    if principal:
        return RotorDecision("nonintegrable", "two anisotropic principal rotors")
    if len(bodies) == 2 and plates:
        return RotorDecision("nonintegrable", "two planar plates")
    if len(bodies) != 2 or not positive:
        return RotorDecision("inconclusive", "outside the two-body tensor test")

    import sympy as sp
    z, x = sp.symbols("z x")
    c, s = (z+1/z)/2, (z-1/z)/(2*sp.I)
    R = sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    A, B = [sp.Matrix(t.tolist()) for t in bodies]
    I = (A+sp.diag(h, h, 0)+R*B*R.T).applyfunc(sp.cancel)
    d = sp.expand(z*z*I.det())
    p = (-z*z*I.adjugate()*R*B[:, 2]).applyfunc(sp.cancel)
    if sp.degree(d, z) != 4 or d.subs(z, 0) == 0:
        return RotorDecision("inconclusive", "degenerate endpoints")
    w = (p.subs(z, 0)/d.subs(z, 0)).applyfunc(sp.expand)
    P = sp.Poly(sp.resultant(d, x*(z*d.diff(z))**2-p.dot(p), z), x)
    tests = (P.degree() == 4, P.gcd(P.diff()).degree() == 0,
             sp.expand(w.dot(w)).as_real_imag()[1] != 0,
             any(sp.expand(v) != 0 for v in w.cross(w.conjugate())))
    return RotorDecision("nonintegrable" if all(tests) else "inconclusive",
                         "quartic resultant", tuple(map(bool, tests)))

"""Field certificates at the reduced two-plate equations and related systems."""
from dataclasses import asdict
import json
import sympy as sp
from linkage_lab import integral_test


def plates(tilted):
    """The transverse second moments are 1,2 with axial mass moment 3.
    Optional off-plane points break both principal transverse directions.
    """
    t, x, y, z, p = variables = sp.symbols("t x y z p")
    c, s = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    R = sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    axis = sp.Matrix([0, 0, 1])
    def moment(a):
        v = sp.Matrix(a)
        return v.dot(v)*sp.eye(3)-v*v.T
    A = moment([1, 0, 1])
    B = 2*moment([1, 0, 2])
    if tilted:
        A += moment([1, 2, -1])
        B += moment([2, -1, 2])
    B = (R*B*R.T).applyfunc(sp.cancel)
    I = A+B+3*moment(axis)
    system = I.row_join(B*axis).col_join((axis.T*B).row_join((axis.T*B*axis)))
    w = sp.Matrix([x, y, z, p])
    H = sp.cancel(w.dot(system.inv(method="DM")*w)/2)
    M = sp.Matrix([x, y, z])
    momentum = M.cross(sp.Matrix([sp.diff(H, v) for v in M]))
    flow = [(1+t*t)*sp.diff(H, p)/2, *momentum, -(1+t*t)*sp.diff(H, t)/2]
    return variables, [sp.cancel(f) for f in flow], [M.dot(M), H]


def run():
    x, y, p, q = v = sp.symbols("x y p q")
    h = 3*(p*p+q*q+x*x+y*y)+6*x*x*y-2*y**3
    tests = {"henon_heiles": (v, [h.diff(p), h.diff(q), -h.diff(x), -h.diff(y)], [h]),
             "triangles": plates(False), "nonprincipal": plates(True)}
    result = {}
    for k, (variables, field, invariants) in tests.items():
        report = integral_test(variables, field, 11 if len(variables) == 4 else 8,
                               [1, 2, 4, 3, 5][:len(variables)], integrals=invariants)
        result[k] = dict(asdict(report), certified=report.certified)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

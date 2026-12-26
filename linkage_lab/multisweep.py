"""Compile highly scaled rational pencils with multiprecision diagonalization."""
import numpy as np
from .ports import PortSweep


def _compile(m, digits):
    import mpmath
    ctx = mpmath.mp.clone()
    ctx.dps = digits

    def number(v):
        return ctx.mpf(int(v.numerator))/int(v.denominator)

    def matrix(E):
        return ctx.matrix([[number(v) for v in row] for row in E])
    R = ctx.cholesky(matrix(m.metric))**(-1)
    A = R*matrix(m.stiffness)*R.T
    poles, V = ctx.eigsy((A+A.T)/2)
    rows = V.T*R*matrix(m.loads)
    for i, x in enumerate(poles):
        w = ctx.fprod(x+number(s) for s in m.shifts)
        if w <= 0:
            raise ArithmeticError("Spectral weight lost at working precision")
        for j in range(rows.cols):
            rows[i, j] *= ctx.sqrt(w)
    return PortSweep(np.diag([float(x) for x in poles]), np.array(rows.tolist(), float),
                     float(m.band[0]))


def compile_sweep(model, *, digits=45, max_digits=360):
    """Numerical sweep from a PortModel. Requires optional mpmath.

    Checks convergence of responses on three shifts after increasing
    precision. Returns a binary64 PortSweep, not a proof of accuracy.
    Does not alter the rational model or its exact evaluator.
    """
    if (type(digits) is not int or type(max_digits) is not int
            or digits < 25 or max_digits < 2*digits):
        raise ValueError("Use at least 25 digits and room to double precision")
    if not model.order:
        return model.compile()
    a, b = map(float, model.band)
    shifts = (b-a)*np.array([.001, .5, 3.])-a
    if min(shifts) <= -a:
        raise ArithmeticError("Band too narrow for floating evaluation")
    previous = None
    while digits <= max_digits:
        try:
            current = _compile(model, digits)
            values = current(shifts)
        except (ValueError, ArithmeticError):
            previous = None
        else:
            if previous is not None and np.isfinite(values).all():
                scale = np.max(np.abs(values), axis=(1, 2))
                if np.all(np.max(abs(values-previous), axis=(1, 2)) <= 3e-12*scale):
                    return current
            previous = values
        digits *= 2
    raise ArithmeticError("Increase max_digits or use rational evaluation")

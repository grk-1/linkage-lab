# Identifying an operator and predicting its response

For stiffness $K$, positive mass $D$ and load columns $C$, a measurement at shift $s$ gives $C^Tz$ after solving $(K+sD)z=Cv$. In mass coordinates write $A=D^{-1/2}KD^{-1/2}$ and $B=D^{-1/2}C$. Then $R(s)=B^T(A+sI)^{-1}B$ and the normalization is $M=C^TD^{-1}C$. You can use an external solver. None of the response algorithms needs the internal matrices. Only the observable order matters.

| Have | Want | Interface |
|---|---|---|
| Individual responses with known $M$ | Next direction at a fresh shift and a stopping certificate | `AdaptiveReadings` |
| Individual responses with the directional slope | Sharp bounds and minimum probe count | [ProbeBounds](ports.md) |
| Full responses or moments mixed with directional slopes | All possible answers at one new shift and physical witnesses | `MixedBounds` |
| A full-matrix reading budget | Optimal shifts and a linear predictor | `optimal_shifts` and `RelativePredictor` |
| Strict full data on a finite interval | Fast numerical conditional prediction | `SchurSweep` |
| Noisy spectral observables | A guaranteed linear estimate and a lower witness | [SpectralRecovery](recovery.md) |
| Partially specified individual readings | Joint feasibility and affine bounds | [PortRegion](ports.md) |

## Choose individual inputs online

Use rational normalization, a finite band $0\le a<b$ containing the spectrum and distinct positive rational roots $t$. The physical shifts are $t^2-a$. Use integers, quoted fractions or `Fraction`. Floating values are rejected by the rational routines. If the spectrum crosses zero, translate the operator and shifts in opposite directions first. The mathematical rule needs only a lower edge and allows arbitrary real shifts above $-a$. This implementation uses the upper edge to validate the final rational model.

```python
import numpy as np
from fractions import Fraction as Q
from linkage_lab import AdaptiveReadings

# Replace read with a device or sparse solver having the same interface.
B = np.array([[1,0],[0,1],[2,1],[1,-1],[2,3]], dtype=object)
def read(s, v):
    return B.T @ ((B @ v)/(np.arange(5, dtype=object)+Q(s)))

records = []
state = AdaptiveReadings(B.T @ B, (0, 5))
for root in range(1, 25):
    request = state.next(root)
    if request is None:
        break
    output = read(request.shift, request.direction)
    records.append(request.record(output))
    state = state.extend(request, output)
assert state.identified and len(records) == 9
assert np.all(state.fit.soft(61) @ [1,3] == read(61, [1,3]))
saved = AdaptiveReadings(B.T @ B, (0,5), records[:4])
assert saved.rank == 4
```

Every record is `(root, direction, output)`. A new state replays the list, so save the returned records if restarting. For nonzero input rank $p$ and finite observable order $n$, the deterministic worst-case cost is $2n-p+1$ readings. Starting at a consistent record of computed rank $k$ saves at least $k$ new readings. Infinite order or inaccurate data can prevent stopping. Set a physical measurement budget. The rank is that of the columns $(x_i,t_iQx_i)$, with $x_i$ the mass-coordinate solutions and $Q$ the projection off the inputs.

The rule computes a skew matrix from the off-diagonal Gram entries. `request.reason` reports the chosen step. `outside` avoids all possible old dependencies, `exclude` rules out a dependence by a missing diagonal equation, and `full support` makes a dependence reveal every missing slope on the selected basis. A false `identified` leaves open other criteria. Partial input validation assumes consistency. Use [the earlier design and feasibility tools](ports.md) to analyse a specified record. For larger rational instances install `.[fast]`. The rule optimizes solve count. The work and bit lengths of exact matrix factorizations can dominate cheap solves.

## Mix readings, slopes and moments

A full reading is `(s,R)`. A probe is `(s,v,y,h)` with $y=R(s)v$ and $h=-v^TR'(s)v=z^TDz$. Pass consecutive moments $B^TA^jB$ starting at $j=1$. Use distinct physical shifts across both lists.

```python
import numpy as np
from fractions import Fraction as Q
from linkage_lab import MixedBounds

B = np.array([[1,0],[0,1],[1,1],[1,-1],[1,2],[3,1],[0,2]], dtype=object)
x = np.arange(7, dtype=object)
def states(s):
    return B / (x+Q(s))[:,None]

u = states(2)[:,0]
fit = MixedBounds(B.T@B, (0,7), full=[(3, B.T@states(3))],
                  moments=[B.T@(x[:,None]*B), B.T@((x*x)[:,None]*B)],
                  probes=[(2,[1,0],B.T@u,u@u)])
lo, hi = fit.bounds(5)
target = (lo + 2*hi)/3
witness = fit.witness(5, target)
assert np.all(witness(5) == target)
assert np.all(witness(3) == B.T@states(3))
model = fit.minimax_model()
assert np.all(model(2)[:,0] == B.T@u)
print(fit.order, witness.order, model.order, fit.relative_radius(5))
```

The pair `first` and `second` gives whole extremal systems. They may exchange order at a full reading. `bounds` sorts by positive semidefinite order. At one fresh shift every intermediate matrix is possible. The smallest compatible order is `fit.order`. If the number of full readings plus the highest known moment degree is even, this order suffices for every target. For odd parity add the rank of the target minus `fit.first(s)`. This rank counts the required extra states. `witness` attains the minimum. Multiple requested predictions must be checked together by adding them as full readings.

The normalized relative error is the least $\eta$ with $(1-\eta)R\preceq\widehat R\preceq(1+\eta)R$. The harmonic mean of the endpoints on the active input space minimizes its worst value over compatible systems. `minimax_model` constructs one such system simultaneously at every shift by imposing equality of the two outputs on a direct sum. Its realization can have redundant states. `relative_radius` evaluates the error numerically. For large frequency grids use `compile_sweep(model)` from `.[precision]`. It checks two precisions on three shifts before returning a floating evaluator. Evaluate the rational model directly for proofs.

## Choose full measurements before seeing the data

```python
import numpy as np
from linkage_lab import optimal_shifts, RelativePredictor, SchurSweep, extremal_pair

band = (0, 1)
design = optimal_shifts(band, (.001, 2), 6)
s = np.array(design.shifts)
t = np.geomspace(.001, 2, 300)
y = (1/np.sqrt(s*(1+s)))[:,None,None]*np.eye(2)
linear = RelativePredictor(band, np.eye(2), s, y)
conditional = SchurSweep(band, np.eye(2), s, y)
low, high = conditional.bounds(t)
assert np.max(linear.radius(t)) <= design.upper+1e-12
assert conditional(t).shape == linear(t).shape == (300,2,2)
left, right = extremal_pair(band, s)
assert abs(sum(left[1])-1) < 1e-10
```

The equal-peak design minimizes the largest relative error over the entire window, against arbitrary order and arbitrary deterministic prediction rules. `lower` and `upper` use the smallest and largest peak. Both are numerical. For simple readings `weights(t)` gives linear coefficients on `[M, *values]`. Large row sums warn of error amplification. The spectral-domain guarantee assumes accurate inputs. `SchurSweep` uses the observed data too and requires positive definite normalization and strictly contractive successive Schur parameters. Check `defects` and repeat with rational data when margins are small. Its fit costs $O(m^2p^3)$ and its sweep $O(mp^3)$ per shift. Neither floating path certifies rounded measurements.

For finite bands specify `moment_degree=-1` to design without normalization. Pass `None` as the normalization to `RelativePredictor`. The first coefficient then vanishes. `optimal_shifts`, `relative_radius` and the finite-band adversary `extremal_pair` also accept a highest known moment degree. A repeated node in the radius or adversary denotes successive derivative information. The linear evaluator handles simple full readings with either known or unknown mass.

For a spectral half-line a finite upper cutoff and a normalization are unnecessary. This includes Stieltjes transforms with infinite total mass, such as fractional powers, and an added constant positive matrix. A fixed finite number of initial moments does not improve the worst-case design over this unrestricted spectral range. Conditioning on specific data is a different question.

```python
import numpy as np
from linkage_lab import optimal_shifts, RelativePredictor
design = optimal_shifts((0,np.inf), (1e-6,1e6), 15)
f = lambda x: np.array([[.03+x**(-.4)]])
predict = RelativePredictor((0,np.inf),None,design.shifts,[f(s) for s in design.shifts])
print(design.upper, predict([1.,100.])[:,0,0])
```

See [matched comparisons](../benchmarks/PREDICTION.md) for empirical spectra, independent fits and error metrics.

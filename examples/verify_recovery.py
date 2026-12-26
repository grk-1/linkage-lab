"""Offline certificate verifier. Use a known experiment specification.

The bundled JSON fixes the problem including the error model. For a separate
candidate file only its certificate entries are used. NumPy is the only
external dependency. This verifies both bounds without calling a solver.
"""
from fractions import Fraction
import json
from pathlib import Path
import sys

from linkage_lab import RecoveryCertificate, SpectralRecovery


def verify(reference, saved):
    bounds = {}
    for name in ["mass", "noisy", "gap"]:
        p = reference[name]
        problem = SpectralRecovery.resolvent(
            p["intervals"], p["shifts"], p["target"], mass=p["known_mass"],
            relative=p["relative"])
        c = saved[name]["certificate"]
        proof = RecoveryCertificate(tuple(c["weights"]), c["lower"], c["upper"],
                                    tuple(tuple(t) for t in c["atoms"]))
        if not problem.verify(proof):
            raise ValueError(f"Inconsistent certificate for {name}")
        lo, hi = Fraction(proof.lower), Fraction(proof.upper)
        if hi-lo > Fraction(1, 10**6):
            raise ValueError(f"Requested tolerance not met for {name}")
        bounds[name] = [str(lo), str(hi)]
    return bounds


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"recovery.json"
    known = json.loads(path.read_text())
    other = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else known
    print(json.dumps(verify(known, other), indent=2))

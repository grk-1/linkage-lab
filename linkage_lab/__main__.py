"""Read one JSON object from a file or stdin. See README for command schemas."""
import argparse
import json
import sys
import numpy as np
from . import (common_bar, port_bounds, certify, verify_certificate, tree_profile, compliance, sweep, recover_sweep, channels, recover_shift,
               infer_reduced, volume_bounds, leaf_moments, moment_plan, recover_diagonal,
               enclose_shift, distance_tree, mate, planar, verify_planar, box, fourbars, tree_spectrum, Pinned, reconstruct,
               terminals, operators, equilibrium, liouville, deficit, moments,
               compare, design, synthesize, surfaces, verify_surfaces, dimension, unit_design, unit_choices)


def flow(masses, lengths, edges, h, steps, gravity=0., G=None, energy=None, every=1):
    model = Pinned(masses, edges, lengths, gravity)
    if ((G is None) == (energy is None) or type(steps) is not int or steps < 0 or
            type(every) is not int or every < 1 or not np.isfinite(h) or h == 0):
        raise ValueError("Provide either G or energy, nonzero h, nonnegative steps and positive every")
    state = equilibrium(model, energy) if G is None else model.validate(G)
    full_rank = np.linalg.matrix_rank(state) == len(state)
    for i in range(steps+1):
        if i % every == 0 or i == steps:
            sign, ld = np.linalg.slogdet(state)
            res = [float(np.max(abs(x)/model.l**2)) for x in model.residual(state)]
            print(json.dumps(dict(t=h*i, energy=model.energy(state), relative_residuals=res,
                                  logdet=float(ld) if full_rank and sign > 0 else None,
                                  tension_over_length=model.tensions(state).tolist(),
                                  G=state.tolist()), allow_nan=False))
        if i < steps:
            state = model.step(state, h)


def sample(masses, edges, lengths, energy, dimension, seed, count=1, states=False):
    if type(count) is not int or count < 1:
        raise ValueError("Use a positive integer sample count")
    rng = np.random.default_rng(seed)
    model = Pinned(masses, edges, lengths)
    ref = equilibrium(model, energy)
    for _ in range(count):
        G, j = liouville(model, energy, dimension, rng)
        row = dict(deficit=deficit(G, ref), attempts=j)
        if states:
            row["G"] = G.tolist()
        print(json.dumps(row, allow_nan=False))


def main():
    handlers = dict(common_bar=common_bar, port_bounds=port_bounds, tree_profile=tree_profile, compliance=compliance, certify=certify, verify_certificate=verify_certificate,
                    moment_plan=moment_plan, leaf_moments=leaf_moments,
                    recover_diagonal=recover_diagonal, distance_tree=distance_tree,
                    sweep=sweep, recover_sweep=recover_sweep, volume_bounds=volume_bounds,
                    channels=channels, recover_shift=recover_shift, enclose_shift=enclose_shift,
                    infer_reduced=infer_reduced,
                    unit_design=unit_design, unit_choices=unit_choices, dimension=dimension, fourbars=fourbars, operators=operators, terminals=terminals, mate=mate, inverse=reconstruct,
                    planar=planar, verify=verify_planar, tree=tree_spectrum, box=box,
                    flow=flow, sample=sample, moments=moments, compare=compare,
                    design=design, synthesize=synthesize, surfaces=surfaces,
                    verify_surfaces=verify_surfaces)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=handlers)
    parser.add_argument("input", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    args = parser.parse_args()
    try:
        result = handlers[args.command](**json.load(args.input))
        if result is not None or args.command == "mate":
            print(json.dumps(result, indent=2, allow_nan=False))
            if result is False:
                sys.exit(1)
    except (ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

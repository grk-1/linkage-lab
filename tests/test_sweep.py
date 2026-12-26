from copy import deepcopy
from fractions import Fraction as F
import random
import unittest

from linkage_lab import (sweep, recover_sweep, certify, moment_plan, response_matrix)


class Sweep(unittest.TestCase):
    def test_unknown_subdivisions_and_relabelling(self):
        rng = random.Random(47)
        for n in range(1, 30):
            perm = [0]+rng.sample(range(1, n+1), n)
            par = [0]*n
            for v in range(1, n+1):
                par[perm[v]-1] = perm[0 if v == 1 else rng.randint(1, v-1)]
            model = dict(parents=par, masses=[rng.randrange(1, 6) for _ in par],
                         squared_lengths=[rng.randrange(1, 4) for _ in par], theta=3)
            plan = moment_plan(par)
            leaves = plan["leaves"]
            sensors = [perm[1]]+leaves if n > 1 else leaves
            data = sweep(**model, shifts=[F(j, 3) for j in range(2*max(plan["depths"])+1)])
            job = recover_sweep(**data, theta=3)
            self.assertEqual(len(job["parents"]), n)
            keys = ("parents", "masses", "squared_lengths", "theta", "sensors")
            self.assertTrue(certify(dict(model, sensors=sensors), {k: job[k] for k in keys})["equal"])

    def test_shift_count_and_corruption(self):
        p = [0, 1, 2, 3, 4, 5, 6, 6, 4, 4]
        y = sweep(p, range(6))
        self.assertEqual(max(recover_sweep(**y, max_edges=3)["path_sizes"]), 3)
        with self.assertRaises(ValueError):
            recover_sweep(**y)
        y = sweep(p, range(7))
        self.assertEqual(max(recover_sweep(**y)["path_sizes"]), 3)
        for k in ("ratios", "tips", "joins", "root"):
            alt = deepcopy(y)
            if k != "root":
                alt[k][-1][0] = "42"
            else:
                alt[k][-1] = "42"
            with self.assertRaises(ValueError):
                recover_sweep(**alt)

    def test_independent_raw_channels(self):
        import numpy as np
        p = [0, 1, 1, 2, 2, 3, 6, 5, 8, 6]
        m = list(range(1, len(p)+1))
        y = sweep(p, [0, 2, 4], masses=m)
        s = [1]+moment_plan(p)["leaves"]
        for j, t in enumerate([0, 2, 4]):
            a = response_matrix(dict(parents=p, masses=m, sensors=s), t, np.eye(len(s)))
            ratio = a[1:, 0]/a[0, 0]
            d = a[1:, 1:]/np.outer(ratio, ratio)-a[0, 0]
            for key, z in (("ratios", ratio**2), ("tips", d.diagonal()), ("joins", d.diagonal(1))):
                np.testing.assert_allclose(z, [float(F(x)) for x in y[key][j]], atol=1.e-12)

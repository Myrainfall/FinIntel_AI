"""Check your exercise answers against the tested FinIntel implementations.  Usage: python exercises/check.py 01"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def check_01():
    from finintel.re import finance as f
    ex = importlib.import_module("ex01_re_finance")
    rng = np.random.default_rng(0)
    ok = {"noi": 0, "dscr": 0, "irr": 0, "breakeven_occupancy": 0}
    n = 200
    for _ in range(n):
        pgi, vac, opex = rng.uniform(2e5, 5e6), rng.uniform(0, 0.3), rng.uniform(0.2, 0.45)
        opex *= pgi
        loan, rate, yrs = rng.uniform(1e6, 2e7), rng.uniform(0.02, 0.09), int(rng.choice([15, 20, 25, 30]))
        n1 = f.noi(pgi, vac, opex)
        ds = 12 * f.mortgage_payment(loan, rate, yrs)
        cf = [-rng.uniform(80, 120)] + list(rng.uniform(2, 15, 4)) + [rng.uniform(90, 140)]
        ok["noi"] += np.isclose(ex.noi(pgi, vac, opex), n1)
        ok["dscr"] += np.isclose(ex.dscr(n1, loan, rate, yrs), n1 / ds)
        ok["irr"] += np.isclose(ex.irr(cf), f.irr(cf), atol=1e-6)
        ok["breakeven_occupancy"] += np.isclose(ex.breakeven_occupancy(pgi, opex, ds), (opex + ds) / pgi)
    for k, v in ok.items():
        print(f"{k:22s} {v}/{n} {'PASS' if v == n else 'FAIL'}")
    return all(v == n for v in ok.values())


if __name__ == "__main__":
    sys.exit(0 if {"01": check_01}[sys.argv[1]]() else 1)

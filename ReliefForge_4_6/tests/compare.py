"""Numerical and categorical comparison of two exports. Usage: python3 compare.py DIR1 DIR2."""
from pathlib import Path
import csv
import json
import sys
import numpy as np


def read(d, table):
    with (d / table).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def equivalent(one, two, key):
    if one != two:
        raise ValueError(f"{key} mismatch: {one} vs {two}")


def run(a, b):
    equivalent(json.loads((a/"summary.json").read_text()), json.loads((b/"summary.json").read_text()), "summary")
    out = {}
    for table, keys, numbers in [
        ("decisions.csv", "id part method state configuration n_eligible n_front",
         "eps_H_pct eps_W_pct eps_A_pct H_grid H_cont W A_grid A_cont F G S"),
        ("comparisons.csv", "target cohort method n_ids n_specimens n_families",
         "mae_fixed_um geom_rel instability_um abs_depth_um abs_area_um2 width_error_um"),
        ("conditional.csv", "id part configuration attempted valid within", "within_fraction_all"),
    ]:
        left, right = read(a, table), read(b, table)
        equivalent(len(left), len(right), table)
        peak = 0.
        for r, q in zip(left, right):
            for k in keys.split():
                equivalent(r[k], q[k], (table, k, r.get("id")))
            for k in numbers.split():
                if not r.get(k) and not q.get(k):
                    continue
                x, y = float(r[k]), float(q[k])
                if not np.isclose(x, y, atol=1e-6, rtol=1e-6):
                    raise ValueError(f"{table} {k} {x} vs {y}")
                peak = max(peak, abs(x-y))
        out[table] = dict(rows=len(left), max_abs=peak)
    count = 0
    peak = 0.
    files = sorted((a/"draws").glob("*.npz"))
    equivalent([p.name for p in files], sorted(p.name for p in (b/"draws").glob("*.npz")), "draws")
    for p in files:
        with np.load(p, allow_pickle=False) as one, np.load(b/"draws"/p.name, allow_pickle=False) as two:
            equivalent(sorted(one.files), sorted(two.files), p.name)
            for k in one.files:
                x, y = one[k], two[k]
                if not np.allclose(x, y, atol=1e-7, rtol=1e-7, equal_nan=True):
                    raise ValueError(f"{k} differs in {p.name}")
                delta = np.abs(x-y)
                peak = max(peak, float(np.max(delta[np.isfinite(delta)],initial=0)))
                count += 1
    out["draws"] = dict(arrays=count, max_abs=peak)
    print(json.dumps(dict(status="PASS",checks=out),indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

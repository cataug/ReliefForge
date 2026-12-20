"""Recompute exact equality of the masks and numerical deviation of physical sections."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from base import arrayfile, check, item, read, verify

a, b = map(Path, sys.argv[1:3])
verify(a)
verify(b)
rr = read(a / "records.json")
check([r["id"] for r in rr] == [r["id"] for r in read(b / "records.json")], "different records")
n = p = 0
worst = 0
changed = 0
controls = {}
for r in rr:
    if r["domain"] != "ti":
        continue
    ai, bi = item(a, r), item(b, r)
    d1 = arrayfile(ai / "geometry.npz")
    d2 = arrayfile(bi / "geometry.npz")
    changed += np.count_nonzero(d1["mask"] != d2["mask"])
    for k in ("vertical", "horizontal", "valid", "mask", "boundary", "centerline"):
        np.testing.assert_array_equal(d1[k], d2[k], err_msg=f"{r['id']} {k}")
    for k in ("adaptive", "otsu", "frangi", "watershed", "no_grid", "no_longitudinal"):
        controls[k] = controls.get(k, 0) + int(np.count_nonzero(d1[k] != d2[k]))
    n += 1
    urls = lambda m: sorted(q.name for q in (m / "profiles").glob("*.npz"))
    check(urls(ai) == urls(bi), "different exported sections")
    for s in urls(ai):
        x, y = [arrayfile(m / "profiles" / s) for m in [ai, bi]]
        for k in ["x", "z", "reference_z", "rows", "groove_mask"]:
            np.testing.assert_allclose(x[k], y[k], atol=1.0e-5, rtol=1.0e-6)
            worst = max(worst, float(abs(x[k].astype(float) - y[k].astype(float)).max()))
        p += 1
check(n > 0 and p > 0, "Need Ti6Al4V runs")
print(
    "PASS",
    n,
    "Ti masks. Main mask changed pixels",
    changed,
    "Profiles",
    p,
    "max_abs",
    worst,
    "Control changed pixels",
    controls,
)

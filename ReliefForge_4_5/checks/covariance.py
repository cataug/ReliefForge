"""Exploratory covariances from existing joint draws. Does not fit or change the main protocol."""

import os, sys, hashlib, csv, json
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


def main(root, dest):
    if (root / "results").is_dir():
        root = root / "results"
    if root.resolve() in dest.resolve().parents:
        raise ValueError("Keep the extra table outside the frozen results.")
    manifest = {
        s.split("  ", 1)[1]: s.split("  ", 1)[0]
        for s in (root / "FILES.sha256").read_text().splitlines()
    }

    def checked(p):
        if hashlib.sha256((root / p).read_bytes()).hexdigest() != manifest[p]:
            raise ValueError("Changed file " + p)
        return root / p

    names = json.loads(checked("draw_layout.json").read_text())["columns"]
    with checked("intervals.csv").open(encoding="utf-8", newline="") as f:
        guide = {(r["id"], r["part"]): r for r in csv.DictReader(f) if r["method"] == "moo"}
    ix = [
        names.index(k)
        for k in ["left_um", "right_um", "ref_intercept_um", "ref_slope"]
        + ["c%d_um" % i for i in range(1, 6)]
    ]
    rows = []
    for p in sorted(f for f in manifest if f.startswith("draws/") and f.endswith(".npz")):
        with np.load(checked(p), allow_pickle=False) as archive:
            for k in archive.files:
                sid, part, t = k.split("__")
                if t != "moo":
                    continue
                q = guide.pop((sid, part))
                x = archive[k]
                mat = x[np.isfinite(x).all(axis=1)][:, ix]
                n = len(mat)
                if n != int(q["n_valid"]) or n < 20:
                    raise ValueError(k)
                xc = mat - mat.mean(0)
                cov = xc.T @ xc / (n - 1)
                sd = np.sqrt(np.diag(cov))
                if not np.allclose(
                    sd, [float(q["sd_" + names[i]]) for i in ix], atol=1e-10, rtol=1e-10
                ):
                    raise ValueError("Inconsistent SD " + k)
                row = dict(id=sid, part=part, n_valid=n, weak=int(q["weak"]))
                for j, u in enumerate(ix):
                    for i, v in enumerate(ix[j:], j):
                        tag = names[u] + "__" + names[v]
                        row["cov__" + tag] = float(cov[j, i])
                        if i != j:
                            row["rho__" + tag] = (
                                float(np.clip(cov[j, i] / sd[j] / sd[i], -1, 1))
                                if min(sd[i], sd[j]) > 1e-12
                                else None
                            )
                rows.append(row)
    if guide or len(rows) != 500:
        raise ValueError("Missing profiles")
    rows.sort(key=lambda r: (r["id"], r["part"]))
    if dest.exists():
        raise FileExistsError("Choose a new CSV path")
    with dest.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    out = {}
    for key in ["rho__left_um__c1_um", "rho__right_um__c5_um", "rho__ref_intercept_um__c3_um"]:
        vals = np.asarray([r[key] for r in rows if r["part"] == "full" and r[key] is not None])
        out[key] = dict(
            defined=len(vals), median=float(np.median(vals)), median_abs=float(np.median(abs(vals)))
        )
    print(json.dumps(dict(status="PASS", profiles=len(rows), full_window_unweighted=out), indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("covariance.py RESULTS NEW_CSV")
    main(Path(sys.argv[1]), Path(sys.argv[2]))

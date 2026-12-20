"""Known-geometry tests, constrained-solver checks, real preflight and pilot."""

import core as g
import moo
import unit
import numpy as np
import joint as j
import measure as m
import uncertainty as uq
from scipy.optimize import nnls
import inputdata as io
import time


def selftest():
    rng = np.random.default_rng(8149)
    A = rng.normal(size=(256, 32, 5))
    y = rng.normal(size=(256, 32))
    G = A.swapaxes(1, 2) @ A
    q = j.matvec(A.swapaxes(1, 2), y)
    c, e = j.nnquad(G, q)
    maxerr = np.max(abs(c - np.array([nnls(a, b)[0] for a, b in zip(A, y)])))
    g.require(maxerr < 1e-7, "NNLS mismatch")
    x = np.arange(-128.0, 129.0, 2.0)
    line = 8.0 + 0.01 * x
    v = 3.0 * np.maximum(0, 1 - (x / 30) ** 2)
    for mode in m.MODES:
        flat = m.vary(x, line, 88, 0, mode)
        gro = m.vary(x, line - v, 88, 0, mode)
        g.require(
            not m.ok(flat) and m.ok(gro) and abs(gro["width_um"] - 60) < 6,
            mode + " synthetic controls",
        )
        z = line - v
        z[64] = np.nan
        g.require(m.vary(x, z, 88, 0, mode)["reason"] == "central_dropout", "missing")
    # Known compact B-spline at tilted, nonzero datum.
    true = np.array([0.5, 2.0, 4.0, 2.0, 0.5])
    z = line - j.SPL(np.clip(x / 30, -1, 1)) @ true
    o = m.vary(x, z, 88, 0)
    est = j.fit(x, z, 2.0, o, True)["joint"]
    err = abs(np.array([est[k] for k in g.C_KEYS]) - true).mean()
    g.require(
        err < 0.15 and abs(est["ref_intercept_um"] - 8) < 0.03 and abs(est["width_um"] - 60) < 5,
        "geometry",
    )
    shifted = m.vary(x, z + 13, 88, 0)
    q2 = j.fit(x, z + 13, 2.0, shifted)["joint"]
    g.require(
        abs(q2["ref_intercept_um"] - est["ref_intercept_um"] - 13) < 1e-6
        and np.max(abs(q2["curve"] - est["curve"])) < 1e-6,
        "translation",
    )
    idx, k = uq.indices(25, 128, 65)
    g.require(
        idx.shape == (128, 25) and np.all(np.diff(idx.reshape(-1, k), axis=1) % 25 == 1),
        "Block bootstrap",
    )
    return dict(
        status="PASS",
        nnls_cases=len(A),
        MOO=moo.selftest(),
        max_solver_difference=maxerr,
        synthetic_cmae_um=err,
        synthetic_width_um=est["width_um"],
        synthetic_datum_um=est["ref_intercept_um"],
        flat_rejected=True,
        dropout_rejected=True,
        vertical_translation=True,
    )


def preflight(locations, reg):
    key = "LA-09_ii"
    t = time.perf_counter()
    z, h = g.read_sur(io.fetch(locations[key], reg[key]["sha256"]))
    _, oo = g.scan_segments(key, z, h)
    r = oo[0]["row"]
    x, p, step, *_ = m.patch_for(r, z, h)
    q = unit.source(x, p, step, r["id"], "full", uq.REPS)
    g.require(
        len(oo) == 4
        and q["info"]["reps"] == 128
        and q["ci"][0]["usable"]
        and len(q["methods"]) >= 34
        and len(q["grid"]) == 54
        and sum(v["selected"] for v in q["grid"]) == 1,
        "real preflight",
    )
    return dict(
        status="PASS",
        id=r["id"],
        boot=uq.REPS,
        joint_accepted=q["ci"][0]["n_valid"],
        selection=q["methods"]["moo"]["configuration"],
        cv_splits=q["methods"]["moo"]["cv_splits"],
        seconds=time.perf_counter() - t,
        peak_MiB=g.peak(),
    )


PILOT = ["LA-09_ii", "LA-04_ii", "LA-11_ii"]


def pilot(out):
    scores = []
    picked = []
    for name in PILOT:
        d = unit.load(out, name)
        picked.extend(r for r in d["estimates"] if r["method"] == "moo")
        targets = {(r["id"], r["part"]): r["base"] for r in d["profiles"]}
        for p in d["estimates"]:
            if p["part"] == "full" or p["method"] not in [
                "bs5_positive",
                "bern6_positive",
                "joint",
                "joint_rep",
                *j.JOINT[:3],
                *moo.EXTRA,
            ]:
                continue
            t = targets[p["id"], "B" if p["part"] == "A" else "A"]
            if m.ok(t):
                scores.append(
                    dict(
                        id=p["id"],
                        method=p["method"],
                        mae_um=np.mean(abs(m.project(p, m.X) - m.project(t, m.X))),
                    )
                )
    g.require(len(scores) > 0, "pilot transfer")
    per = {k: np.mean([r["mae_um"] for r in rr]) for k, rr in g.groups(scores, "method").items()}
    g.require(
        all(k in per and np.isfinite(per[k]) for k in [*j.JOINT, *moo.EXTRA]), "pilot ablations"
    )
    return dict(
        status="PASS",
        maps=PILOT,
        pairs=len(set(r["id"] for r in scores)),
        directional_mean=per,
        diagnostic=True,
        adaptive_profiles=len(picked),
        reserve=sum(t["fallback"] for t in picked),
        mean_front=float(np.mean([t["front_size"] for t in picked])),
        basis_counts={k: len(v) for k, v in g.groups(picked, "basis").items()},
        production_replacement=False,
    )

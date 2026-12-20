"""Secondary descriptive checks, explicitly separated from the locked primary experiment."""

import core as g
import moo
import numpy as np
import evaluation as ev

KEYS = [*ev.PRIMARY, "raw_height_um", "cmae_um", "abs_depth_um", "abs_area_um2"]
SCALES = ["depth_ratio", "area_ratio", "local_shape_mae_um"]


def summarize(rr, keys):
    samples = [ev.avg(r, keys) for r in g.groups(rr, "specimen").values()]
    return dict(n_ids=len(rr), n_specimens=len(samples), **ev.avg(samples, keys))


def holdout(fixed):
    lookup = g.groups(fixed, "family")
    folds = []
    totals = []
    for family, test in lookup.items():
        training = [r for r in fixed if r["family"] != family]
        train = {r["specimen"] for r in training}
        valid = {r["specimen"] for r in test}
        g.require(train.isdisjoint(valid), "LOFO specimens")
        scores = {tag: summarize(rr, KEYS) for tag, rr in g.groups(training, "method").items()}
        y = np.array([[scores[t][k] for k in ev.PRIMARY] for t in moo.CODES])
        r = (y - y.min(0)) / (0.01 + y.min(0))
        cost = r.max(1) + 0.01 * r.sum(1)
        idx = int(cost.argmin())
        choice = moo.CODES[idx]
        held = [v for v in test if v["method"] == choice]
        totals += held
        folds.append(
            dict(
                family=family,
                selected=choice,
                train_specimens=sorted(train),
                test_specimens=sorted(valid),
                train_F=y[idx, 0],
                train_G=y[idx, 1],
                train_S=y[idx, 2],
                **summarize(held, KEYS),
            )
        )
    g.require(len(totals) == len({r["id"] for r in totals}) == 142, "LOFO missing pairs")
    return folds, dict(method="global_LOFO", **summarize(totals, KEYS))


def scale(v, own):
    return dict(
        depth_ratio=v["depth_um"] / own["depth_um"],
        area_ratio=v["area_um2"] / own["area_um2"],
        local_shape_mae_um=abs(moo.m.project(v, moo.m.X) - moo.m.project(own, moo.m.X)).mean(),
    )


def sweep(data, targets, fixed):
    ids = sorted(sid for (sid, part, key) in targets if key == "transfer" and part == "A")
    index = {(t["id"], t["part"], t["method"]): t for t in data["estimates"] if t["part"] != "full"}
    ordered = [(s, k) for s in ids for k in ("A", "B")]
    truth = [targets[s, k, "transfer"] for s, k in ordered]
    own = [truth[i ^ 1][0] for i in range(len(truth))]
    mat = np.array([v["curve"] for v in own])
    results = []

    def compute(name, pred):
        rows = []
        for i, v in enumerate(pred):
            target, meta = truth[i]
            metric = ev.score(v, target, meta)
            rows.append(
                dict(
                    specimen=meta["specimen"],
                    instability_um=ev.discrepancy(v, pred[i ^ 1]),
                    **scale(v, own[i]),
                    **metric,
                )
            )
        return dict(
            method=name,
            n_ids=len(ids),
            n_specimens=len({r["specimen"] for r in rows}),
            **{
                k: v
                for k, v in summarize(rows, KEYS + SCALES).items()
                if k not in ["n_ids", "n_specimens"]
            },
            depth_below_60pct=sum(r["depth_ratio"] < 0.60 for r in rows),
            area_below_60pct=sum(r["area_ratio"] < 0.60 for r in rows),
        )

    for k in [
        "moo",
        "joint",
        "shape_only",
        "no_stability",
        "unpenalised",
        "equal_sum",
        "fixed_bern5",
        "fixed_spl5",
        "zero",
    ]:
        results.append(compute(k, [index[s, t, k] for s, t in ordered]))
    for basis in ["ber5", "spl5"]:
        for penalty in [0.0, 0.3, 3.0, 10.0, 30.0, 100.0]:
            _, curves = moo.fit_many(mat, basis, penalty)
            common = moo.canonical(curves)
            pred = [moo.j.fromref(v, y, c) for v, y, c in zip(own, curves, common)]
            name = f"base_{basis}_{penalty:g}"
            out = compute(name, pred)
            if penalty <= 3:
                ref = next(r for r in fixed if r["method"] == name)
                g.require(
                    all(np.isclose(out[k], ref[k], atol=1.0e-7, rtol=1.0e-7) for k in KEYS),
                    "Fixed grid consistency",
                )
            results.append(out)
    return results

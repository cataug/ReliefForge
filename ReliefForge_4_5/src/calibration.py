"""Resampling intervals for measured parameters and out-of-family predictive intervals."""

import core as g
import numpy as np
from collections import Counter
import joint as j
import evaluation as ev

ALPHA = 0.10
KEYS = ["coef_marginal", "coef_all5", "coef_width_um", "coef_interval_score_um"] + [
    f"c{i}_hit" for i in range(1, 6)
]
NAT = ["left_um", "right_um", "width_um", "ref_intercept_um", "ref_slope", "depth_um", "area_um2"]
NKEYS = [k + "_" + v for k in NAT for v in ["hit", "span", "score"]]


def cover(y, l, u):
    y, l, u = [np.asarray(z, float) for z in [y, l, u]]
    g.require(np.all(l <= u), "Reversed bounds")
    # Guard against floating-point artefacts at the exact zero boundary.
    hit = (y >= l - 1e-10) & (y <= u + 1e-10)
    score = (u - l) + 2 / ALPHA * (np.maximum(0, l - y) + np.maximum(0, y - u))
    return hit, u - l, score


def coeff(y, l, u):
    hit, w, s = cover(y, l, u)
    return dict(
        coef_marginal=hit.mean(),
        coef_all5=int(hit.all()),
        coef_width_um=w.mean(),
        coef_interval_score_um=s.mean(),
        **{f"c{k + 1}_hit": int(t) for k, t in enumerate(hit)},
    )


def wquantile(x, w):
    order = np.argsort(x, kind="stable")
    total = np.cumsum(w[order])
    return float(x[order[np.searchsorted(total, total[-1] * (1 - ALPHA))]])


def vector(r):
    return np.array([r[k] for k in g.C_KEYS])


def observation_intervals(data, targets):
    transfer = []
    out = []
    CI = {(r["id"], r["part"], r["method"]): r for r in data["intervals"]}
    estimates = {(r["id"], r["part"], r["method"]): r for r in data["estimates"]}
    for (sid, part, target), (y, _) in targets.items():
        if target == "fit":
            continue
        obs = j.vector(y)
        for method in ("joint", "bs5_positive", "conditional", "moo"):
            r = CI[sid, part, method]
            if not r["usable"]:
                continue
            base = estimates[sid, part, "bs5_positive" if method == "conditional" else method]
            lo, hi = (np.array([r[p + k] for k in j.FIELDS]) for p in ["lo_", "hi_"])
            metrics = coeff(obs[-5:], lo[-5:], hi[-5:])
            hits, spans, scores = cover(obs[:7], lo[:7], hi[:7])
            for i, k in enumerate(NAT):
                metrics.update(
                    {k + "_hit": int(hits[i]), k + "_span": spans[i], k + "_score": scores[i]}
                )
            out.append(
                dict(
                    ev.meta(base),
                    method=method,
                    target=target,
                    degenerate=int(y.get("derived_status") == "DEGENERATE"),
                    **metrics,
                )
            )
            if target == "transfer" and method != "conditional":
                prediction = vector(base)
                scale = np.maximum((hi[-5:] - lo[-5:]) / 2, max(0.1, 0.02 * base["depth_um"]))
                transfer.append(
                    dict(
                        ev.meta(base),
                        method=method,
                        truth=obs[-5:],
                        pred=prediction,
                        scale=scale,
                        depth=base["depth_um"],
                    )
                )
    return out, transfer


def calibrated(transfer):
    bounds = []
    folds = []
    for model, allrows in g.groups(transfer, "method").items():
        for family, valid in g.groups(allrows, "family").items():
            train = [r for r in allrows if r["family"] != family]
            ids = {r["specimen"] for r in train}
            g.require(ids.isdisjoint(v["specimen"] for v in valid), "Specimen leakage")
            counts = Counter(r["specimen"] for r in train)
            weights = np.array([1 / counts[r["specimen"]] for r in train])
            for scale in ["constant", "adaptive", "depth"]:
                tag = model + "_" + scale

                def unit(r):
                    if scale == "constant":
                        return np.ones(5)
                    if scale == "depth":
                        return np.full(5, max(0.1, r["depth"]))
                    return r["scale"]

                err = np.array([max(abs(r["truth"] - r["pred"]) / unit(r)) for r in train])
                q = wquantile(err, weights)
                folds.append(
                    dict(
                        method=tag,
                        held_out_family=family,
                        train_families=sorted(set(r["family"] for r in train)),
                        train_specimens=sorted(ids),
                        test_specimens=sorted({r["specimen"] for r in valid}),
                        training_directions=len(train),
                        test_directions=len(valid),
                        radius=q,
                    )
                )
                for r in valid:
                    lo = np.maximum(0, r["pred"] - q * unit(r))
                    hi = r["pred"] + q * unit(r)
                    bounds.append(
                        dict(
                            ev.meta(r),
                            method=tag,
                            target="transfer",
                            lower=lo,
                            upper=hi,
                            truth=r["truth"],
                            predicted=r["pred"],
                            **coeff(r["truth"], lo, hi),
                        )
                    )
    return bounds, folds


def summary(rows, keys):
    total = []
    families = []
    for (target, name), rr in g.groups(rows, lambda v: (v["target"], v["method"])).items():
        panels = [("all", rr)]
        if target != "transfer":
            panels.append(("nondegenerate", [r for r in rr if r["degenerate"] == 0]))
        for panel, block in panels:
            subset = []
            for sid, dirs in g.groups(block, "id").items():
                if target == "transfer" and len(dirs) != 2:
                    continue
                subset.extend(dirs)
            per = [
                dict(family=ss[0]["family"], **ev.avg(ss, keys))
                for ss in g.groups(subset, "specimen").values()
            ]
            if not per:
                continue
            total.append(
                dict(
                    target=target,
                    method=name,
                    cohort=panel,
                    n_ids=len(set(t["id"] for t in subset)),
                    n_directions=len(subset),
                    n_specimens=len(per),
                    raw_all5_hits=sum(t["coef_all5"] for t in subset),
                    **ev.avg(per, keys),
                )
            )
            for fam, ff in g.groups(per, "family").items():
                families.append(
                    dict(
                        target=target,
                        method=name,
                        cohort=panel,
                        family=fam,
                        n_specimens=len(ff),
                        **ev.avg(ff, keys),
                    )
                )
    return total, families


def run(data, targets):
    raw, transfer = observation_intervals(data, targets)
    cal, folds = calibrated(transfer)
    a, aa = summary(raw, KEYS + NKEYS)
    b, bb = summary(cal, KEYS)
    return dict(
        interval_check=raw,
        interval_summary=a,
        interval_by_family=aa,
        predictive_bounds=cal,
        calibration_folds=folds,
        predictive_summary=b,
        predictive_by_family=bb,
    )

"""Frozen point comparisons, paired family tests and instrument-independent endpoints where available."""

import core as g
import moo
import unit, measure as m, baselines as b, reviewcode as human, inputdata as io
import numpy as np
import itertools

METS = [
    "mae_fixed_um",
    "mae_union_um",
    "raw_height_um",
    "mae_norm_um",
    "abs_area_um2",
    "abs_depth_um",
    "width_error_um",
    "edge_error_um",
    "line_error_um",
    "cmae_um",
    "negative_pct",
    "geom_rel",
]


PRIMARY = ("mae_fixed_um", "geom_rel", "instability_um")


def discrepancy(a, b):
    return float(np.mean([abs(a[k] - b[k]) for k in g.C_KEYS]))


def avg(rr, keys):
    return {k: float(np.mean([r[k] for r in rr])) for k in keys}


def meta(r):
    return {k: r[k] for k in ["id", "specimen", "map_id", "family", "part"]}


def score(p, target, profile):
    x = np.array(profile["x_um"])
    z = np.array(profile["z_um"], float)
    good = (abs(x) <= 87) & np.isfinite(z)
    predicted = p["ref_intercept_um"] + p["ref_slope"] * x[good] - m.project(p, x[good])
    a, b0 = p["left_um"], p["right_um"]
    c, d = target["left_um"], target["right_um"]
    union = ((m.X >= a) & (m.X <= b0)) | ((m.X >= c) & (m.X <= d))
    dif = abs(m.project(p, m.X) - m.project(target, m.X))
    W, H = target["width_um"], max(0.1, target["depth_um"])
    geo = (
        (abs(p["width_um"] - W) + (abs(a - c) + abs(b0 - d)) / 2) / W
        + (
            abs(p["depth_um"] - target["depth_um"])
            + abs(p["ref_intercept_um"] - target["ref_intercept_um"])
        )
        / H
        + abs(p["area_um2"] - target["area_um2"]) / (W * H)
    ) / 5.0
    return dict(
        geom_rel=geo,
        mae_fixed_um=dif.mean(),
        mae_union_um=dif[union].mean(),
        raw_height_um=np.mean(abs(predicted - z[good])),
        mae_norm_um=np.mean(abs(np.array(p["curve"]) - target["curve"])),
        abs_area_um2=abs(p["area_um2"] - target["area_um2"]),
        abs_depth_um=abs(p["depth_um"] - target["depth_um"]),
        width_error_um=abs(p["width_um"] - target["width_um"]),
        edge_error_um=(abs(a - c) + abs(b0 - d)) / 2,
        line_error_um=abs(p["ref_intercept_um"] - target["ref_intercept_um"]),
        cmae_um=np.mean([abs(p[k] - target[k]) for k in g.C_KEYS]),
        negative_pct=np.mean(np.array(p["curve"]) < -1e-8) * 100,
    )


def load_all(out):
    ids = sorted(g.read(out / "computed.json")["units"])
    batches = [unit.load(out, k) for k in ids]
    return {key: [v for d in batches for v in d[key]] for key in batches[0]}


def load_humans(data):
    # The historical form displayed six decimals. Only its 34 original windows enter here.
    profiles = [p for p in data["profiles"] if p["part"] == "full"]
    wave = human.first_wave(profiles)
    cases = {}
    for key, p in wave.items():
        cases[key] = g.pack({k: np.asarray(p[k], float).round(6) for k in ["x_um", "z_um"]})
    hashes = g.read(io.REF / "agreement.json")["source_sha256"]
    g.require(
        [g.sha(p) for p in sorted(human.APP.glob("*.json"))] == hashes, "Source annotations changed"
    )
    labels = io.load(cases, human.APP)
    manual = {}
    decisions = []
    for key, p in wave.items():
        sid = p["id"]
        r = dict(id=sid, blind_id=key, automatic=p["base"]["reason"])
        for role in "AB":
            v = labels[role][key]
            r[role] = v["status"]
            if v["status"] == "groove":
                manual[sid, role] = dict(
                    id=sid, reviewer=role, **human.manual(cases[key], v["marks"])
                )
        decisions.append(r)
    g.require(len(manual) == 42, "Incomplete annotations")
    return manual, decisions


def endpoints(data, manual):
    prof = {(r["id"], r["part"]): r for r in data["profiles"]}
    mapping = {}
    for (sid, part), p in prof.items():
        if not m.ok(p["base"]):
            continue
        opposite = {"A": "B", "B": "A", "full": "full"}[part]
        target = prof[sid, opposite]
        if m.ok(target["base"]):
            key = "fit" if part == "full" else "transfer"
            mapping[sid, part, key] = (target["base"], target)
        if part == "full":
            for role in "AB":
                if (sid, role) in manual:
                    mapping[sid, part, "human_" + role] = (manual[sid, role], p)
    return mapping


def directional(data, targets):
    qs = {r["id"]: r["qc43"] for r in data["status"] if r["part"] == "full"}
    rows = []
    ref = {(v["id"], v["part"], v["method"]): v for v in data["estimates"]}
    for p in data["estimates"]:
        sid, part = p["id"], p["part"]
        for target in ("transfer",) if part != "full" else ("fit", "human_A", "human_B"):
            pair = (sid, part, target)
            if pair not in targets:
                continue
            t, profile = targets[pair]
            mate = (
                ref.get((sid, "A" if part == "B" else "B", p["method"]))
                if target == "transfer"
                else None
            )
            rows.append(
                dict(
                    **meta(p),
                    target=target,
                    method=p["method"],
                    qc43=qs[sid],
                    degenerate=int(t.get("derived_status") == "DEGENERATE"),
                    instability_um=discrepancy(p, mate) if mate else None,
                    **score(p, t, profile),
                )
            )
    return rows


def paired_dirs(points):
    ret = []
    for (t, name, sid), rr in g.groups(
        points, lambda r: (r["target"], r["method"], r["id"])
    ).items():
        if t == "transfer" and len(rr) < 2:
            continue
        g.require(
            {r["part"] for r in rr} == ({"A", "B"} if t == "transfer" else {"full"}),
            "Wrong directions",
        )
        x = rr[0]
        ret.append(
            dict(
                target=t,
                method=name,
                id=sid,
                specimen=x["specimen"],
                family=x["family"],
                qc43=x["qc43"],
                degenerate=x["degenerate"],
                **avg(rr, METS + (["instability_um"] if t == "transfer" else [])),
            )
        )
    return ret


def tests(rows, label):
    groups = g.groups(rows, "method")
    fam = sorted(set(r["family"] for r in rows))
    n = len(fam)
    g.require(n == 6, "Unexpected number of test families")
    idx = np.random.default_rng(451218).integers(0, n, (20000, n))
    sign = np.asarray(list(itertools.product([-1, 1], repeat=n)))
    output = []
    for metric in PRIMARY:

        def aggregate(rr):
            return np.array([np.mean([r[metric] for r in rr if r["family"] == k]) for k in fam])

        test = aggregate(groups["moo"])
        for name, group in groups.items():
            if name == "moo":
                continue
            dif = test - aggregate(group)
            lo, hi = np.percentile(dif[idx].mean(1), [2.5, 97.5])
            p = np.mean(abs(sign @ dif) >= abs(dif.sum()) - 1e-10)
            output.append(
                dict(
                    cohort=label,
                    control=name,
                    metric=metric,
                    n_families=n,
                    delta=dif.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((dif < -1e-10).sum()),
                    p=p,
                    **dict(zip(fam, dif)),
                )
            )
    running = 0.0
    for i, r in enumerate(sorted(output, key=lambda v: v["p"])):
        running = max(running, min(1.0, (len(output) - i) * r["p"]))
        r["p_holm"] = running
    return output


def summarise(pairs):
    summary = []
    bysp = []
    totest = []
    subgroup = []
    for t, tt in g.groups(pairs, "target").items():
        keys = METS + (["instability_um"] if t == "transfer" else [])
        sets = {k: {r["id"] for r in rr} for k, rr in g.groups(tt, "method").items()}
        g.require(set(b.ALL) == set(sets), "Missing methods for " + t)
        orig = sets["bs5_positive"]
        allcommon = set.intersection(*sets.values())
        core = [k for k in b.ALL if sets[k] == orig and k not in b.REFITS]
        panels = [
            ("available", tt),
            ("all_common", [r for r in tt if r["id"] in allcommon]),
            ("primary", [r for r in tt if r["method"] in core]),
        ]
        if t.startswith("human_"):
            panels.append(
                ("nondegenerate", [r for r in tt if r["id"] in allcommon and not r["degenerate"]])
            )
        for pop, rows in panels:
            blocks = []
            for name, rr in g.groups(rows, "method").items():
                per = []
                for sample, block in g.groups(rr, "specimen").items():
                    per.append(
                        dict(
                            target=t,
                            cohort=pop,
                            method=name,
                            specimen=sample,
                            family=block[0]["family"],
                            n=len(block),
                            **avg(block, keys),
                        )
                    )
                bysp.extend(per)
                blocks.extend(per)
                summary.append(
                    dict(
                        target=t,
                        cohort=pop,
                        method=name,
                        n_ids=len(rr),
                        n_specimens=len(per),
                        n_families=len(set(v["family"] for v in per)),
                        **avg(per, keys),
                        **{"median_" + k: np.median([r[k] for r in rr]) for k in keys},
                    )
                )
            if t == "transfer" and pop in ["primary", "all_common"]:
                totest.extend(tests(blocks, pop))
            if t == "transfer" and pop == "primary":
                for (qc, name), group in g.groups(rows, lambda r: (r["qc43"], r["method"])).items():
                    sp = [avg(a, keys) for a in g.groups(group, "specimen").values()]
                    subgroup.append(
                        dict(
                            qc43=qc,
                            method=name,
                            n_ids=len(group),
                            n_specimens=len(sp),
                            **avg(sp, keys),
                        )
                    )
    return summary, bysp, totest, subgroup


def regression(data, manual, points):
    lookup = {
        (r["id"], r["part"], r["method"]): r for r in points if r["target"] in ["fit", "transfer"]
    }
    counts = {}

    drift = []

    def close(k, x, y, tol=1.0e-6):
        x, y = float(x), float(y)
        g.require(np.isfinite([x, y]).all(), "Nonfinite control " + k)
        if np.isclose(x, y, atol=tol, rtol=tol):
            return
        if k.startswith("4.4 ") and np.isclose(x, y, atol=1e-4, rtol=1e-5):
            drift.append(dict(metric=k, id=r["id"], part=r["part"], method=r["method"],
                              current=x, reference=y, abs_delta=abs(x-y)))
            return
        g.require(False, f"{k} {r.get('id')} {r.get('method')}: {x} vs {y}")

    def control(k):
        rows = g.rows(io.REF / k)
        counts[k] = len(rows)
        return rows

    for r in control("controls44.csv"):
        prior = lookup[r["id"], r["part"], r["method"]]
        for k in list(r)[3:]:
            close("4.4 " + k, prior[k], r[k])
    for r in control("controls42.csv"):
        p = lookup[r["id"], r["part"], r["method"]]
        for k in ("mae_fixed_um", "mae_union_um", "mae_norm_um", "abs_depth_um", "abs_area_um2"):
            close("4.2 " + k, p[k], r[k])
    for r in control("controls43.csv"):
        name = (
            {"bs5": "bs5_positive", "bern6": "bern6_positive", "trace": "trace101"}.get(
                r["method"], r["method"]
            )
            if r["mode"] == "v42"
            else r["mode"] + "_" + r["method"]
        )
        p = lookup[r["id"], r["source"], name]
        close("4.3", p["mae_fixed_um"], r["mae_um"])
    for r in control("controls41.csv"):
        name = {"BS5_area": "bs5_exact_area"}.get(r["method"], r["method"].lower())
        close("4.1 " + name, lookup[r["id"], "full", name]["mae_norm_um"], r["mae_um"])
    for r in control("manual43.csv"):
        v = manual[r["id"], r["reviewer"]]
        for k in list(r)[2:]:
            close("ratings", v[k], r[k])
    expected = {r["id"]: r["qc"] for r in control("qc43.csv")}
    actual = {r["id"]: r["qc43"] for r in data["status"] if r["part"] == "full"}
    g.require(actual == expected, "QC 4.3 changed")
    counts["control44_drift"] = drift
    if drift:
        g.log("NUMERIC DRIFT (4.4)",len(drift),"entries in summary.json, max",max(q["abs_delta"] for q in drift))
    return counts


def fixed_grid(data, targets):
    """External descriptive check of every fixed configuration. Never queried by the selector."""
    idx = {(r["id"], r["part"], r["configuration"]): r for r in data["grid"] if r["part"] != "full"}
    pairs = []
    for key, p in idx.items():
        sid, part, tag = key
        if part != "A" or (sid, part, "transfer") not in targets:
            continue
        q = idx[sid, "B", tag]
        a, t = targets[sid, "A", "transfer"]
        b, u = targets[sid, "B", "transfer"]
        vals = [score(moo.restore(p), a, t), score(moo.restore(q), b, u)]
        pairs.append(
            dict(
                method=tag,
                id=sid,
                specimen=t["specimen"],
                family=t["family"],
                instability_um=discrepancy(p, q),
                **avg(vals, METS),
            )
        )
    out = []
    for name, r in g.groups(pairs, "method").items():
        g.require(len(r) == 142, "Changed grid denominator")
        keys = METS + ["instability_um"]
        samples = [avg(s, keys) for s in g.groups(r, "specimen").values()]
        out.append(dict(method=name, n_ids=len(r), n_specimens=len(samples), **avg(samples, keys)))
    g.require(len(out) == 54, "Fixed configuration grid")
    return pairs, out


def selection_analysis(data, targets):
    by = {(r["id"], r["part"]): r for r in data["estimates"] if r["method"] == "moo"}
    choices = [m.compact(r) for r in by.values()]
    switches = []
    for (sid, part), a in by.items():
        if part != "A" or (sid, "A", "transfer") not in targets:
            continue
        b = by[sid, "B"]
        same = lambda k: int(a[k] != b[k])
        switches.append(
            dict(
                id=sid,
                specimen=a["specimen"],
                family=a["family"],
                config_A=a["configuration"],
                config_B=b["configuration"],
                reserve_A=a["fallback"],
                reserve_B=b["fallback"],
                changed=same("configuration"),
                basis_change=same("basis"),
                family_change=int(a["basis"][:3] != b["basis"][:3]),
                geometry_change=same("geometry"),
                penalty_change=same("penalty"),
                instability_um=discrepancy(a, b),
            )
        )
    g.require(len(switches) == 142 and len(choices) == 500, "Selection denominators")
    detail = {}
    for part in ("full", "A", "B", "all"):
        block = [r for r in choices if part == "all" or r["part"] == part]
        solved = [r for r in block if not r["fallback"]]
        detail[part] = dict(
            n=len(block),
            n_solved=len(solved),
            fallback=len(block) - len(solved),
            insufficient=sum(r["cv_splits"] < 2 for r in block),
            basis={k: len(u) for k, u in g.groups(solved, "basis").items()},
            geometry={k: len(u) for k, u in g.groups(solved, "geometry").items()},
            penalty={str(k): len(u) for k, u in g.groups(solved, "penalty").items()},
            front_mean=np.mean([r["front_size"] for r in solved]),
            front_median=np.median([r["front_size"] for r in solved]),
            varies_all=sum(all(r["range_" + k] > 1e-10 for k in moo.KEYS) for r in solved),
            **avg(solved, ["hypervolume", "HV_bern5", "HV_spl5", "range_F", "range_G", "range_S"]),
        )
    detail["paired"] = dict(
        pairs=len(switches),
        any_fallback=sum(bool(r["reserve_A"] or r["reserve_B"]) for r in switches),
        **{
            k: sum(r[k] for r in switches)
            for k in (
                "changed",
                "basis_change",
                "penalty_change",
                "geometry_change",
                "family_change",
            )
        },
    )
    return choices, switches, detail

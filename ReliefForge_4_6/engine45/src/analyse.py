"""Export forward estimates and interval diagnostics. No fits using the human status or marks."""

import core as g
import unit, runner, joint as j, measure as m
import evaluation as ev, calibration as ca
import numpy as np
from collections import Counter
import atlas, moo, diagnostics as dg


def report(out, folder):
    folder.mkdir(exist_ok=True, parents=True)
    data = ev.load_all(out)
    manual, dec = ev.load_humans(data)
    targets = ev.endpoints(data, manual)
    points = ev.directional(data, targets)
    check = ev.regression(data, manual, points)
    pairs = ev.paired_dirs(points)
    summary, spec, tests, sub = ev.summarise(pairs)
    uq = ca.run(data, targets)
    fixed, grid_summary = ev.fixed_grid(data, targets)
    chosen, switches, selection = ev.selection_analysis(data, targets)
    global_folds, held = dg.holdout(fixed)
    sweep = dg.sweep(data, targets, grid_summary)
    g.js(folder / "selection_summary.json", selection)
    g.js(folder / "held_out_summary.json", held)
    q = {s["id"]: s for s in data["status"] if s["part"] == "full"}
    joint = {(r["id"], r["part"]): r for r in data["estimates"] if r["method"] == "joint"}
    adaptive = {(r["id"], r["part"]): r for r in data["estimates"] if r["method"] == "moo"}
    intervals = {(r["id"], r["part"]): r for r in data["intervals"] if r["method"] == "moo"}
    base = {(r["id"], r["part"]): r for r in data["estimates"] if r["method"] == "bs5_positive"}
    decisions = {r["id"]: r for r in dec}
    actual = []
    for p in data["profiles"]:
        if p["part"] != "full":
            continue
        sid = p["id"]
        key = (sid, "full")
        o = {
            k: p[k]
            for k in (
                "id",
                "map_id",
                "specimen",
                "family",
                "axis",
                "axis_um",
                "start_um",
                "stop_um",
                "n_transects",
                "blind_id",
            )
        }
        o.update(reason=q[sid]["reason"], qc43=q[sid]["qc43"], in_wave=int(sid in decisions))
        if key in adaptive:
            pred, ci = adaptive[key], intervals[key]
            o.update(m.compact(pred))
            o.update({k: v for k, v in ci.items() if k not in ("id", "part", "method")})
            o.update(
                left_map_um=p["axis_um"] + pred["left_um"],
                right_map_um=p["axis_um"] + pred["right_um"],
            )
            o.update({"base_" + k: base[key][k] for k in j.FIELDS})
        actual.append(o)
    flatprofiles = [
        dict({k: v for k, v in row.items() if k != "base"}, **row["base"])
        for row in data["profiles"]
    ]
    values = dict(
        geometry=actual,
        candidate_objectives=data["grid"],
        selection=chosen,
        switches=switches,
        fixed_grid_pairs=fixed,
        fixed_grid_summary=grid_summary,
        lofo_folds=global_folds,
        smoothing=sweep,
        manual=list(manual.values()),
        ratings=dec,
        point_summary=summary,
        tests=tests,
        by_specimen=spec,
        by_status=sub,
        scores=points,
        paired=pairs,
        profiles=flatprofiles,
        **uq,
    )
    for k in ("axes", "status", "estimates", "resampling", "intervals"):
        values[k] = data[k]
    for k, v in values.items():
        g.table(folder / (k + ".csv"), v)
    # Row b of a single draw array always contains one jointly fitted parameter vector.
    # Do not pool marginal quantiles to draw a profile.
    draws = folder / "draws"
    draws.mkdir(exist_ok=True)
    curve_bands = {}
    validated = 0
    for name in sorted(g.read(out / "computed.json")["units"]):
        npz = unit.paths(out, name)[1]
        dst = draws / npz.name
        if not dst.exists() or g.sha(dst) != g.sha(npz):
            temp = dst.with_suffix(".tmp")
            temp.write_bytes(npz.read_bytes())
            temp.replace(dst)
        with np.load(dst, allow_pickle=False) as archive:
            for akey in archive.files:
                sid, part, tag = akey.split("__")
                arr = archive[akey]
                if tag == "moo_native":
                    g.require(
                        arr.shape == (128, len(adaptive[sid, part]["native"])), "Native draw size"
                    )
                    continue
                g.require(arr.shape == (128, len(j.FIELDS)), akey + " dimension")
                if tag != "moo":
                    continue
                ci = intervals[sid, part]
                a = arr[np.isfinite(arr).all(1)]
                g.require(
                    len(a) == ci["n_valid"] and np.min(a[:, -5:]) >= 0, akey + " successful draws"
                )
                g.require(np.allclose(a[:, 2], a[:, 1] - a[:, 0]), "Draw geometry")
                if not ci["usable"]:
                    continue
                for frac, prefix in zip([0.05, 0.5, 0.95], ["lo_", "median_", "hi_"]):
                    pred = np.quantile(a, frac, axis=0)
                    g.require(
                        np.allclose(pred, [ci[prefix + field] for field in j.FIELDS]),
                        akey + " quantile",
                    )
                validated += 1
                native = archive[sid + "__" + part + "__moo_native"]
                valid = np.isfinite(native).all(1)
                g.require(np.array_equal(valid, np.isfinite(arr).all(1)), "Selection mask")
                curves = native[valid] @ moo.basis(adaptive[sid, part]["basis"]).T
                g.require(
                    np.allclose(curves.max(1), a[:, 5])
                    and np.allclose(curves.sum(1) * a[:, 2] / 100, a[:, 6])
                    and np.allclose(moo.canonical(curves), a[:, -5:]),
                    "Native envelope regression",
                )
                if part == "full":
                    V = np.array(
                        [
                            np.interp(m.X, r[0] + r[2] * m.U, y, left=0, right=0)
                            for r, y in zip(a, curves)
                        ]
                    )
                    curve_bands[sid] = np.quantile(V, [0.05, 0.5, 0.95], axis=0)
    g.js(
        folder / "draw_layout.json",
        dict(
            keys="id__part__method",
            columns=j.FIELDS,
            moo_native="128 by K native amplitudes in selection.csv basis. Other arrays use columns above.",
            moo="Conditional on selected basis, penalty and geometry rule. Boundaries, datum and weights are refitted.",
            missing="NaN rows when selection fails",
            reps=128,
            seed=441218,
            grid_um=m.X,
        ),
    )
    g.table(
        folder / "bands.csv",
        [dict(id=sid, p05=v[0], p50=v[1], p95=v[2]) for sid, v in curve_bands.items()],
    )
    atlas.render(folder, data, actual, manual, decisions, curve_bands)
    bygroup = {
        c: {s["method"]: s for s in summary if s["target"] == "transfer" and s["cohort"] == c}
        for c in ["primary", "all_common"]
    }
    primary = bygroup["primary"]
    best = min(primary.values(), key=lambda r: r["mae_fixed_um"])
    fitted = [r for r in actual if "width_um" in r]
    stats = dict(
        version=runner.VERSION,
        windows=len(actual),
        maps=len(set(s["map_id"] for s in actual)),
        specimens=len(set(s["specimen"] for s in actual)),
        admitted=len(fitted),
        refused=len(actual) - len(fitted),
        status43=Counter(r["qc43"] for r in actual),
        weak_full=sum(r["weak"] for r in fitted),
        edge_changed=sum(bool(r["left_shift"] or r["right_shift"]) for r in fitted),
        at_grid_limit=sum(r["edge_limit"] for r in fitted),
        estimated_profiles=len(joint),
        reps=128,
        draws=sum(r["reps"] for r in data["resampling"]),
        valid_moo_draws=sum(r["n_valid"] for r in intervals.values()),
        primary_moo={k: primary["moo"][k] for k in ev.PRIMARY},
        protocol_satisfied=all(
            r["p_holm"] < 0.05 and r["delta"] < 0
            for r in tests
            if r["cohort"] == "primary"
            and r["control"] in ["bs5_positive", "bern6_positive", "joint"]
        ),
        candidate_count=len(data["grid"]),
        n_selections=len(chosen),
        n_fallback=selection["all"]["fallback"],
        n_old=29,
        n_verified_intervals=validated,
        rated=len(dec),
        manual_positive=len(manual),
        common_positive=sum(r["A"] == r["B"] == "groove" and r["automatic"] == "ok" for r in dec),
        primary_controls=len(primary) - 1,
        methods=len(bygroup["all_common"]),
        frozen_controls=check,
        primary_pairs=best["n_ids"],
        common_pairs=bygroup["all_common"]["joint"]["n_ids"],
        best_primary=best["method"],
        best_mae_um=best["mae_fixed_um"],
        joint_mae_um=primary["joint"]["mae_fixed_um"],
        max_joint_kkt=max(r["max_kkt"] for r in joint.values()),
        transfer_families=best["n_families"],
        transfer_specimens=best["n_specimens"],
    )
    g.js(folder / "summary.json", stats)
    g.write(
        folder / "SUMMARY.txt",
        "\n".join(
            [
                "ReliefForge 4.5.0 / Ti6Al4V V1",
                f"Laser maps {stats['maps']}, windows {len(actual)}, measured {len(fitted)}, unresolved {stats['refused']}.",
                f"MOO conditional profiles {len(joint)}, draws {stats['draws']}, successful {stats['valid_moo_draws']}.",
                f"Primary transfer on {stats['primary_pairs']} pairs. Columns: shape MAE (um), G, coefficient disagreement (um)",
                f"Fallback on {selection['all']['fallback']} of 500 eligible profiles. Joint superiority criterion met: {stats['protocol_satisfied']}",
                *[
                    f"  {v['method']:24s}  {v['mae_fixed_um']:.6f}    {v['geom_rel']:.6f}    {v['instability_um']:.6f}"
                    for v in sorted(primary.values(), key=lambda r: r["mae_fixed_um"])
                ],
                f"All-filter comparison on {stats['common_pairs']} pairs in point_summary.csv (transfer, all_common).",
                "Predicting the other half. Coverage is specimen-balanced, simultaneous for all five coefficients.",
                *[
                    f"  {v['method']:26s} {v['coef_all5']:.2%}   average width {v['coef_width_um']:.4f} um"
                    for v in uq["predictive_summary"]
                ],
                "Conditional measurements. The target is algorithmic and the two halves share a map. No external accuracy guarantee.",
            ]
        )
        + "\n",
    )
    return stats

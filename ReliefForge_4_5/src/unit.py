"""One map is an independent job. Neither annotations nor opposite-half targets enter a fit."""

import core as g
import moo
import numpy as np
import measure as m
import baselines as b
import joint as j
import uncertainty as uq
import inputdata as io
import viewer
import json, gzip, time

PARTS = ["full", "A", "B"]


def source(x, p, step, sid, part, nboot):
    z, support = m.median(p)
    variants = {(band, k): m.vary(x, z, band, step * k) for band, k in m.SCENARIOS}
    v = variants[m.BASE]
    filters = {mode: m.vary(x, z, 88, 0, mode) for mode in b.FILTERS}
    start = time.perf_counter()
    methods = b.candidates(variants, filters)
    oldtime = time.perf_counter() - start
    draws, ci, info, grid = {}, [], None, []
    start = time.perf_counter()
    if m.ok(v):
        methods.update(j.fit(x, z, step, v, True))
        for name in j.JOINT:
            g.require(methods[name]["depth_um"] > 1e-10, sid + " zero-depth fit " + name)
        extra, grid, config = moo.solve(x, p, step, z, v, methods["joint"], sid, part)
        methods.update(extra)
        for tag, base in [("base_ber5_0", "bern6_positive"), ("base_spl5_0", "bs5_positive")]:
            q = next(c for c in grid if c["configuration"] == tag)
            g.require(
                np.allclose(moo.restore(q)["curve"], methods[base]["curve"], atol=1e-7, rtol=1e-7),
                "Basic fit regression",
            )
        pointtime = time.perf_counter() - start
        start = time.perf_counter()
        draws, info = uq.refit(x, p, step, sid, part, v, nboot, config=config)
        ci, reps = uq.summarise(draws, info)
        g.require(
            next(r["usable"] for r in ci if r["method"] == "moo"), "Too few conditional draws"
        )
        methods.update(reps)
    else:
        pointtime = 0.0
    times = [oldtime, pointtime, time.perf_counter() - start]
    quality = (
        min(m.iou(v, o) for o in variants.values()) if len(m.accepted(variants)) == 9 else None
    )
    status = dict(
        id=sid,
        part=part,
        reason=v["reason"],
        n_rows=len(p),
        support_iou=quality,
        physical_iou=m.iou(v, filters["physical"]),
        native_available=int(np.isfinite(z).sum()),
        **{name: o["reason"] for name, o in filters.items()},
    )
    return dict(
        z=z,
        support=support,
        base=v,
        grid=grid,
        methods=methods,
        status=status,
        draws=draws,
        ci=ci,
        info=info,
        times=times,
    )


def compute(name, raw, reg, families, original, ref, nboot):
    t0 = time.perf_counter()
    z, h = g.read_sur(raw)
    axes, obs = g.scan_segments(name, z, h)
    g.require({o["row"]["id"] for o in obs} == set(original[name]), name + " windows changed")
    payload = dict(
        axes=axes,
        profiles=[],
        status=[],
        estimates=[],
        intervals=[],
        resampling=[],
        patches=[],
        grid=[],
    )
    draws = {}
    times = np.zeros(3)
    for case in obs:
        r = case["row"]
        sid = r["id"]
        x, p, step, ii, ctx, ext = m.patch_for(r, z, h)
        g.require(
            np.array_equal(x, case["x"]) and np.allclose(m.median(p)[0], case["z"], equal_nan=True),
            sid + " median",
        )
        half = len(p) // 2
        g.require(ii[half - 1] < ii[half] and not (ii % 4 == 0).any(), sid + " halves")
        meta = {
            k: r[k]
            for k in [
                "id",
                "map_id",
                "specimen",
                "axis",
                "track",
                "axis_um",
                "start_um",
                "stop_um",
                "n_transects",
            ]
        }
        meta.update(
            family=families[r["specimen"]], blind_id=m.digest("grooves:review:42:" + sid)[:12]
        )
        prev = original[name][sid]
        for k in ["axis_um", "start_um", "stop_um", "n_transects"]:
            g.require(abs(float(prev[k]) - meta[k]) <= 1.0e-6, sid + " alignment")
        payload["patches"].append(dict(id=sid, **viewer.png(ctx, ext)))
        parts = {}
        for part, pix in zip(PARTS, [p, p[:half], p[half:]]):
            q = source(x, pix, step, sid, part, nboot)
            v = q["base"]
            parts[part] = v
            times += q["times"]
            m.assert_same(v, ref[sid, part], sid + "/" + part)
            if part == "full":
                m.assert_same(v, prev, sid)
            row = dict(meta, part=part)
            payload["profiles"].append(dict(row, x_um=x, z_um=q["z"], support=q["support"], base=v))
            payload["status"].append(dict(meta, **q["status"]))
            payload["estimates"].extend(
                dict(row, method=tag, **pred) for tag, pred in q["methods"].items()
            )
            payload["intervals"].extend(q["ci"])
            payload["grid"].extend(q["grid"])
            if q["info"] is not None:
                payload["resampling"].append(q["info"])
                for k, arr in q["draws"].items():
                    draws[sid + "__" + part + "__" + k] = arr
        full = payload["status"][-3]
        full["halves_iou"] = m.iou(parts["A"], parts["B"])
        full["qc43"] = m.grade(full)
        full["idx_last_A"] = ii[half - 1]
        full["idx_first_B"] = ii[half]
    timing = dict(
        map_id=name,
        seconds=time.perf_counter() - t0,
        peak_MiB=g.peak(),
        all_control_point_s=times[0],
        joint_moo_and_ablations_s=times[1],
        resampling_s=times[2],
    )
    return payload, draws, timing


def paths(out, key):
    return [out / "units" / (key + ext) for ext in (".json.gz", ".npz", ".ok")]


def good(out, key):
    a, d, p = paths(out, key)
    if not (a.is_file() and d.is_file() and p.is_file()):
        return False
    try:
        return g.read(p) == [g.sha(a), g.sha(d)]
    except (ValueError, OSError):
        return False


def job(args):
    out, name, location, reps, seconds = args
    if good(out, name):
        return dict(unit=name, status="skip", peak_MiB=g.peak())
    with g.alarm(seconds):
        reg, fam, ref, original = io.metadata()
        raw = io.fetch(location, reg[name]["sha256"])
        data, draws, tm = compute(name, raw, reg, fam, original, ref, reps)
        a, d, ok = paths(out, name)
        for target in [a, d]:
            tmp = target.with_name(target.name + ".part")
            with tmp.open("wb") as fp:
                if target == a:
                    fp.write(
                        gzip.compress(
                            json.dumps(
                                g.pack(data), separators=(",", ":"), allow_nan=False
                            ).encode(),
                            compresslevel=3,
                            mtime=0,
                        )
                    )
                else:
                    np.savez_compressed(fp, **draws)
            tmp.replace(target)
        g.js(ok, [g.sha(a), g.sha(d)])
        return dict(
            unit=name,
            status="done",
            estimates=len(data["estimates"]),
            admitted=len(data["resampling"]),
            **tm,
        )


def load(out, name):
    g.require(good(out, name), "Corrupt job " + name)
    with gzip.open(paths(out, name)[0], "rt") as fp:
        return json.load(fp)

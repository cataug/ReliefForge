"""Reproducible, restartable computations. Dataset-only jobs execute before scoring."""

import core as g
import unit, gates, inputdata as io, uncertainty as uq
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, shutil, platform, time, scipy, numpy as np, traceback

ROOT = io.ROOT
VERSION = "4.5.0"


def suite():
    modules = "core.py baselines.py gates.py unit.py moo.py measure.py inputdata.py uncertainty.py joint.py runner.py viewer.py"
    inputs = (
        ["src/" + f for f in modules.split()]
        + ["PROTOCOL_RU.md"]
        + [
            "reference/" + q
            for q in ["inventory.csv", "segments.csv", "settings.csv", "v42_anchors.csv"]
        ]
    )
    return {f: g.sha(ROOT / f) for f in inputs}


def environment():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        system=platform.platform(),
        blas_threads=1,
    )


def record(out, r):
    with (out / "manifest.jsonl").open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(g.pack(r), allow_nan=False) + "\n")


def dispatch(out, keys, loc, opts):
    def config(k):
        return (out, k, loc[k], uq.REPS, opts.timeout)

    failed = []

    def finish(key, task):
        try:
            r = task()
            record(out, r)
            g.log(key, r["status"], round(r.get("seconds", 0.0), 2), "s", r["peak_MiB"], "MiB")
        except Exception as e:
            failed.append(key)
            record(out, dict(unit=key, status="fail", detail=str(e)))
            traceback.print_exc()

    if opts.jobs == 1:
        for k in keys:
            finish(k, lambda k=k: unit.job(config(k)))
    elif keys:
        with ProcessPoolExecutor(max_workers=opts.jobs) as ex:
            futures = {ex.submit(unit.job, config(key)): key for key in keys}
            for f in as_completed(futures):
                finish(futures[f], f.result)
    g.require(not failed, "Re-run to resume, incomplete units: " + str(failed))
    g.require(all(unit.good(out, k) for k in keys), "Map checksum failure")


def compute(opts, out):
    t0 = time.perf_counter()
    with g.alarm(max(150, opts.timeout)):
        reg, fam, ref, original = io.metadata()
        locations, scan = io.scan(
            opts.data, reg, [out, ROOT / "src", ROOT / "reference", ROOT / "annotations"]
        )
        cfg = dict(
            version=VERSION,
            numerical_code=suite(),
            system=environment(),
            reps=uq.REPS,
            seed=uq.SEED,
            source=scan["source"],
            maps={k: reg[k]["sha256"] for k in sorted(original)},
        )
        g.log("Input", len(cfg["maps"]), "LA maps verified. CPU workers", opts.jobs)
        if (out / "compute.json").exists():
            g.require(
                g.read(out / "compute.json") == cfg,
                "Different environment, source or code. Use a fresh --out.",
            )
        else:
            g.require(not any(out.iterdir()), "Output must be empty or a previous RF45 run.")
            g.js(out / "compute.json", cfg)
        (out / "units").mkdir(exist_ok=True)
        g.js(out / "locations.json", scan)
        before = dict(selftest=gates.selftest(), preflight=gates.preflight(locations, reg))
        g.js(out / "preflight.json", before)
        g.log("Micro", before["preflight"])
        g.require(shutil.disk_usage(out).free >= 600 * 1024**2, "Need 600 MiB free")
    if opts.command == "micro":
        return
    dispatch(out, gates.PILOT, locations, opts)
    pilot = gates.pilot(out)
    g.js(out / "pilot.json", pilot)
    g.log("Pilot", pilot)
    if opts.command == "pilot":
        return
    dispatch(out, [k for k in sorted(original) if k not in gates.PILOT], locations, opts)
    g.js(
        out / "computed.json",
        dict(
            status="PASS",
            version=VERSION,
            units={k: g.sha(unit.paths(out, k)[2]) for k in sorted(original)},
            seconds_this_compute=time.perf_counter() - t0,
        ),
    )
    g.log("34/34 map jobs complete")

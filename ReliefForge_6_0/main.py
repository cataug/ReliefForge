import os

for k in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
from study import *
import argparse, traceback, platform, importlib.util, fcntl, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import bridge

H = Path(__file__).resolve().parent


def execute(job):
    key, typ, args, out = job
    path = out / "CACHE" / key
    if (path / "OK").exists():
        return "cached"
    path.mkdir(parents=True, exist_ok=True)
    for f in path.glob("*.csv"):
        f.unlink()
    tab = {}
    try:
        if typ == "map":
            rows = (dict(kind="maps", **r) for r in real(*args))
        elif typ == "fits":
            rows = fits(*args)
        elif typ == "sim":
            start, stop, files, quick = args
            rows = (
                v
                for i in range(start, stop)
                for v in sim(i, files[i % len(files)] if files else None, quick)
            )
        else:
            raise ValueError(typ)
        for r in rows:
            tab.setdefault(r.pop("kind"), []).append(r)
        for m, v in tab.items():
            pd.DataFrame(v).to_csv(path / (m + ".csv"), index=False)
        (path / "OK").write_text("ok")
        (path / "error.txt").unlink(missing_ok=True)
        return "done" if tab else "ineligible"
    except Exception:
        (path / "error.txt").write_text(traceback.format_exc())
        return "FAILED " + str(path)


def hybrid(root, out, run):
    w = root / "ReliefForge_Seg/work"
    ref = next(
        (
            f
            for f in sorted(
                (root / "STATS").glob("SEG_BRIDGE_*/sections.csv"), reverse=True
            )
            if "seg2_dp" in pd.read_csv(f).method.values
        ),
        None,
    )
    old = bridge.load_old(w)
    if ref:
        d = pd.read_csv(ref)
        old = d[d.method.isin(old.method.unique())]
    else:
        d = old
    if (root / "ReliefForge_Seg/src/metrics.py").exists():
        score_fn = bridge.native(root / "ReliefForge_Seg/src")
        records = json.loads((w / "ti34/records.json").read_text())
        rows = []
        for r, z, v, masks in bridge.inputs(root, run, records):
            a = segment(z)
            local = masks["local_otsu"]
            masks.update(
                rf6=a,
                strict=gated(a),
                consensus=a & nd.binary_dilation(local, iterations=2),
            )
            try:
                got = score_fn(r["id"], r["group"], masks, v, r["dx"], r["dy"])
            except ValueError as exc:
                if "unpack" not in str(exc):
                    raise
                got = score_fn(
                    r["id"], r["group"], list(masks.items()), v, r["dx"], r["dy"]
                )
            rows.extend(
                got.to_dict("records") if isinstance(got, pd.DataFrame) else got
            )
        d = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    if "local_otsu" in d.method.values:
        h = d[d.method == "mask"].set_index(bridge.KEY)
        b = d[d.method == "local_otsu"].set_index(bridge.KEY).loc[h.index]
        v = h.copy()
        v.loc[h.present == 0] = b.loc[h.present == 0]
        v["method"] = "rf1_local"
        d = pd.concat([d, v.reset_index()], ignore_index=True)
    d = bridge.validate(d)
    folder = out / "SECTIONS"
    folder.mkdir(exist_ok=True)
    bridge.summary(d, folder)
    if "rf1_local" in d.method.values:
        bridge.paired(d, folder)
    if "seg2_dp" in d.method.values:
        bridge.link(root, d, folder)
    from sklearn.metrics import cohen_kappa_score

    a = d[d.method == "mask"].pivot(index="id", columns="reader", values="status")
    (folder / "agreement.json").write_text(
        json.dumps(
            dict(
                kappa=cohen_kappa_score(a.iloc[:, 0], a.iloc[:, 1]),
                agreement=float((a.iloc[:, 0] == a.iloc[:, 1]).mean()),
            )
        )
    )


def gather(out):
    stats = out / "STATS"
    stats.mkdir(exist_ok=True)
    paths = {}
    for ok in sorted((out / "CACHE").glob("*/OK")):
        for p in ok.parent.glob("*.csv"):
            paths.setdefault(p.stem, []).append(p)
    for k, files in paths.items():
        frame = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        frame.to_csv(stats / (k + ".csv"), index=False)
        if k == "uncertainty":
            calibrate(frame).to_csv(stats / "calibration.csv", index=False)
    return stats


def bench(out, quick):
    data = []
    for n in [128, 256] if quick else [128, 256, 512, 1024, 2048, 4096]:
        for seed in range(1 if quick else 3):
            a = np.random.default_rng(seed).normal(size=(n, n)).astype("float32")
            a[:, n // 2 : n // 2 + 12] -= 6
            t = time.perf_counter()
            m = segment(a)
            dt = time.perf_counter() - t
            data.append(
                dict(
                    n=n,
                    seconds=dt,
                    mp_s=n * n / 1e6 / dt,
                    process_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / 1024,
                    seed=seed,
                    hash=hashlib.sha256(m.tobytes()).hexdigest(),
                    repeat_equal=np.array_equal(m, segment(a)),
                )
            )
    pd.DataFrame(data).to_csv(out / "STATS/scaling.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "full", "report", "status", "neural"])
    p.add_argument("--root", type=Path, default=H.parent)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--run", type=Path)
    p.add_argument("--tag")
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    quick = a.action == "smoke"
    out = H / "work" / (a.tag or ("smoke" if quick else "full"))
    out.mkdir(exist_ok=True, parents=True)
    if a.action == "status":
        print(
            out,
            "completed shards",
            len(list(out.glob("CACHE/*/OK"))),
            "failed",
            len(list(out.glob("CACHE/*/error.txt"))),
        )
        for f in ["issues.txt", "coverage.csv"]:
            if (out / f).exists():
                print((out / f).read_text())
        return
    lock = open(out / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from render import report

    if a.action == "report":
        gather(out)
        report(out)
        return
    errors = []

    def attempt(tag, fn, *args):
        try:
            fn(*args)
        except Exception:
            errors.append(tag + "\n" + traceback.format_exc())
            print(errors[-1])

    if a.action != "neural":
        run = a.run or next(
            iter(sorted((root / "STATS").glob("RFSEG2_*/maps.csv"), reverse=True)), None
        )
        if run and run.is_file():
            run = run.parent
        ti = sorted((root / "Ti6Al4V/Surfaces").rglob("*.sur"))
        micro = []
        rgb = []
        for f in sorted((root / "MicroTopo").rglob("*.npy")):
            z = np.load(f, mmap_mode="r")
            (micro if z.ndim == 2 else rgb).append(f)
        print(
            "TI",
            len(ti),
            "MICRO",
            len(micro),
            "RGB",
            len(rgb),
            "SEG2",
            run,
            "OUTPUT",
            out,
        )
        if len(ti) != 46 or len(micro) != 304 or len(rgb) != 304:
            errors.append("Inventory differs from 46 SUR + 304 height + 304 RGB")
        if not list((root / "VISION").rglob("*.gz")):
            errors.append("VISION archive unavailable")
        if not (root / "ReliefForge_Seg/src/metrics.py").is_file():
            errors.append("Native scorer unavailable; historical sections only")
        if run is None:
            errors.append("Seg2 edges unavailable")
        inputs = ti + micro + rgb + list((root / "VISION").rglob("*.gz"))
        if run:
            inputs += sorted(run.glob("*/edges.csv"))
        manifest = {str(f): sha(f) for f in inputs + sorted(H.glob("*.py"))}
        manifest.update(
            quick=quick,
            python=sys.version,
            versions={
                m: __import__("importlib.metadata").metadata.version(m)
                if importlib.util.find_spec(m)
                else None
                for m in ["numpy", "scipy", "pandas", "pymoo", "torch"]
            },
        )
        fp = out / "manifest.json"
        if fp.exists() and json.loads(fp.read_text()) != manifest:
            raise SystemExit(
                "Changed inputs/code. Use --tag new_name to keep old results."
            )
        fp.write_text(json.dumps(manifest, indent=2))
        jobs = []
        for i, f in enumerate(ti + micro):
            jobs.append((f"map_{i}", "map", (f, out, quick), out))
            if run and (run / f.stem / "edges.csv").exists():
                jobs.append((f"fit_{i}", "fits", (f, run, quick), out))
        for typ, n, files in [
            ("pure", 24 if quick else 10000, []),
            ("inject", 8 if quick else 3000, micro),
        ]:
            if typ == "inject" and not files:
                continue
            for i in range(0, n, 25):
                jobs.append(
                    (typ + str(i), "sim", (i, min(n, i + 25), files, quick), out)
                )
        (out / "plan.txt").write_text("\n".join(j[0] for j in jobs))
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as pool:
            q = {pool.submit(execute, j): j[0] for j in jobs}
            for i, f in enumerate(as_completed(q), 1):
                s = f.result()
                if s.startswith("FAILED"):
                    errors.append(s)
                print(f"[{i}/{len(q)}] {q[f]} {s}", flush=True)
        gather(out)
        attempt("sections", hybrid, root, out, run)
        if run:
            from downstream import test_real

            attempt("physical refits", test_real, ti, run, out, quick)
            from learned_basis import learned

            attempt("learned basis", learned, ti, run, out, quick)
        from review import review

        attempt("overlays", review, out)
        attempt("scaling", bench, out, quick)
        from extras import extras

        attempt("extra synthetic seeds", extras, out)
        from domains import domains

        attempt("domains", domains, root, out, micro, rgb, quick)
        from domains import transfer

        attempt("transfer", transfer, root, out, quick)
    if a.gpu or a.action == "neural":

        def train():
            from learning import run

            run(root, out, quick)

        attempt("learning", train)
    (out / ("issues.txt" if a.action != "neural" else "neural_issues.txt")).write_text(
        "\n".join(errors)
    )
    report(out)
    print("OUTPUT", out, "ISSUES", len(errors))
    if any("FAILED" in s or "Traceback" in s for s in errors):
        sys.exit(1)


if __name__ == "__main__":
    main()

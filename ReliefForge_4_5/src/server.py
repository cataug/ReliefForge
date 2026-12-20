"""ReliefForge 4.5.0, Linux CPU. Isolated map jobs and checksum-locked outputs."""

import core as g
import runner, inputdata as io, unit, verify, analyse
import json, fcntl, zipfile, argparse, time
from pathlib import Path

ROOT = io.ROOT


def code():
    return {
        p.relative_to(ROOT).as_posix(): g.sha(p)
        for d in ["src", "reference", "annotations"]
        for p in sorted((ROOT / d).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def check_frozen(out):
    require = g.require
    require((out / "FROZEN.json").is_file(), "No frozen run in this directory.")
    want = g.read(out / "FROZEN.json")
    require(
        want["code"] == code() and g.read(out / "compute.json")["numerical_code"] == runner.suite(),
        "Code or references changed, use a fresh --out",
    )
    require(
        want["files"] == freeze(out),
        "Frozen outputs changed. Do not edit results in place. Choose another --out.",
    )
    g.log("VERIFY", verify.replay(out / "results"))


def freeze(out):
    return {
        f.relative_to(out).as_posix(): verify.sha(f)
        for f in sorted(out.rglob("*"))
        if f.is_file() and f != out / "FROZEN.json"
    }


def pack(out):
    folder = out / "results"
    dest = out.parent / (out.name + "_return.zip")
    temp = dest.with_suffix(".zip.part")
    listing = {
        p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*")) if p.is_file()
    }
    if not dest.exists():
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            for name, p in listing.items():
                z.write(p, name)
        temp.replace(dest)
    with zipfile.ZipFile(dest) as z:
        g.require(
            set(z.namelist()) == set(listing)
            and len(z.namelist()) == len(listing)
            and all(z.read(n) == p.read_bytes() for n, p in listing.items()),
            "Return ZIP differs. Use a fresh --out.",
        )
    g.log("Return file", dest)


def run(a):
    t = time.perf_counter()
    out = a.out.expanduser().resolve()
    g.require(
        out != ROOT
        and all(
            ROOT / d not in [out, *out.parents]
            for d in ["src", "reference", "annotations", "checks"]
        ),
        "Separate output directory required",
    )
    if a.command == "status":
        print("Completed map jobs", sum(unit.good(out, name) for name in io.metadata()[3]), "/ 34")
        print("Frozen" if (out / "FROZEN.json").is_file() else "Not frozen", out)
        if (out / "results/SUMMARY.txt").exists():
            print((out / "results/SUMMARY.txt").read_text())
        return
    if a.command == "verify":
        check_frozen(out)
        pack(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out.parent / ("." + out.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This output is busy. Check status.")
        if (out / "FROZEN.json").exists():
            check_frozen(out)
            src = g.read(out / "compute.json")["source"]
            g.require(
                src == str(a.data.expanduser().resolve()), "Source path differs. Use another --out."
            )
            io.scan(
                a.data,
                io.metadata()[0],
                [out, ROOT / "src", ROOT / "reference", ROOT / "annotations"],
            )
            g.log("Reusing verified run")
            pack(out)
            return
        runner.compute(a, out)
        if a.command != "run":
            return
        folder = out / "results"
        with g.alarm(max(240, a.timeout)):
            g.log("Calculating matched scores and leave-one-family-out bounds")
            stats = analyse.report(out, folder)
            check = verify.replay(folder, False)
            g.js(folder / "verification.json", check)
            done = [
                q
                for q in (
                    json.loads(v) for v in (out / "manifest.jsonl").read_text().splitlines() if v
                )
                if q["status"] == "done"
            ]
            g.js(
                folder / "runtime.json",
                dict(
                    version=runner.VERSION,
                    env=runner.environment(),
                    workers=a.jobs,
                    preflight=g.read(out / "preflight.json"),
                    max_map_process_peak_MiB=max(q["peak_MiB"] for q in done),
                    parent_peak_MiB=g.peak(),
                    elapsed_before_pack_s=time.perf_counter() - t,
                    reference_hashes=code(),
                    source_sha256=g.read(out / "compute.json")["maps"],
                    protocol_sha256=g.sha(ROOT / "PROTOCOL_RU.md"),
                ),
            )
            g.js(folder / "pilot.json", g.read(out / "pilot.json"))
            g.write(folder / "FILES.sha256", verify.index(folder))
            g.js(out / "FROZEN.json", dict(files=freeze(out), code=code()))
            g.log("Final checks", check)
            pack(out)
            print((folder / "SUMMARY.txt").read_text())
            g.log("FINISHED", folder, "in", round(time.perf_counter() - t, 1), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", nargs="?", default="run", choices=["micro", "pilot", "run", "status", "verify"]
    )
    p.add_argument(
        "--data",
        type=Path,
        default=Path.home() / "ReliefForge",
        help="Directory or one ZIP containing 34 unmodified LA-*.sur",
    )
    p.add_argument("--out", type=Path, default=ROOT / "work" / "run01")
    p.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    p.add_argument("--timeout", type=int, default=240, help="Seconds per map.")
    a = p.parse_args()
    g.require(a.timeout >= 1, "Expected a positive timeout")
    run(a)

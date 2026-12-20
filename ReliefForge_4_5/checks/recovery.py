"""Destructive test on disposable copies only. Call with DATA FROZEN_RUN."""

import tempfile, json, shutil, sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import unit, inputdata as io, server, core as g


def test(data, run):
    key = "LA-09_ii"
    locations, meta = io.scan(data, io.metadata()[0], [])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "units").mkdir()
        job = root, key, locations[key], 128, 240
        before = unit.job(job)
        check = unit.paths(root, key)[-1]
        initial = g.read(check)
        skipped = unit.job(job)
        unit.paths(root, key)[1].write_bytes(b"truncated")
        g.require(not unit.good(root, key), "corruption missed")
        again = unit.job(job)
        g.require(
            [before["status"], skipped["status"], again["status"]] == ["done", "skip", "done"],
            "resume",
        )
        g.require(initial == g.read(check), "different regeneration")
        copy = root / "copy"
        shutil.copytree(run, copy)
        g.require(server.freeze(copy) == g.read(copy / "FROZEN.json")["files"], "clean checksum")
        p = copy / "results" / "geometry.csv"
        with p.open("ab") as stream:
            stream.write(b"X")
        try:
            server.check_frozen(copy)
        except Exception as e:
            if "Frozen outputs changed" not in str(e):
                raise
        else:
            raise ValueError("tamper gate missed")
        return dict(
            status="PASS",
            unit=key,
            skip_ok=True,
            truncated_rebuilt=True,
            identical_hashes=True,
            frozen_change_rejected=True,
        )


if __name__ == "__main__":
    print(json.dumps(test(*map(Path, sys.argv[1:])), indent=2))
